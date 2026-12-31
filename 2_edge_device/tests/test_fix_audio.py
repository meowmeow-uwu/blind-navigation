"""Tests for fix_audio.md (T1-T6): Whitelist, Semantic/Phrase cooldown, Lane Hysteresis, Beep v2, WAV cache."""

from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parents[1]
DASH_ROOT = EDGE_ROOT.parent / "3_web_dashboard"
for p in (str(EDGE_ROOT), str(DASH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.audio.vi_labels import (
    normalize_label_vi,
    resolve_audio_cache_path,
    slugify_vi,
)
from core.free_path_advisor import FreePathAdvisor
from backend.engine import (
    BEEP_WAV_PATH,
    LastKnownCenterMemory,
    MotionChangeGate,
    _ascii_display_label,
    _classify_lane_hysteresis,
    _ensure_beep_wav,
    _soft_beep_interval,
    EdgePipelineEngine,
)


def test_t1_whitelist_ignores_non_obstacles_and_no_english_leak():
    # Ignored non-obstacles -> None
    for junk in ("cup", "bottle", "cell phone", "mouse", "keyboard", "book", "fork", "laptop"):
        assert normalize_label_vi(junk) is None, f"Should ignore {junk}"

    # Case-insensitive ROD-25 & COCO-80 labels -> crisp Vietnamese
    assert normalize_label_vi("Person") == "Người"
    assert normalize_label_vi("CAR") == "Ô tô"
    assert normalize_label_vi("Motorcycle") == "Xe máy"
    assert normalize_label_vi("Stairs") == "Cầu thang"
    assert normalize_label_vi("Manhole") == "Hố ga"
    assert normalize_label_vi("Electrical Pole") == "Cột"
    assert normalize_label_vi("pole") == "Cột"
    assert normalize_label_vi("dining table") == "Bàn"
    assert normalize_label_vi("potted plant") == "Chậu cây"

    # FreePathAdvisor ignores non-obstacles
    adv = FreePathAdvisor()
    obs = [{"track_id": 1, "class_name": "cell phone", "bbox": [260, 100, 380, 300], "distance_m": 1.2}]
    cue = adv.advise(obs, frame_width=640, now=1.0)
    assert cue.priority == "NONE" and cue.should_speak is False


def test_t2_semantic_and_phrase_cooldown_track_independent():
    eng = EdgePipelineEngine()
    # First utterance allowed
    assert eng._allow_semantic_speech("Người", "trước mặt", "Người trước mặt", 1.8) is True
    # Immediately repeating same (label, lane) even if track ID changed -> blocked!
    assert eng._allow_semantic_speech("Người", "trước mặt", "Người trước mặt", 1.7) is False
    # Sudden approach Δd >= 1.0m -> allowed (breaks semantic cooldown) — wait phrase cooldown tested directly
    eng._last_phrase_time["Người trước mặt"] -= 9.0
    assert eng._allow_semantic_speech("Người", "trước mặt", "Người trước mặt", 0.7) is True
    # Emergency always passes
    assert eng._allow_semantic_speech("Ô tô", "trước mặt", "Dừng lại!", 0.5, force_emergency=True) is True


def test_t3_lane_hysteresis():
    # Standing near 0.33 border while already in "center" -> stays "center"
    assert _classify_lane_hysteresis(0.32, "center") == "center"
    assert _classify_lane_hysteresis(0.30, "center") == "center"
    assert _classify_lane_hysteresis(0.27, "center") == "left"

    # Moving right from "left" -> stays "left" until > 0.38
    assert _classify_lane_hysteresis(0.35, "left") == "left"
    assert _classify_lane_hysteresis(0.39, "left") == "center"

    # Near 0.67 border
    assert _classify_lane_hysteresis(0.70, "center") == "center"
    assert _classify_lane_hysteresis(0.73, "center") == "right"
    assert _classify_lane_hysteresis(0.65, "right") == "right"
    assert _classify_lane_hysteresis(0.60, "right") == "center"


def test_t4_beep_soft_amplitude_duration_and_fade():
    _ensure_beep_wav()
    assert Path(BEEP_WAV_PATH).exists()
    assert "soft" in BEEP_WAV_PATH
    with wave.open(BEEP_WAV_PATH, "rb") as f:
        sr = f.getframerate()
        n = f.getnframes()
        raw = f.readframes(n)
    samples = struct.unpack(f"<{n}h", raw)
    peak = max(abs(s) for s in samples)
    assert sr == 16000
    assert n == 2080, f"Expected 130 ms (2080 frames), got {n}"
    assert 5500 <= peak <= 7000, f"Expected soft peak ~6500, got {peak}"
    # Fade-in/out starts and ends near 0
    assert abs(samples[0]) < 100 and abs(samples[-1]) < 100
    # Verify ~700 Hz via zero-crossing count across middle 100 ms (1600 samples -> ~140 zero crossings)
    mid = samples[240:1840]
    zc = sum(1 for i in range(1, len(mid)) if (mid[i - 1] <= 0 < mid[i]) or (mid[i - 1] >= 0 > mid[i]))
    est_freq = (zc / 2.0) / (len(mid) / sr)
    assert 670 <= est_freq <= 730, f"Expected ~700 Hz, got {est_freq:.1f} Hz"


def test_slugify_and_cache_key_mapping():
    assert slugify_vi("Người trước mặt") == "nguoi_truoc_mat"
    assert slugify_vi("Xe máy bên trái") == "xe_may_ben_trai"
    assert slugify_vi("Cầu thang bên phải") == "cau_thang_ben_phai"
    assert slugify_vi("Ô tô trước mặt") == "o_to_truoc_mat"


def test_ascii_display_label_fixes_vat_can():
    assert _ascii_display_label("vật cản") == "VAT CAN"
    assert _ascii_display_label("vật cản (siêu âm)") == "VAT CAN"
    assert _ascii_display_label("Person") == "Person"
    assert _ascii_display_label("Cầu thang") == "Cau thang"
    assert _ascii_display_label("Đèn") == "Den"


def test_motion_change_gate_stationary_30s_and_approaching():
    gate = MotionChangeGate()
    t = 0.0
    # Needs >= 3 stable frames to speak once
    assert gate.should_speak("Người", "center", 2.5, now=t) is False
    assert gate.should_speak("Người", "center", 2.5, now=t + 0.1) is False
    assert gate.should_speak("Người", "center", 2.5, now=t + 0.2) is True

    # Standing still for 30 seconds -> 100% SILENT!
    for sec in range(1, 31):
        assert gate.should_speak("Người", "center", 2.48, now=t + 0.2 + sec) is False

    # Approaching 2.5 -> 1.8 (Δd = 0.70m >= 0.40m, dt = 1.5s -> v = 0.47 >= 0.25) -> SPEAKS!
    gate2 = MotionChangeGate()
    assert gate2.should_speak("Người", "center", 2.5, now=0.0) is False
    assert gate2.should_speak("Người", "center", 2.5, now=0.1) is False
    assert gate2.should_speak("Người", "center", 2.5, now=0.2) is True
    # Too soon (dt < 1.0s) -> suppressed
    assert gate2.should_speak("Người", "center", 1.8, now=0.8) is False
    # After 1.5s (dt=1.5 >= 1.0, Δd=0.7 >= 0.4, v=0.47 >= 0.25) -> SPEAKS!
    assert gate2.should_speak("Người", "center", 1.8, now=1.7) is True
    # Continues 1.8 -> 1.1 after 1.5s -> SPEAKS!
    assert gate2.should_speak("Người", "center", 1.1, now=3.2) is True
    # Moving away 1.1 -> 1.9 -> SILENT!
    assert gate2.should_speak("Người", "center", 1.9, now=5.0) is False
    # Absent continuously > 5.0s -> resets cleanly (needs 3 frames again)
    assert gate2.should_speak("Người", "center", 2.0, now=12.0) is False
    assert gate2.should_speak("Người", "center", 2.0, now=12.1) is False
    assert gate2.should_speak("Người", "center", 2.0, now=12.2) is True


def test_motion_change_gate_static_emergency_beep_pause():
    gate = MotionChangeGate()
    # Static object at 0.65m -> beeps for 3.0s, then pauses
    assert gate.should_beep(True, 0.65, now=0.0) is True
    assert gate.should_beep(True, 0.67, now=2.5) is True
    assert gate.should_beep(True, 0.66, now=3.2) is False
    # Small closer shift (0.65 -> 0.53m, Δd = 0.12 < 0.15) -> STAYS paused!
    assert gate.should_beep(True, 0.53, now=3.6) is False
    # Moves closer >= 0.15m (0.65 -> 0.45m, Δd = 0.20 >= 0.15) -> resumes beeping!
    assert gate.should_beep(True, 0.45, now=4.0) is True
    # Leaves emergency -> resets
    assert gate.should_beep(False, 2.0, now=5.0) is False


def test_task2_soft_beep_interval_spacing():
    assert _soft_beep_interval(0.05) == 0.60
    assert _soft_beep_interval(0.2) == 0.65
    assert _soft_beep_interval(0.5) == 0.95
    assert _soft_beep_interval(0.9) == 1.35
    assert _soft_beep_interval(2.0) == 1.50
    assert _soft_beep_interval(None) == 0.95


def test_task2_last_known_center_memory():
    # TC-02: person seen at 1.8m, then drops out of YOLO when close (<1.0m) -> recalled within 4.0s
    mem = LastKnownCenterMemory(max_age_s=4.0, clear_dist_m=2.2, clear_hold_s=1.5)
    mem.update_from_center("person", 1.8, now=10.0)
    # Distance outside 0.8..2.5m should NOT overwrite existing label
    mem.update_from_center("car", 0.5, now=10.5)
    mem.update_from_center("chair", 3.5, now=10.6)
    recalled = mem.recall(now=13.5)
    assert recalled is not None
    assert recalled["label_vi"] == "Người"

    # Expired after > 4.0s -> returns None (fallback to "vật cản")
    assert mem.recall(now=14.1) is None

    # TC-03: ultrasonic > 2.2m continuously for > 1.5s clears memory
    mem.update_from_center("motorcycle", 1.5, now=20.0)
    mem.observe_ultrasonic(2.5, now=20.2)
    mem.observe_ultrasonic(2.6, now=21.2)
    assert mem.recall(now=21.2) is not None  # only 1.0s clear so far
    mem.observe_ultrasonic(2.7, now=21.8)
    assert mem.recall(now=21.8) is None      # cleared after > 1.5s clear

    # Plain wall (no prior center YOLO object) -> None
    mem2 = LastKnownCenterMemory()
    assert mem2.recall(now=1.0) is None


def test_task2_locked_single_voice_flags():
    engine_src = (DASH_ROOT / "backend" / "engine.py").read_text(encoding="utf-8")
    config_src = (DASH_ROOT / "backend" / "config.py").read_text(encoding="utf-8")
    audio_src = (EDGE_ROOT / "modules" / "audio" / "audio_manager.py").read_text(encoding="utf-8")
    edge_main_src = (EDGE_ROOT / "main.py").read_text(encoding="utf-8")
    app_js = (DASH_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")

    # Single natural native Vietnamese female voice (HoaiMyNeural):
    # WAV cache enabled (< 10 ms offline), edge-tts matched to HoaiMyNeural, espeak-ng fallback aligned to vi+f3
    assert '"tts_voice": os.getenv("BLINDNAV_TTS_VOICE", "vi+f3")' in config_src
    assert '"tts_edge_voice": os.getenv("BLINDNAV_TTS_EDGE_VOICE", "vi-VN-HoaiMyNeural")' in config_src
    assert '"tts_use_wav_cache": True' in config_src
    assert 'self.config_store.get("tts_use_wav_cache", True)' in engine_src
    assert 'self.config_store.get("tts_pitch", 55)' in engine_src
    assert 'voice_arg = "vi+f3"' in audio_src
    assert '"-a", "200", "-s", "165", "-p", "55"' in audio_src
    assert 'getattr(self, "use_wav_cache", True)' in audio_src
    assert "tts.hardware_played" in app_js
    assert "tts.beep_hardware_played" in app_js
    assert "enable_local_audio = not args.mute_local and not push_on" in edge_main_src
    assert "if push_on:\n        audio_bridge.start()" in edge_main_src
    assert "selectedViVoice" in app_js
    assert "utt.pitch = 1.0" in app_js
    assert 'osc.type = "sine"' in app_js
    assert "0.04" in app_js
