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
    _classify_lane_hysteresis,
    _ensure_beep_wav,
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
    assert normalize_label_vi("Electrical Pole") == "Cột điện"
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


def test_t4_beep_v2_amplitude_and_fade():
    _ensure_beep_wav()
    assert Path(BEEP_WAV_PATH).exists()
    assert "v2" in BEEP_WAV_PATH
    with wave.open(BEEP_WAV_PATH, "rb") as f:
        sr = f.getframerate()
        n = f.getnframes()
        raw = f.readframes(n)
    samples = struct.unpack(f"<{n}h", raw)
    peak = max(abs(s) for s in samples)
    assert sr == 16000
    assert 5000 <= peak <= 7000, f"Expected soft peak ~6500, got {peak}"
    # Fade-in/out starts and ends near 0
    assert abs(samples[0]) < 100 and abs(samples[-1]) < 100


def test_slugify_and_cache_key_mapping():
    assert slugify_vi("Người trước mặt") == "nguoi_truoc_mat"
    assert slugify_vi("Xe máy bên trái") == "xe_may_ben_trai"
    assert slugify_vi("Cầu thang bên phải") == "cau_thang_ben_phai"
    assert slugify_vi("Ô tô trước mặt") == "o_to_truoc_mat"
