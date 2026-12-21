"""Tests for task_3.md: per_class_conf, temporal class voting, lazy neural TTS cache, and pitch-compensated Kalman distance."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parents[1]
DASH_ROOT = EDGE_ROOT.parent / "3_web_dashboard"
for p in (str(EDGE_ROOT), str(DASH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.config import DEFAULT_PER_CLASS_CONF, DEFAULT_SETTINGS, ROD_CLASSES
from backend.detectors import _decode_standard_yolo
from backend.tracker_manager import TrackerManager
from backend.tts_cache import LazyNeuralTTSCache
from core.kalman_fusion import (
    CameraDistanceEstimator,
    OnlineScaleCalibrator,
    TrackDistanceKalmanFilter,
)


def test_task3_default_model_is_yolo26n_kdsat():
    assert DEFAULT_SETTINGS["model_id"] == "ncnn_yolo26n_kdsat_320_fp32"
    assert DEFAULT_SETTINGS["per_class_conf_enabled"] is True
    assert DEFAULT_PER_CLASS_CONF["stairs"] <= 0.22
    assert DEFAULT_PER_CLASS_CONF["person"] <= 0.22
    assert DEFAULT_PER_CLASS_CONF["dustbin"] >= 0.35
    assert DEFAULT_PER_CLASS_CONF["road"] >= 0.40


def test_task3_per_class_conf_end2end_and_standard_yolo():
    # End-to-end [300, 6]: x1, y1, x2, y2, conf, cls_id
    stairs_id = ROD_CLASSES.index("Stairs")
    person_id = ROD_CLASSES.index("Person")
    dustbin_id = ROD_CLASSES.index("Dustbin")
    road_id = ROD_CLASSES.index("Road")

    rows = np.array([
        [50, 50, 150, 200, 0.19, stairs_id],   # KEEP (stairs thresh 0.18)
        [160, 50, 220, 250, 0.21, person_id],  # KEEP (person thresh 0.20)
        [230, 100, 280, 190, 0.30, dustbin_id],  # DROP (dustbin thresh 0.38)
        [10, 200, 300, 310, 0.38, road_id],    # DROP (road thresh 0.45)
    ], dtype=np.float32)

    kept = _decode_standard_yolo(
        rows, ROD_CLASSES, img_w=640, img_h=480,
        ratio=1.0, pad=(0.0, 0.0),
        conf_thresh=0.30, nms_thresh=0.45,
        per_class_conf=DEFAULT_PER_CLASS_CONF,
    )
    names = {d["class_name"] for d in kept}
    assert names == {"Stairs", "Person"}

    # Standard [29, N] layout (N > 29, matching real YOLO anchors)
    mat = np.zeros((29, 40), dtype=np.float32)
    mat[:4, 0] = [100, 120, 40, 80]
    mat[4 + person_id, 0] = 0.21   # KEEP
    mat[:4, 1] = [200, 120, 50, 70]
    mat[4 + dustbin_id, 1] = 0.30  # DROP
    mat[:4, 2] = [300, 150, 60, 60]
    mat[4 + dustbin_id, 2] = 0.42  # KEEP

    kept2 = _decode_standard_yolo(
        mat, ROD_CLASSES, img_w=640, img_h=480,
        ratio=1.0, pad=(0.0, 0.0),
        conf_thresh=0.30, nms_thresh=0.45,
        per_class_conf=DEFAULT_PER_CLASS_CONF,
    )
    names2 = {d["class_name"] for d in kept2}
    assert names2 == {"Person", "Dustbin"}


def test_task3_temporal_class_voting_5_frames():
    tm = TrackerManager(tracker_id="edge_bytetrack")
    # 1-frame flicker Bike -> Motorcycle -> Bike stays Bike
    seq = ["Bike", "Bike", "Motorcycle", "Bike", "Bike"]
    out_names = []
    for cls in seq:
        trk = SimpleNamespace(track_id=7, bbox=(10, 10, 100, 100), class_name=cls, confidence=0.8)
        tm.apply_temporal_voting([trk], now=1.0)
        out_names.append(trk.class_name)
    assert out_names == ["Bike", "Bike", "Bike", "Bike", "Bike"]

    # Sustained change to Motorcycle (needs >= 3/5 votes)
    sw_names = []
    for cls in ["Motorcycle", "Motorcycle", "Motorcycle"]:
        trk = SimpleNamespace(track_id=7, bbox=(10, 10, 100, 100), class_name=cls, confidence=0.8)
        tm.apply_temporal_voting([trk], now=2.0)
        sw_names.append(trk.class_name)
    assert sw_names[-1] == "Motorcycle"

    # raw_yolo baseline does NOT vote/lock
    tm_raw = TrackerManager(tracker_id="raw_yolo")
    trk_r = SimpleNamespace(track_id=1, bbox=(0, 0, 10, 10), class_name="Chair", confidence=0.5)
    tm_raw.apply_temporal_voting([trk_r], now=1.0)
    assert trk_r.class_name == "Chair"


def test_task3_lazy_neural_tts_cache_key_and_hit(tmp_path: Path):
    tts = LazyNeuralTTSCache(
        tmp_path,
        backend="auto",
        edge_voice="vi-VN-NamMinhNeural",
        edge_pitch="+8Hz",
        espeak_voice="vi+m3",
        espeak_pitch=62,
    )
    # Different pitch/voice must produce different MD5 keys so voices never mix
    k1 = tts.cache_key("Người trước mặt", "edge_tts")
    tts_other = LazyNeuralTTSCache(tmp_path, backend="edge_tts", edge_voice="vi-VN-HoaiMyNeural", edge_pitch="+0Hz")
    k2 = tts_other.cache_key("Người trước mặt", "edge_tts")
    assert k1 != k2

    # Cache hit returns in < 20 ms without synthesis
    target = tts.cache_path("Người trước mặt", tts.active_backend_name())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"RIFF" + b"\x00" * 2048)

    if tts.active_backend_name() in ("piper", "edge_tts", "google_tts"):
        t0 = time.perf_counter()
        p, label = tts.lookup_cached("Người trước mặt")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert p == target
        assert label.endswith("_cache")
        assert elapsed_ms < 20.0


def test_task3_class_height_distance_and_pitch_compensation():
    est = CameraDistanceEstimator(
        f_x=480.0, f_y=480.0, c_x=320.0, c_y=240.0,
        camera_height_m=1.45, tilt_angle_deg=5.0,
        frame_height=480, frame_width=640,
    )
    # TC-03: Person (H=1.68m) at 2.0m, 3.0m, 4.0m (bbox calibrated with f_y=480 & h=1.45m)
    errs = []
    for true_d in (2.0, 3.0, 4.0):
        box_h = 480.0 * 1.68 / true_d
        # Foot position on ground plane with 5° tilt
        theta_y = math.atan(1.45 / true_d) - math.radians(5.0)
        y2 = int(round(240.0 + 480.0 * math.tan(theta_y)))
        y1 = max(0, int(round(y2 - box_h)))
        d_est, method = est.estimate_distance((280, y1, 360, y2), "person", pitch_deg=0.0)
        # At 2.0m with f_y=480, y2 falls below bottom frame edge so estimator cleanly falls back to pinhole_height
        assert method in (("pinhole_height", "gp_pinhole_fused") if true_d <= 2.1 else ("gp_pinhole_fused",))
        errs.append(abs(d_est - true_d) / true_d)
    assert (sum(errs) / len(errs)) < 0.15, f"Mean error too high: {errs}"

    # Chair (H=0.85m) at 2.5m must NOT be overestimated like a 1.68m person
    chair_h = 480.0 * 0.85 / 2.5
    y2_c = int(round(240.0 + 480.0 * math.tan(math.atan(1.45 / 2.5) - math.radians(5.0))))
    y1_c = max(0, int(round(y2_c - chair_h)))
    d_chair, _ = est.estimate_distance((280, y1_c, 360, y2_c), "chair", pitch_deg=0.0)
    assert abs(d_chair - 2.5) / 2.5 < 0.15

    # TC-04: Head nods +15° down while looking at person at 3.0m -> stays stable!
    true_d = 3.0
    box_h = 480.0 * 1.68 / true_d
    alpha_tilted = math.radians(5.0 + 15.0)
    theta_tilted = math.atan(1.45 / true_d) - alpha_tilted
    y2_t = int(round(240.0 + 480.0 * math.tan(theta_tilted)))
    y1_t = max(0, int(round(y2_t - box_h)))
    d_comp, _ = est.estimate_distance((280, y1_t, 360, y2_t), "person", pitch_deg=15.0)
    d_nocomp, _ = est.estimate_distance((280, y1_t, 360, y2_t), "person", pitch_deg=0.0)
    assert abs(d_comp - true_d) < abs(d_nocomp - true_d)
    assert abs(d_comp - true_d) / true_d < 0.15


def test_task3_kalman_smoothing_and_per_class_calibrator():
    kf = TrackDistanceKalmanFilter(initial_distance=3.0)
    noisy = [3.4, 2.7, 3.3, 2.8, 3.1, 2.9, 3.2, 2.95]
    outs = []
    for z in noisy:
        kf.predict(0.1)
        kf.update_camera(z)
        outs.append(kf.distance)
    assert np.std(outs[2:]) < np.std(noisy)

    cal = OnlineScaleCalibrator(learning_rate=0.2, min_stable_frames=3)
    # Outside 0.8..1.8m -> ignored
    cal.update_for_class("person", d_us=2.5, d_cam=2.0, track_age=5)
    assert "person" not in cal.class_scales
    # Inside 0.8..1.8m -> updates only "person", keeps "chair" isolated
    cal.update_for_class("person", d_us=1.2, d_cam=1.0, track_age=5)
    assert cal.get_scale("person") > 1.0
    assert cal.get_scale("chair") == 1.0


def test_geofence_voice_alerts_and_hysteresis():
    from backend.engine import EdgePipelineEngine

    eng = EdgePipelineEngine()
    spoken = []
    eng.speak_tts = lambda text, priority="normal", auto=False: spoken.append((text, priority)) or {"ok": True}

    # No GPS fix and not simulated -> completely silent
    assert eng._check_geofence_alert(
        {"has_fix": False, "simulated": False, "home_distance_m": 400.0, "geofence_radius_m": 250.0},
        now_ts=100.0,
    ) is None
    assert spoken == []

    # Breach (> 250m) -> speaks immediately + logs GEONFENCE alert
    msg1 = eng._check_geofence_alert(
        {"has_fix": True, "simulated": False, "home_distance_m": 280.0, "geofence_radius_m": 250.0},
        now_ts=100.0,
    )
    assert msg1 and "rời khỏi vùng an toàn" in msg1
    assert spoken[-1][1] == "emergency"
    assert any(a["class_name"] == "GEOFENCE" for a in eng._alerts)

    # Still outside within repeat cooldown (10s < 30s) -> silent
    assert eng._check_geofence_alert(
        {"has_fix": True, "simulated": False, "home_distance_m": 290.0, "geofence_radius_m": 250.0},
        now_ts=110.0,
    ) is None

    # After 31s -> reminds once
    msg2 = eng._check_geofence_alert(
        {"has_fix": True, "simulated": False, "home_distance_m": 310.0, "geofence_radius_m": 250.0},
        now_ts=131.0,
    )
    assert msg2 and "vẫn đang ngoài vùng an toàn" in msg2

    # Within hysteresis band (247m > 250-5=245m) -> does NOT flicker recover
    assert eng._check_geofence_alert(
        {"has_fix": True, "simulated": False, "home_distance_m": 247.0, "geofence_radius_m": 250.0},
        now_ts=135.0,
    ) is None
    assert eng._geofence_breached is True

    # Clearly back inside safe zone (240m <= 245m) -> speaks recover
    msg3 = eng._check_geofence_alert(
        {"has_fix": True, "simulated": False, "home_distance_m": 240.0, "geofence_radius_m": 250.0},
        now_ts=140.0,
    )
    assert msg3 and "quay lại vùng an toàn" in msg3
    assert eng._geofence_breached is False


def test_offline_native_wav_cache_covers_all_urgent_phrases():
    from modules.audio.vi_labels import resolve_audio_cache_path

    urgent_phrases = [
        "Dừng lại!",
        "Phát hiện té ngã! Lắc đầu để hủy trong 10 giây.",
        "Đã hủy cảnh báo",
        "Đã gửi tín hiệu cấp cứu",
        "Đã phát hiện té ngã! Cần trợ giúp khẩn cấp!",
        "Cảnh báo! Bạn đã rời khỏi vùng an toàn.",
        "Cảnh báo! Bạn vẫn đang ngoài vùng an toàn.",
        "Bạn đã quay lại vùng an toàn.",
    ]
    for phrase in urgent_phrases:
        t0 = time.perf_counter()
        p = resolve_audio_cache_path(phrase)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert p is not None and p.is_file() and p.stat().st_size > 1000, f"Missing WAV for: {phrase}"
        assert dt_ms < 20.0, f"Lookup too slow ({dt_ms:.1f} ms) for: {phrase}"


def test_vlm_runner_resize_defaults_and_single_flight_lock():
    import base64
    import threading
    import cv2
    from modules.vision_cloud import vision_cloud_runner as vr

    assert vr.DEFAULT_VLM_MODEL == "qwen2.5vl:3b"
    assert "qwen.nguyendanh.dpdns.org" not in vr.DEFAULT_VLM_URL
    assert vr._normalize_ollama_chat_url("http://100.84.133.34:11434/v1") == "http://100.84.133.34:11434/api/chat"
    assert vr._normalize_ollama_chat_url("http://192.168.1.22:11434") == "http://192.168.1.22:11434/api/chat"

    # Resize large 1280x720 frame down into 384..448px range
    big = np.zeros((720, 1280, 3), dtype=np.uint8)
    b64 = vr.process_and_encode_image(big, max_size=416)
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert max(dec.shape[:2]) == 416

    # Hard cap to 2 natural sentences / <= 140 chars
    long_txt = "Câu một rất ngắn. Câu hai cũng ngắn gọn. Câu ba phải bị cắt bỏ hoàn toàn."
    trimmed = vr._trim_vlm_text(long_txt, max_sentences=2, max_chars=140)
    assert "Câu ba" not in trimmed and "Câu một" in trimmed and "Câu hai" in trimmed

    # Single-flight lock rejects concurrent request cleanly
    assert vr._SINGLE_FLIGHT_LOCK.acquire(blocking=False)
    try:
        res = vr.describe_scene(big, base_url="http://127.0.0.1:11434")
        assert res["ok"] is False and res["busy"] is True
    finally:
        vr._SINGLE_FLIGHT_LOCK.release()

    # Pre-cancelled event exits immediately without network call
    ev = threading.Event()
    ev.set()
    res_c = vr.describe_scene(big, cancel_event=ev)
    assert res_c["cancelled"] is True


def test_engine_vlm_toggle_and_offline_fallback(monkeypatch):
    from backend import engine as eng_mod

    eng = eng_mod.EdgePipelineEngine()
    spoken = []
    eng.speak_tts = lambda text, priority="normal", auto=False: spoken.append((text, priority)) or {"ok": True}
    eng.camera.read_latest = lambda: (np.zeros((480, 640, 3), dtype=np.uint8), 1, time.time())
    eng._obstacles = [{"class_name": "person", "lane": "center"}]

    # Force network failure -> async fallback must speak via non-preempting VLM TTS
    def fake_fail(frame, **kwargs):
        time.sleep(0.05)
        return {"ok": False, "text": "", "latency_s": 0.05, "error": "offline", "busy": False, "cancelled": False}

    monkeypatch.setattr(eng_mod, "vlm_describe_scene", fake_fail)
    r_start = eng.trigger_vlm_describe("toggle")
    assert r_start["ok"] is True and r_start["action"] == "started"
    # Second toggle while running immediately stops/cancels VLM!
    r_stop = eng.trigger_vlm_describe("toggle")
    assert r_stop["ok"] is True and r_stop["action"] == "stopped"
    time.sleep(0.12)
    assert spoken == []  # cancelled run must NOT speak!

    # Run to completion (offline fallback speaks VLM message)
    r2 = eng.trigger_vlm_describe("start")
    assert r2["action"] == "started"
    time.sleep(0.15)
    assert len(spoken) == 1
    assert spoken[0][1] == "vlm"
    assert "người" in spoken[0][0].lower()
    assert eng.get_vlm_status()["last_fallback"] is True


def test_vlm_tts_waits_for_current_speech_unless_ultrasonic_emergency():
    from backend.engine import EdgePipelineEngine

    eng = EdgePipelineEngine()
    eng._speaker_bin = "/usr/bin/espeak-ng"
    eng._emergency = True  # A camera-detected emergency must not suppress VLM speech.
    eng._ultrasonic_emergency_active = False
    assert eng._tts_job_lock.acquire(blocking=False)
    eng._tts_current_rank = 1
    generation = eng._tts_generation
    preempted = []
    eng._preempt_speech = lambda: preempted.append(True)
    try:
        result = eng.speak_tts("Mô tả cảnh từ VLM.", priority="vlm", auto=True)
        assert result["hardware_played"] is True
        assert eng._tts_pending is not None
        assert eng._tts_pending[0] == "Mô tả cảnh từ VLM."
        assert eng._tts_generation == generation
        assert preempted == []

        eng._tts_pending = None
        eng._ultrasonic_emergency_active = True
        blocked = eng.speak_tts("Mô tả cảnh mới.", priority="vlm", auto=True)
        assert blocked["hardware_played"] is False
        assert blocked["reason"] == "emergency_active"
        assert eng._tts_pending is None

        urgent = eng.speak_tts("Dừng lại!", priority="emergency", auto=True)
        assert urgent["hardware_played"] is True
        assert eng._tts_pending is not None
        assert eng._tts_pending[0] == "Dừng lại!"
        assert eng._tts_generation > generation
        assert preempted == [True]
    finally:
        eng._tts_pending = None
        eng._tts_job_lock.release()


def test_gpio12_vlm_button_debounce_and_fallback():
    from backend.hardware.vlm_button import GpioButtonManager

    hits = []
    btn = GpioButtonManager(pin=12, on_press=lambda: hits.append(1), debounce_ms=250)
    assert btn.get_status()["pin_bcm"] == 12
    assert btn.get_status()["physical_pin"] == 32

    # Single noisy LOW sample must NOT trigger
    assert btn.process_raw_level(True, now_mono=1.00) is False
    # Second consecutive LOW sample confirms press -> triggers once
    assert btn.process_raw_level(True, now_mono=1.02) is True
    # Holding button LOW stays quiet
    assert btn.process_raw_level(True, now_mono=1.05) is False
    assert btn.process_raw_level(True, now_mono=1.40) is False
    # Release then bounce inside 250ms debounce window -> ignored
    assert btn.process_raw_level(False, now_mono=1.42) is False
    assert btn.process_raw_level(True, now_mono=1.10) is False
    assert btn.process_raw_level(True, now_mono=1.12) is False
    # Clean second press after debounce -> triggers toggle #2
    assert btn.process_raw_level(False, now_mono=1.50) is False
    assert btn.process_raw_level(True, now_mono=1.60) is False
    assert btn.process_raw_level(True, now_mono=1.62) is True
    assert len(hits) == 2




