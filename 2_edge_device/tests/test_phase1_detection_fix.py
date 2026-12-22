"""Verification tests for task_fix_stable.md — Phase 1 (Detection Recall & Accuracy)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parents[1]
DASH_ROOT = EDGE_ROOT.parent / "3_web_dashboard"
for p in (str(EDGE_ROOT), str(DASH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.config import DEFAULT_PER_CLASS_CONF, DEFAULT_SETTINGS, ROD_CLASSES
from backend.detectors import _decode_standard_yolo
from backend.tracker_manager import TrackerManager
from modules.tracking.byte_tracker import LightweightTracker


def test_phase1_config_covers_all_25_rod_classes_and_thresholds():
    runtime_cfg = json.loads((DASH_ROOT / "backend" / "runtime_config.json").read_text(encoding="utf-8"))

    assert DEFAULT_SETTINGS["conf_threshold"] == 0.25
    assert DEFAULT_SETTINGS["nms_threshold"] == 0.55
    assert DEFAULT_SETTINGS["tracker_min_hits"] == 2
    assert DEFAULT_SETTINGS["tracker_high_thresh"] == 0.25
    assert DEFAULT_SETTINGS["tracker_low_thresh"] == 0.15

    assert runtime_cfg["conf_threshold"] == 0.25
    assert runtime_cfg["nms_threshold"] == 0.55
    assert runtime_cfg["tracker_min_hits"] == 2

    for cname in ROD_CLASSES:
        key = cname.lower()
        assert key in DEFAULT_PER_CLASS_CONF, f"Missing in DEFAULT_PER_CLASS_CONF: {key}"
        assert key in runtime_cfg["per_class_conf"], f"Missing in runtime_config.json: {key}"

    for must in ("truck", "bus", "person", "car", "motorcycle"):
        assert DEFAULT_PER_CLASS_CONF[must] == 0.20
        assert runtime_cfg["per_class_conf"][must] == 0.20
    for tiny in ("stairs", "manhole"):
        assert DEFAULT_PER_CLASS_CONF[tiny] == 0.18
        assert runtime_cfg["per_class_conf"][tiny] == 0.18


def test_phase1_bytetrack_accepts_low_mid_conf_and_min_hits_2():
    bt = LightweightTracker()
    assert bt.high_thresh == 0.25
    assert bt.low_thresh == 0.15

    # Detection at conf=0.28 (previously DROPPED by hardcoded 0.45!) must track and confirm in 2 frames
    det = [{"bbox": [100, 100, 200, 300], "class_name": "Stairs", "confidence": 0.28}]
    t1 = bt.update(det)
    assert len(t1) == 0  # hits == 1 < min_hits(2)
    t2 = bt.update(det)
    assert len(t2) == 1 and t2[0].class_name == "Stairs"

    tm = TrackerManager(tracker_id="edge_bytetrack", min_hits=2, high_thresh=0.25, low_thresh=0.15)
    info = tm.get_active_info()
    assert info["high_thresh"] == 0.25
    assert info["low_thresh"] == 0.15
    assert info["min_hits"] == 2


def test_phase1_class_aware_nms_keeps_overlapping_different_classes():
    person_id = ROD_CLASSES.index("Person")
    chair_id = ROD_CLASSES.index("Chair")

    # Standard [29, 40]: Person & Chair overlap almost identically (IoU ~0.95), plus duplicate Person
    mat = np.zeros((29, 40), dtype=np.float32)
    mat[:4, 0] = [200, 200, 80, 120]
    mat[4 + person_id, 0] = 0.65
    mat[:4, 1] = [202, 202, 80, 120]
    mat[4 + chair_id, 1] = 0.42
    mat[:4, 2] = [201, 201, 80, 120]
    mat[4 + person_id, 2] = 0.31  # duplicate same-class Person -> MUST be suppressed!

    out = _decode_standard_yolo(
        mat, ROD_CLASSES, img_w=640, img_h=480,
        ratio=1.0, pad=(0.0, 0.0),
        conf_thresh=0.25, nms_thresh=0.55,
        per_class_conf=DEFAULT_PER_CLASS_CONF,
    )
    names = sorted(d["class_name"] for d in out)
    assert names == ["Chair", "Person"], f"Expected both overlapping classes kept, got {names}"


def test_phase1_ncnn_fp16_disabled():
    src = (DASH_ROOT / "backend" / "detectors.py").read_text(encoding="utf-8")
    assert "net.opt.use_fp16_packed = False" in src
    assert "net.opt.use_fp16_storage = False" in src
    assert "net.opt.use_fp16_arithmetic = False" in src
    assert "NMSBoxesBatched" in src
