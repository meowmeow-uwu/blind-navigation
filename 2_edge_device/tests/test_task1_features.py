"""Unit tests for Task 1: FreePathAdvisor, MPU6050Driver filter, and 4-Stage FallDetector FSM."""

from __future__ import annotations

import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parents[1]
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from core.free_path_advisor import FreePathAdvisor, build_center_blocked_followup, compute_ttc, map_corridor_zone
from modules.safety.fall_detector import (
    FallDetector,
    STATE_COUNTDOWN_SOS,
    STATE_FREE_FALL,
    STATE_NORMAL,
    STATE_POST_FALL_CHECK,
    STATE_SOS_TRIGGERED,
)
from modules.sensors.mpu6050_driver import MPU6050Driver


def test_corridor_mapping_and_ttc():
    assert map_corridor_zone((0, 0, 100, 100), 640) == "LEFT"
    assert map_corridor_zone((280, 0, 360, 100), 640) == "CENTER"
    assert map_corridor_zone((500, 0, 620, 100), 640) == "RIGHT"
    assert math.isinf(compute_ttc(2.0, 0.2))
    assert compute_ttc(2.0, 1.0) == 2.0


def test_tc02_free_path_p1_and_cooldown():
    adv = FreePathAdvisor()
    obs = [{"track_id": 1, "class_name": "person", "bbox": [270, 100, 370, 400], "distance_m": 1.2, "closing_speed_mps": 0.0}]
    cue1 = adv.advise(obs, frame_width=640, us_distance_m=1.2, now=10.0)
    assert cue1.priority == "P1"
    assert cue1.free_direction == "RIGHT"
    assert cue1.should_speak is True
    assert "có người phía trước" in cue1.text.lower()
    assert "trống" not in cue1.text.lower()
    assert build_center_blocked_followup(cue1.zone_clear, cue1.zone_distances) == ""

    # Same stationary obstacle within 4s -> suppressed
    cue2 = adv.advise(obs, frame_width=640, us_distance_m=1.2, now=12.0)
    assert cue2.should_speak is False

    # Dropped >= 0.5m -> re-announced
    obs_closer = [{"track_id": 1, "class_name": "person", "bbox": [270, 100, 370, 400], "distance_m": 0.7, "closing_speed_mps": 0.0}]
    cue3 = adv.advise(obs_closer, frame_width=640, us_distance_m=0.7, now=12.5)
    assert cue3.priority == "P0" and cue3.should_speak is True


def test_tc03_ttc_p0_priority():
    adv = FreePathAdvisor()
    obs = [
        {"track_id": 10, "class_name": "car", "bbox": [260, 120, 380, 360], "distance_m": 2.4, "closing_speed_mps": 2.0},
        {"track_id": 11, "class_name": "chair", "bbox": [290, 200, 350, 380], "distance_m": 1.5, "closing_speed_mps": 0.0},
    ]
    cue = adv.advise(obs, frame_width=640, now=5.0)
    assert cue.priority == "P0"
    assert cue.beep_pattern == "rapid"
    assert cue.top_track_id == 10
    assert cue.top_ttc_sec == 1.2
    assert "có ô tô phía trước" in cue.text.lower()
    assert "lao tới" not in cue.text.lower()


def test_all_three_zones_blocked_and_p2():
    adv = FreePathAdvisor()
    blocked = [
        {"track_id": 1, "class_name": "person", "bbox": [20, 100, 120, 300], "distance_m": 1.2},
        {"track_id": 2, "class_name": "person", "bbox": [260, 100, 380, 300], "distance_m": 0.9},
        {"track_id": 3, "class_name": "person", "bbox": [520, 100, 620, 300], "distance_m": 1.4},
    ]
    cue = adv.advise(blocked, frame_width=640, us_distance_m=0.9, now=1.0)
    assert cue.priority == "P1" and cue.free_direction == "STOP_OR_SLOW"
    assert "có người" in cue.text.lower()
    assert "trống" not in cue.text.lower()
    assert "hẹp" not in cue.text.lower()

    adv.reset()
    side = [{"track_id": 5, "class_name": "car", "bbox": [10, 100, 120, 300], "distance_m": 1.5}]
    cue_p2 = adv.advise(side, frame_width=640, now=1.0)
    assert cue_p2.priority == "P2"
    assert "có ô tô bên trái" in cue_p2.text.lower()
    assert "trống" not in cue_p2.text.lower()


def test_tc04_fall_fsm_full_sequence_and_sos():
    events = []
    sos_calls = []
    fd = FallDetector(on_state_change=lambda o, n, _: events.append((o, n)), on_sos_triggered=lambda p: sos_calls.append(p))

    t = 0.0
    # 1. Calm upright baseline
    for _ in range(10):
        assert fd.update(1.0, 2.0, 0.0, 0.0, now=t) == STATE_NORMAL
        t += 0.02

    # 2. Free-fall |a| < 0.45g for >= 60ms
    for _ in range(5):
        fd.update(0.25, 30.0, 10.0, 5.0, now=t)
        t += 0.02
    assert fd.state == STATE_FREE_FALL

    # 3. Impact |a| > 2.5g
    fd.update(2.9, 120.0, 40.0, 25.0, now=t)
    t += 0.02
    assert fd.state == STATE_POST_FALL_CHECK or fd.state == "IMPACT"
    if fd.state == "IMPACT":
        fd.update(1.4, 40.0, 65.0, 40.0, now=t)
        t += 0.02
    assert fd.state == STATE_POST_FALL_CHECK

    # 4. Lying still tilted (>55 deg) for >= 2.5s
    for _ in range(140):
        fd.update(1.02, 5.0, 72.0, 18.0, now=t)
        t += 0.02
        if fd.state == STATE_COUNTDOWN_SOS:
            break
    assert fd.state == STATE_COUNTDOWN_SOS

    # 5. Wait 10s countdown -> SOS_TRIGGERED
    fd.tick(now=t + 10.1)
    assert fd.state == STATE_SOS_TRIGGERED
    assert len(sos_calls) == 1
    assert sos_calls[0]["impact_g"] >= 2.9


def test_tc05_button_cancel_and_no_shake_cancel():
    cancelled = []
    fd = FallDetector(on_sos_cancelled=lambda r: cancelled.append(r))
    t = 0.0
    fd.trigger_simulated_fall(now=t)
    assert fd.state == STATE_COUNTDOWN_SOS
    assert fd.update(1.0, 150.0, 0.0, 0.0, gz_dps=150.0, now=t + 0.1) == STATE_COUNTDOWN_SOS
    assert fd.update(1.0, 160.0, 0.0, 0.0, gz_dps=-160.0, now=t + 0.35) == STATE_COUNTDOWN_SOS
    assert fd.update(1.0, 155.0, 0.0, 0.0, gz_dps=155.0, now=t + 0.6) == STATE_COUNTDOWN_SOS
    assert cancelled == []
    assert fd.cancel(reason="gpio_button") is True
    assert fd.state == STATE_NORMAL
    assert cancelled == ["gpio_button"]


def test_tc06_no_false_positive_walking_and_recover():
    fd = FallDetector()
    t = 0.0
    # 1. Brisk walking (0.55g .. 1.45g) -> stays NORMAL
    for i in range(150):
        svm = 1.0 + 0.45 * math.sin(i * 0.5)
        assert fd.update(svm, 40.0, 4.0 * math.sin(i * 0.2), 3.0, now=t) == STATE_NORMAL
        t += 0.02
    # 2. Brief low-g dip (0.2g) with NO >2.5g impact -> never triggers COUNTDOWN_SOS
    for i in range(60):
        svm = 0.2 if i < 5 else 1.2
        st = fd.update(svm, 40.0, 5.0, 3.0, now=t)
        assert st not in (STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED)
        t += 0.02
    assert fd.state == STATE_NORMAL
    # 3. Strong impact followed by standing straight back up -> recovers to NORMAL
    fd.update(3.5, 90.0, 20.0, 10.0, now=t)
    t += 0.02
    fd.update(1.2, 20.0, 5.0, 2.0, now=t)
    t += 0.8
    assert fd.update(1.0, 3.0, 2.0, 1.0, now=t) == STATE_NORMAL


def test_mpu6050_complementary_filter():
    drv = MPU6050Driver(allow_simulation=True)
    t = 100.0
    for _ in range(80):
        s = drv.inject_sample(ax=0.866, ay=0.0, az=0.5, gx=0.0, gy=0.0, gz=0.0, now_mono=t)
        t += 0.02
    assert abs(s.pitch_deg - 60.0) < 3.0
    assert abs(s.svm_g - 1.0) < 0.05
