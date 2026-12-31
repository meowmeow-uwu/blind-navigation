import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.safety.ensemble_fall_detector import EnsembleFallDetector, load_rot
from modules.sensors.mpu6050_driver import (
    MPU6050Driver,
    build_orthonormal_basis,
    euler_yxz_from_quat,
    is_orthonormal_3x3,
    matrix_det_3x3,
    quat_from_euler_yxz,
    rodrigues_rotation,
)


def test_quat_euler_roundtrip_and_yaw_integration():
    q = quat_from_euler_yxz(22.5, -35.0, 14.0)
    assert abs(math.sqrt(sum(v * v for v in q)) - 1.0) < 1e-6
    p, y, r = euler_yxz_from_quat(q)
    assert abs(p - 22.5) < 1e-3
    assert abs(y + 35.0) < 1e-3
    assert abs(r - 14.0) < 1e-3

    rot, ok = load_rot("")
    assert ok is True
    drv = MPU6050Driver(allow_simulation=True, rot_matrix=rot.tolist())
    up = rot.T.dot(np.array([0.0, 1.0, 0.0]))
    gy_yaw = rot.T.dot(np.array([0.0, 40.0, 0.0]))  # +40 deg/s around +Y (UP)
    t = 5.0
    drv.inject_sample(float(up[0]), float(up[1]), float(up[2]), now_mono=t)
    for _ in range(25):
        t += 0.02
        s = drv.inject_sample(
            float(up[0]), float(up[1]), float(up[2]),
            gx=float(gy_yaw[0]), gy=float(gy_yaw[1]), gz=float(gy_yaw[2]),
            now_mono=t,
        )
    # 0.5s at 40 deg/s => ~20 deg yaw
    assert abs(s.yaw_deg - 20.0) < 2.0
    st = drv.get_status()
    assert abs(st["yaw_deg"] - s.yaw_deg) < 0.2
    assert len(st["q"]) == 4
    assert abs(math.sqrt(sum(v * v for v in st["q"])) - 1.0) < 1e-3


def test_set_zero_and_reset_zero_preserve_ai_frame():
    rot, _ = load_rot("")
    drv = MPU6050Driver(allow_simulation=True, rot_matrix=rot.tolist())
    th = math.radians(30.0)
    tilted = rot.T.dot(np.array([0.0, math.cos(th), -math.sin(th)]))
    t = 10.0
    for _ in range(120):
        t += 0.02
        drv.inject_sample(float(tilted[0]), float(tilted[1]), float(tilted[2]), now_mono=t)

    st_before = drv.get_status()
    assert abs(st_before["pitch_deg"] + 30.0) < 3.0

    z = drv.set_zero(apply_to_ai=False)
    assert z["zero_active"] is True
    assert z["apply_to_ai"] is False
    st_zero = drv.get_status()
    assert st_zero["zero_active"] is True
    assert st_zero["display_pitch_deg"] == 0.0
    assert st_zero["display_roll_deg"] == 0.0
    assert st_zero["display_yaw_deg"] == 0.0
    # AI frame pitch must remain unaffected when apply_to_ai=False
    assert abs(st_zero["pitch_deg"] - st_before["pitch_deg"]) < 0.1

    # One more sample at the same pose stays near 0° display
    t += 0.02
    s_after = drv.inject_sample(float(tilted[0]), float(tilted[1]), float(tilted[2]), now_mono=t)
    assert abs(s_after.q[0] - 1.0) < 1e-3
    st_after = drv.get_status()
    assert abs(st_after["display_pitch_deg"]) < 1.0
    assert abs(st_after["display_roll_deg"]) < 1.0

    # Reset zero restores display angles to AI frame
    rz = drv.reset_zero()
    assert rz["zero_active"] is False
    st_reset = drv.get_status()
    assert st_reset["zero_active"] is False
    assert abs(st_reset["display_pitch_deg"] - st_reset["pitch_deg"]) < 0.1
    assert abs(st_reset["display_roll_deg"] - st_reset["roll_deg"]) < 0.1


def test_set_zero_apply_to_ai_rodrigues():
    drv = MPU6050Driver(allow_simulation=True)
    # Sensor mounted tilted on +X axis
    t = 1.0
    drv.inject_sample(1.0, 0.0, 0.0, now_mono=t)
    z = drv.set_zero(apply_to_ai=True)
    assert z["apply_to_ai"] is True
    rot = z["rot_matrix"]
    assert rot is not None
    assert abs(matrix_det_3x3(rot) - 1.0) < 1e-4
    assert is_orthonormal_3x3(rot, tol=1e-4)
    # Rotated gravity vector maps to +Y
    v = np.array(rot).dot(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(v, [0.0, 1.0, 0.0], atol=1e-3)


def test_two_step_calibrate_axes_and_backup(tmp_path):
    axis_file = tmp_path / "mpu_axis.json"
    axis_file.write_text(json.dumps({"who_am_i": "0x68", "int_high_cnt": 42}), encoding="utf-8")

    drv = MPU6050Driver(allow_simulation=True)

    # Step 2 before Step 1 must raise ValueError
    with pytest.raises(ValueError):
        drv.calibrate_axes_step2(duration_s=0.05, axis_json_path=axis_file)

    # Step 1: sensor mounted sideways (+X = UP, -Y = FWD -> tilt forward puts gravity toward +Y)
    t = 10.0
    for _ in range(10):
        t += 0.02
        drv.inject_sample(1.02, 0.01, -0.02, gx=-3.0, gy=1.2, gz=-0.4, now_mono=t)
    r1 = drv.calibrate_axes_step1(duration_s=0.05)
    assert r1["step"] == 1
    assert r1["dominant_up_axis"] == "+X"

    # Step 2 with almost no tilt must fail
    drv._raw_buf.clear()
    for _ in range(5):
        t += 0.02
        drv.inject_sample(1.02, 0.01, -0.02, now_mono=t)
    with pytest.raises(ValueError):
        drv.calibrate_axes_step2(duration_s=0.05, axis_json_path=axis_file)

    # Step 2 with clear ~35 deg forward tilt (gravity rotates from +X toward +Y)
    th = math.radians(35.0)
    drv._raw_buf.clear()
    for _ in range(10):
        t += 0.02
        drv.inject_sample(math.cos(th), math.sin(th), 0.0, now_mono=t)
    r2 = drv.calibrate_axes_step2(duration_s=0.05, axis_json_path=axis_file, make_backup=True)
    assert r2["step"] == 2
    assert r2["full_3d_yaw"] is True
    assert r2["dominant_up_axis"] == "+X"
    assert r2["fwd_axis"] == "-Y"
    assert abs(r2["det"] - 1.0) < 1e-3
    assert is_orthonormal_3x3(r2["rot_to_pbl5_y"], tol=1e-3)

    # Backup file created & original metadata preserved
    baks = list(tmp_path.glob("mpu_axis.*.bak.json"))
    assert len(baks) == 1
    saved = json.loads(axis_file.read_text(encoding="utf-8"))
    assert saved["who_am_i"] == "0x68"
    assert saved["int_high_cnt"] == 42
    assert saved["full_3d_yaw"] is True
    assert "rot_to_pbl5_y" in saved
    assert "ortho_rot" in saved

    # Hot-update EnsembleFallDetector.Rot thread-safely
    det = EnsembleFallDetector(mdl_p="missing.pt", scl_p="missing.json")
    det.set_rot(r2["rot_to_pbl5_y"])
    assert det.axs_ok is True
    assert abs(float(np.linalg.det(det.Rot)) - 1.0) < 1e-3
    assert np.allclose(det.Rot.T @ det.Rot, np.eye(3), atol=1e-3)


def test_zupt_eliminates_stationary_drift_and_tracks_vertical_motion():
    rot, _ = load_rot("")
    drv = MPU6050Driver(allow_simulation=True, rot_matrix=rot.tolist())
    up = rot.T.dot(np.array([0.0, 1.0, 0.0]))
    noise_gy = rot.T.dot(np.array([0.5, 1.8, -0.4]))  # constant gyro noise < 3.2 dps
    t = 1.0
    # Feed 2 seconds of noisy stationary samples
    for _ in range(100):
        t += 0.02
        s = drv.inject_sample(
            float(up[0]), float(up[1]), float(up[2]),
            gx=float(noise_gy[0]), gy=float(noise_gy[1]), gz=float(noise_gy[2]),
            now_mono=t,
        )
    st = drv.get_status()
    assert st["stationary"] is True
    # Yaw must stay near zero (no runaway drift from 1.8 dps noise!)
    assert abs(st["yaw_deg"]) < 1.0

    # Lifting the box upward (+0.5g linear vertical accel) moves est_height_m up
    drv.set_box_height(1.0)
    lift = rot.T.dot(np.array([0.0, 1.5, 0.0]))
    for _ in range(15):
        t += 0.02
        drv.inject_sample(float(lift[0]), float(lift[1]), float(lift[2]), now_mono=t)
    st_up = drv.get_status()
    assert st_up["dz_m"] > 0.03
    assert st_up["est_height_m"] > 1.03

    # Resting stationary holds elevated height briefly, then returns smoothly after hold expires
    for _ in range(50):
        t += 0.02
        drv.inject_sample(float(up[0]), float(up[1]), float(up[2]), now_mono=t)
    assert drv.get_status()["dz_m"] > 0.15
    for _ in range(450):
        t += 0.02
        drv.inject_sample(float(up[0]), float(up[1]), float(up[2]), now_mono=t)
    st_back = drv.get_status()
    assert st_back["stationary"] is True
    assert abs(st_back["dz_m"]) < 0.05


def test_multi_direction_wizard_and_height_persist(tmp_path):
    axis_file = tmp_path / "mpu_axis.json"
    axis_file.write_text(json.dumps({"who_am_i": "0x68"}), encoding="utf-8")

    drv = MPU6050Driver(allow_simulation=True)

    def _feed(ax, ay, az, gx=0.0, gy=0.0, gz=0.0):
        drv._raw_buf.clear()
        t = 10.0
        for _ in range(10):
            t += 0.02
            drv.inject_sample(ax, ay, az, gx=gx, gy=gy, gz=gz, now_mono=t)

    # Step 0: upright (+X up) at height 1.25m with gyro bias
    _feed(1.01, 0.0, 0.0, gx=-2.5, gy=1.1, gz=-0.3)
    rz = drv.calibrate_direction("zero", height_m=1.25, duration_s=0.05)
    assert rz["direction"] == "zero"
    assert rz["box_height_m"] == 1.25
    assert "zero" in rz["recorded_directions"]
    assert abs(drv._gyro_bias[0] + 2.5) < 0.05

    # Front tilt 90 deg (front face down -> gravity reaction points toward +Y)
    _feed(0.0, 1.0, 0.0)
    rf = drv.calibrate_direction("front", duration_s=0.05)
    assert rf["direction"] == "front"
    assert 80.0 <= rf["tilt_deg"] <= 100.0

    # Back tilt 90 deg (reaction toward -Y)
    _feed(0.0, -1.0, 0.0)
    rb = drv.calibrate_direction("back", duration_s=0.05)
    assert rb["direction"] == "back"
    assert 80.0 <= rb["tilt_deg"] <= 100.0

    # Right tilt 90 deg (reaction toward +Z)
    _feed(0.0, 0.0, 1.0)
    rr = drv.calibrate_direction("right", duration_s=0.05)
    assert rr["direction"] == "right"
    assert 80.0 <= rr["tilt_deg"] <= 100.0

    # Left tilt 90 deg (reaction toward -Z)
    _feed(0.0, 0.0, -1.0)
    rl = drv.calibrate_direction("left", duration_s=0.05)
    assert rl["direction"] == "left"
    assert 80.0 <= rl["tilt_deg"] <= 100.0
    assert set(rl["recorded_directions"]) == {"zero", "front", "back", "right", "left"}

    # Apply saves backup + box_height_m + orthonormal matrix
    ra = drv.calibrate_direction("apply", height_m=1.25, axis_json_path=axis_file, make_backup=True)
    assert ra["saved"] is True
    assert ra["full_3d_yaw"] is True
    assert abs(ra["det"] - 1.0) < 1e-3
    assert is_orthonormal_3x3(ra["rot_to_pbl5_y"], tol=1e-3)
    saved = json.loads(axis_file.read_text(encoding="utf-8"))
    assert saved["box_height_m"] == 1.25
    assert len(list(tmp_path.glob("mpu_axis.*.bak.json"))) == 1

    # Reset clears recorded directions
    rrst = drv.calibrate_direction("reset")
    assert rrst["recorded_directions"] == []


def test_flip_vertical_and_drop_direction(tmp_path):
    axis_file = tmp_path / "mpu_axis.json"
    axis_file.write_text(json.dumps({"who_am_i": "0x68", "full_3d_yaw": True, "fwd_axis": "-Y"}), encoding="utf-8")

    rot, _ = load_rot("")
    drv = MPU6050Driver(allow_simulation=True, rot_matrix=rot.tolist())
    drv.set_box_height(1.0)
    t = 1.0
    # Rapid downward drop (0.35g) followed by stopping deceleration (1.6g)
    drop = rot.T.dot(np.array([0.0, 0.35, 0.0]))
    stop = rot.T.dot(np.array([0.0, 1.6, 0.0]))
    for _ in range(15):
        t += 0.02
        drv.inject_sample(float(drop[0]), float(drop[1]), float(drop[2]), now_mono=t)
    assert drv.get_status()["dz_m"] < -0.02
    # Stopping spike must not catapult the box wildly above 0
    for _ in range(5):
        t += 0.02
        drv.inject_sample(float(stop[0]), float(stop[1]), float(stop[2]), now_mono=t)
    assert drv.get_status()["dz_m"] < 0.03

    # Flip vertical + AI axis (180° about +Z preserves det=+1 and flips +Y <-> -Y)
    orig_rot = [row[:] for row in drv._rot_matrix]
    r1 = drv.flip_vertical(flip_ai_axis=True, axis_json_path=axis_file, make_backup=True)
    assert r1["vert_sign"] == -1
    assert r1["flip_ai_axis"] is True
    assert r1["saved"] is True
    assert abs(r1["rot_det"] - 1.0) < 1e-3
    assert is_orthonormal_3x3(r1["rot_matrix"], tol=1e-3)
    saved = json.loads(axis_file.read_text(encoding="utf-8"))
    assert saved["vert_sign"] == -1
    assert saved["full_3d_yaw"] is True
    assert len(list(tmp_path.glob("mpu_axis.*.bak.json"))) == 1

    # Flipping a second time restores original orientation and vert_sign=+1
    r2 = drv.flip_vertical(flip_ai_axis=True, axis_json_path=axis_file, make_backup=False)
    assert r2["vert_sign"] == 1
    assert np.allclose(r2["rot_matrix"], orig_rot, atol=1e-4)

    # Hot-update check with EnsembleFallDetector
    det = EnsembleFallDetector(mdl_p="missing.pt", scl_p="missing.json")
    det.set_rot(r1["rot_matrix"])
    assert abs(float(np.linalg.det(det.Rot)) - 1.0) < 1e-3


def test_free_fall_height_estimation_and_low_height_trigger():
    from modules.safety.fall_detector import FallDetector, STATE_COUNTDOWN_SOS

    rot, _ = load_rot("")
    drv = MPU6050Driver(allow_simulation=True, rot_matrix=rot.tolist())
    drv.set_box_height(1.0)
    t = 1.0
    # 0.36s free-fall drop: 0.5 * 9.81 * 0.36^2 ≈ 0.64m => est_height_m ≈ 0.36m (< 0.50m!)
    ff = rot.T.dot(np.array([0.0, 0.25, 0.0]))
    up = rot.T.dot(np.array([0.0, 1.0, 0.0]))
    for _ in range(18):
        t += 0.02
        drv.inject_sample(float(ff[0]), float(ff[1]), float(ff[2]), now_mono=t)
    # Land and stay still for 1.0s — height must stay held below 0.50m!
    for _ in range(50):
        t += 0.02
        drv.inject_sample(float(up[0]), float(up[1]), float(up[2]), now_mono=t)
    st = drv.get_status()
    assert st["height_source"] == "free_fall+imu"
    assert st["est_height_m"] < 0.50, st
    assert st["last_drop_m"] > 0.50, st
    assert st["min_height_m"] < 0.50, st

    # Verify FallDetector.trigger_low_height_fall
    fd = FallDetector()
    assert fd.trigger_low_height_fall(st["est_height_m"], drop_m=st["last_drop_m"], impact_g=2.4, tilt_deg=70.0, now=10.0) is True
    assert fd.state == STATE_COUNTDOWN_SOS
    assert fd.last_trigger_source == "low_height"
    assert fd.cancel(reason="gpio_button") is True


def test_lift_fast_stop_abruptly_no_dropback():
    rot, _ = load_rot("")
    drv = MPU6050Driver(allow_simulation=True, rot_matrix=rot.tolist())
    drv.set_box_height(0.40)
    t = 1.0
    lift = rot.T.dot(np.array([0.0, 1.7, 0.0]))   # strong upward lift (+0.7g)
    brake = rot.T.dot(np.array([0.0, 0.2, 0.0]))  # abrupt stop deceleration (-0.8g)
    up = rot.T.dot(np.array([0.0, 1.0, 0.0]))

    for _ in range(14):
        t += 0.02
        drv.inject_sample(float(lift[0]), float(lift[1]), float(lift[2]), now_mono=t)
    peak_h = drv.get_status()["est_height_m"]
    assert peak_h > 0.60, peak_h

    # Abrupt stop must NOT yank height sharply back down!
    for _ in range(12):
        t += 0.02
        drv.inject_sample(float(brake[0]), float(brake[1]), float(brake[2]), now_mono=t)
    # Rest stationary for 1.0s — elevated height stays held cleanly
    for _ in range(50):
        t += 0.02
        drv.inject_sample(float(up[0]), float(up[1]), float(up[2]), now_mono=t)
    st_hold = drv.get_status()
    assert st_hold["est_height_m"] >= peak_h - 0.05, (peak_h, st_hold)


def test_brisk_walking_and_shaking_never_false_trigger_low_height_fall():
    dash_root = ROOT.parent / "3_web_dashboard"
    if str(dash_root) not in sys.path:
        sys.path.insert(0, str(dash_root))
    from backend.engine import EdgePipelineEngine
    from modules.safety.fall_detector import STATE_COUNTDOWN_SOS, STATE_NORMAL

    rot, _ = load_rot("")
    drv = MPU6050Driver(allow_simulation=True, rot_matrix=rot.tolist())
    drv.set_box_height(1.0)

    eng = EdgePipelineEngine()
    eng._mpu = drv
    eng._fall_mode = "ml"
    eng.config_store._data.update({
        "fall_low_height_enabled": True,
        "fall_low_height_m": 0.40,
        "fall_low_height_confirm_s": 0.5,
    })

    # 1) 6s of brisk walking + ±18 deg strap wobble -> height stays realistic & NO false fall!
    t = 1.0
    min_h = 1.0
    for step in range(300):
        t += 0.02
        ph = 2.0 * math.pi * 2.0 * (step * 0.02)
        sway = math.radians(18.0 * math.sin(ph * 0.5))
        bounce = 1.0 + 0.50 * math.sin(ph)
        v_world = np.array([math.sin(sway) * 0.4, bounce * math.cos(sway), math.sin(sway) * bounce])
        raw_a = rot.T.dot(v_world)
        raw_g = rot.T.dot(np.array([45.0 * math.cos(ph * 0.5), 25.0 * math.sin(ph), 35.0 * math.cos(ph)]))
        s = drv.inject_sample(
            float(raw_a[0]), float(raw_a[1]), float(raw_a[2]),
            gx=float(raw_g[0]), gy=float(raw_g[1]), gz=float(raw_g[2]),
            now_mono=t,
        )
        eng._on_imu_sample(s)
        st = drv.get_status()
        min_h = min(min_h, st["est_height_m"])
    assert min_h >= 0.72, f"Walking height drifted too low: {min_h}"
    assert drv.get_status()["free_fall_recent"] is False
    assert eng._fall_detector.state == STATE_NORMAL

    # 2) 4s aggressive shaking (no free-fall) -> NO false fall!
    drv.set_box_height(1.0)
    min_h2 = 1.0
    for step in range(200):
        t += 0.02
        ph = 2.0 * math.pi * 3.5 * (step * 0.02)
        v_world = np.array([0.8 * math.sin(ph), 1.0 + 0.45 * math.cos(ph), 0.7 * math.cos(ph * 1.3)])
        raw_a = rot.T.dot(v_world)
        raw_g = rot.T.dot(np.array([90.0 * math.sin(ph), 60.0 * math.cos(ph), 80.0 * math.sin(ph)]))
        s = drv.inject_sample(
            float(raw_a[0]), float(raw_a[1]), float(raw_a[2]),
            gx=float(raw_g[0]), gy=float(raw_g[1]), gz=float(raw_g[2]),
            now_mono=t,
        )
        eng._on_imu_sample(s)
        min_h2 = min(min_h2, drv.get_status()["est_height_m"])
    assert min_h2 >= 0.72, f"Shaking height drifted too low: {min_h2}"
    assert eng._fall_detector.state == STATE_NORMAL

    # 3) Real drop from 1.0m (0.40s free-fall -> 2.8g impact -> lying still on ground) -> MUST trigger SOS!
    drv.set_box_height(1.0)
    ff = rot.T.dot(np.array([0.0, 0.2, 0.0]))
    imp = rot.T.dot(np.array([0.0, 2.8, 0.0]))
    rest_flat = rot.T.dot(np.array([0.0, 0.1, 0.995]))
    for _ in range(20):
        t += 0.02
        s = drv.inject_sample(float(ff[0]), float(ff[1]), float(ff[2]), now_mono=t)
        eng._on_imu_sample(s)
    for _ in range(3):
        t += 0.02
        s = drv.inject_sample(float(imp[0]), float(imp[1]), float(imp[2]), now_mono=t)
        eng._on_imu_sample(s)
    # Rest still for > confirm_s (use real monotonic offset via _low_height_since)
    import time as _time
    s_rest = None
    for idx in range(5):
        t += 0.02
        s_rest = drv.inject_sample(float(rest_flat[0]), float(rest_flat[1]), float(rest_flat[2]), now_mono=t)
        eng._on_imu_sample(s_rest)
        if idx == 1 and eng._low_height_since is not None:
            eng._low_height_since -= 0.6
    st3 = drv.get_status()
    assert st3["est_height_m"] < 0.25 and st3["free_fall_recent"] is True
    assert eng._fall_detector.state == STATE_COUNTDOWN_SOS
    assert eng._fall_detector.last_trigger_source == "low_height"





