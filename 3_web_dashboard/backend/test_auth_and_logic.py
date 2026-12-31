from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

DASH_DIR = Path(__file__).resolve().parents[1]
EDGE_DIR = DASH_DIR.parent / "2_edge_device"
for p in (str(DASH_DIR), str(EDGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import app as app_mod
from backend.auth import AuthManager
from core.free_path_advisor import build_center_blocked_followup, vi_name
from modules.audio.vi_labels import normalize_label_vi, resolve_audio_cache_path
from modules.safety.fall_detector import FallDetector, STATE_COUNTDOWN_SOS, STATE_NORMAL, STATE_SOS_TRIGGERED


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(app_mod, "auth_manager", AuthManager(users_path=tmp_path / "users.json"))
    return TestClient(app_mod.app)


def test_pole_label_and_no_free_side_phrase():
    assert normalize_label_vi("Electrical Pole") == "Cột"
    assert normalize_label_vi("pole") == "Cột"
    assert vi_name("electrical pole") == "cột"
    assert build_center_blocked_followup({"LEFT": True, "RIGHT": True}, {"LEFT": 5.0, "RIGHT": 5.0}) == ""
    assert build_center_blocked_followup({"LEFT": True, "RIGHT": False}, {"LEFT": 5.0, "RIGHT": 1.0}) == ""
    assert build_center_blocked_followup({"LEFT": False, "RIGHT": True}, {"LEFT": 1.0, "RIGHT": 5.0}) == ""
    assert resolve_audio_cache_path("bên trái trống") is None
    assert resolve_audio_cache_path("bên phải trống") is None


def test_hw_button_silences_sos_and_keeps_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from backend import engine as eng_mod

    eng = app_mod.engine
    monkeypatch.setattr(eng_mod, "SOS_EVENTS_DIR", tmp_path)
    fd = FallDetector(on_sos_triggered=lambda info: eng._on_sos_triggered(info))
    old_fd = eng._fall_detector
    old_vlm = eng.trigger_vlm_describe
    old_speak = eng.speak_tts
    old_beep = eng._play_local_beep
    old_stop = eng._stop_all_speech
    old_alerts = list(eng._alerts)
    old_unacked = eng._unacked_alerts
    old_sil = eng._sos_silenced
    old_seq = eng._sos_silence_seq
    old_ev = eng._sos_event

    calls = []
    spoken = []
    stop_calls = []
    eng._fall_detector = fd
    eng._alerts.clear()
    eng._unacked_alerts = 0
    eng._sos_silenced = False
    eng.trigger_vlm_describe = lambda action="describe": calls.append(action) or {"ok": True}
    eng.speak_tts = lambda text, **kw: spoken.append(text) or {"ok": True}
    eng._play_local_beep = lambda: None
    eng._stop_all_speech = lambda: stop_calls.append(True)
    try:
        # Normal state -> button triggers VLM toggle
        assert fd.state == STATE_NORMAL
        eng._on_hw_button_press()
        assert calls == ["toggle"]

        # Fall triggers SOS_TRIGGERED immediately (no 10s wait) and saves alert + history
        calls.clear()
        fd.trigger_simulated_fall(now=1.0)
        assert fd.state == STATE_SOS_TRIGGERED
        assert eng._sos_event is not None
        assert len(eng._alerts) == 1
        assert eng._alerts[0]["class_name"] == "FALL_SOS"
        assert (tmp_path / "fall_history.jsonl").exists()
        assert len(spoken) == 1

        # First button press stops speech/beep, clears active SOS UI, resumes NORMAL, speaks short confirmation, keeps history
        prev_seq = eng._sos_silence_seq
        eng._on_hw_button_press()
        assert fd.state == STATE_NORMAL
        assert eng._sos_silenced is True
        assert eng._sos_silence_seq == prev_seq + 1
        assert len(stop_calls) == 1
        assert spoken[-1] == "Đã tắt cảnh báo"
        assert eng._sos_event is None
        assert eng.get_sos_status()["sos_active"] is False
        assert len(eng._alerts) == 1
        assert calls == []

        # Second button press after resuming toggles VLM normally
        eng._on_hw_button_press()
        assert calls == ["toggle"]

        # Dashboard cancel is safe no-op after device already cleared active popup; history stays saved
        assert eng.cancel_sos(reason="caregiver_dashboard")["cancelled"] is False
        assert eng._sos_event is None
        assert eng.get_sos_status()["sos_active"] is False
        assert len(eng._alerts) == 1
    finally:
        eng._fall_detector = old_fd
        eng.trigger_vlm_describe = old_vlm
        eng.speak_tts = old_speak
        eng._play_local_beep = old_beep
        eng._stop_all_speech = old_stop
        eng._alerts.clear()
        eng._alerts.extend(old_alerts)
        eng._unacked_alerts = old_unacked
        eng._sos_silenced = old_sil
        eng._sos_silence_seq = old_seq
        eng._sos_event = old_ev


def test_rbac_auth_user_and_admin(client: TestClient):
    # Unauthenticated access blocked
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/models").status_code == 401
    assert client.get("/api/settings").status_code == 401
    assert client.post("/api/auth/login", json={"username": "user", "password": "wrong"}).status_code == 401

    # Login as relative user
    r = client.post("/api/auth/login", json={"username": "user", "password": "user123"})
    assert r.status_code == 200
    assert r.json()["user"]["role"] == "user"

    # User sees sanitized telemetry only
    st = client.get("/api/status")
    assert st.status_code == 200
    data = st.json()["data"]
    assert "model" not in data
    assert "tracker" not in data
    assert "hardware" not in data
    assert "system" not in data
    assert "warnings" not in data
    assert "tts" in data and "gps" in data

    # User sees & updates simple settings only
    us = client.get("/api/settings")
    assert us.status_code == 200
    s_keys = set(us.json()["settings"].keys())
    assert "speaker_volume" in s_keys
    assert "emergency_distance_m" in s_keys
    assert "ultrasonic_trig_pin" not in s_keys
    assert "vlm_url" not in s_keys

    assert client.put("/api/settings", json={"speaker_volume": 75}).status_code == 200
    r_emg = client.put("/api/settings", json={"emergency_distance_m": 1.65})
    assert r_emg.status_code == 200
    assert r_emg.json()["settings"]["emergency_distance_m"] == 1.65
    assert client.put("/api/settings", json={"emergency_distance_m": 0.1}).status_code == 422
    assert client.put("/api/settings", json={"emergency_distance_m": 4.0}).status_code == 422
    from backend import app as app_mod
    assert app_mod.engine.ultrasonic.emergency_distance_m == 1.65
    if app_mod.engine._fusion_engine is not None:
        assert app_mod.engine._fusion_engine.emergency_distance_m == 1.65
        if getattr(app_mod.engine._fusion_engine, "free_path_advisor", None) is not None:
            assert app_mod.engine._fusion_engine.free_path_advisor.p0_us_dist_m == 1.65
    assert client.put("/api/settings", json={"ultrasonic_trig_pin": 18}).status_code == 403
    assert client.put("/api/settings", json={"conf_threshold": 0.4}).status_code == 403

    # User blocked from admin endpoints
    for path in ("/api/models", "/api/trackers", "/api/hardware", "/api/logs", "/api/warnings", "/api/training/models", "/api/vlm/status"):
        assert client.get(path).status_code == 403, f"user must not GET {path}"
    assert client.post("/api/sos/simulate", json={"action": "fall"}).status_code == 403
    assert client.post("/api/hardware/reconnect").status_code == 403
    assert client.post("/api/imu/set_zero").status_code == 403

    # Logout and login as admin
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").status_code == 401

    ra = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    assert ra.status_code == 200
    assert ra.json()["user"]["role"] == "admin"

    assert client.get("/api/models").status_code == 200
    assert client.get("/api/hardware").status_code == 200
    assert client.get("/api/logs").status_code == 200
    assert "ultrasonic_trig_pin" in client.get("/api/settings").json()["settings"]

    # head_shake and direct trigger simulation removed
    assert client.post("/api/sos/simulate", json={"action": "head_shake"}).status_code == 422
    assert client.post("/api/sos/simulate", json={"action": "trigger"}).status_code == 422


def test_quick_login_buttons(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    r_user = client.post("/api/auth/quick-login", json={"role": "user"})
    assert r_user.status_code == 200
    assert r_user.json()["user"]["role"] == "user"
    assert client.get("/api/models").status_code == 403

    r_admin = client.post("/api/auth/quick-login", json={"role": "admin"})
    assert r_admin.status_code == 200
    assert r_admin.json()["user"]["role"] == "admin"
    assert client.get("/api/models").status_code == 200

    assert client.post("/api/auth/quick-login", json={"role": "root"}).status_code == 422

    monkeypatch.setenv("BLINDNAV_QUICK_LOGIN", "0")
    assert client.post("/api/auth/quick-login", json={"role": "admin"}).status_code == 403


def test_geofence_completely_removed(client: TestClient):
    assert resolve_audio_cache_path("cảnh báo! bạn đã rời khỏi vùng an toàn.") is None
    assert resolve_audio_cache_path("bạn đã quay lại vùng an toàn.") is None
    r_login = client.post("/api/auth/quick-login", json={"role": "admin"})
    assert r_login.status_code == 200
    assert client.post("/api/gps/set_home").status_code == 404
    data = client.get("/api/status").json()["data"]
    assert "geofence_breach" not in data
    assert "geofence_radius_m" not in data["gps"]
    assert "home_distance_m" not in data["gps"]
    settings = client.get("/api/settings").json()["settings"]
    assert "geofence_radius_m" not in settings
    assert "home_lat" not in settings
    assert client.post("/api/hardware/simulate", json={"scenario": "geofence"}).status_code == 400


def test_no_hardware_mockup_fallback_and_real_exit(client: TestClient):
    from backend.exceptions import EventLogger
    from backend.hardware.camera import CameraManager
    from backend.hardware.gps import GpsManager
    from backend.hardware.ultrasonic import UltrasonicManager
    from backend.hardware.vlm_button import GpioButtonManager
    from modules.sensors.mpu6050_driver import MPU6050Driver

    ev = EventLogger()
    cam = CameraManager(events=ev, device_id=99, allow_video_fallback=False)
    us = UltrasonicManager(events=ev)
    gps = GpsManager(events=ev, port="COM254_NONE")
    btn = GpioButtonManager(pin=12, events=ev)
    mpu = MPU6050Driver(allow_simulation=False)
    cam.start()
    us.start()
    gps.start()
    btn.start()
    mpu.start()
    try:
        cam_st = cam.get_status()
        assert cam_st["mode"] == "error"
        assert cam_st["status"] == "error"
        assert cam_st["simulated"] is False

        us_r = us.get_reading()
        assert us_r["distance_m"] is None
        assert us_r["status"] == "error"
        assert us_r["simulated"] is False

        gps_d = gps.get_data()
        assert gps_d["lat"] is None and gps_d["lng"] is None
        assert gps_d["status"] == "error"
        assert gps_d["simulated"] is False

        btn_st = btn.get_status()
        assert btn_st["status"] == "error"
        assert btn_st["simulated"] is False

        mpu_st = mpu.get_status()
        assert mpu_st["status"] == "error"
        assert mpu_st["simulated"] is False
    finally:
        cam.stop()
        us.stop()
        gps.stop()
        btn.stop()
        mpu.stop()

    assert client.post("/api/auth/quick-login", json={"role": "admin"}).status_code == 200
    assert client.post("/api/hardware/simulate", json={"scenario": "emergency"}).status_code == 200
    st_sim = client.get("/api/status").json()["data"]
    assert st_sim["ultrasonic"]["distance_m"] == 0.62
    assert st_sim["ultrasonic"]["simulated"] is True

    assert client.post("/api/hardware/simulate", json={"scenario": "real"}).status_code == 200
    st_real = client.get("/api/status").json()["data"]
    assert st_real["ultrasonic"]["simulated"] is False
    assert st_real["ultrasonic"]["distance_m"] is None
    assert st_real["ultrasonic"]["status"] == "error"

    # Pruned settings must not be accepted as editable API fields
    from backend.app import SettingsUpdateRequest
    for removed in (
        "ultrasonic_poll_rate_hz",
        "vlm_max_size",
        "vlm_timeout_s",
        "target_stream_fps",
        "jpeg_quality",
        "alert_cooldown_s",
        "fall_free_fall_g",
        "fall_ml_consec_hits",
        "fall_low_height_confirm_s",
    ):
        assert removed not in SettingsUpdateRequest.model_fields


def test_user_telemetry_exposes_honest_hw_errors(client: TestClient):
    assert client.post("/api/auth/quick-login", json={"role": "user"}).status_code == 200
    data = client.get("/api/status").json()["data"]
    assert "camera_status" in data
    assert "camera_error" in data
    assert "status" in data["imu"] and "available" in data["imu"]
    assert "status" in data["ultrasonic"]
    assert "status" in data["gps"]
