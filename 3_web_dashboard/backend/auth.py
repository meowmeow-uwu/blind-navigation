from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request, WebSocket

SESSION_COOKIE_NAME = "blindnav_session"
SESSION_TTL_S = 7 * 24 * 3600
PBKDF2_ITERS = 120_000
USERS_FILE = Path(__file__).resolve().parent / "users.json"

USER_READ_SETTINGS_KEYS = frozenset({
    "device_name",
    "speaker_volume",
    "tts_enabled",
    "emergency_distance_m",
})
USER_WRITE_SETTINGS_KEYS = frozenset({
    "speaker_volume",
    "tts_enabled",
    "emergency_distance_m",
})


def _hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERS)
    return salt.hex(), digest.hex()


def _verify_password(password: str, salt_hex: str, expected_hex: str) -> bool:
    try:
        _, actual_hex = _hash_password(password, salt_hex)
        return hmac.compare_digest(actual_hex, expected_hex)
    except Exception:
        return False


class AuthManager:
    def __init__(self, users_path: Path = USERS_FILE) -> None:
        self.users_path = Path(users_path)
        self._lock = threading.RLock()
        self._users: Dict[str, Dict[str, str]] = {}
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._load_or_bootstrap()

    def _load_or_bootstrap(self) -> None:
        with self._lock:
            if self.users_path.exists():
                try:
                    raw = json.loads(self.users_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and raw:
                        self._users = raw
                        return
                except Exception:
                    pass
            admin_user = os.getenv("BLINDNAV_ADMIN_USER", "admin").strip() or "admin"
            admin_pass = os.getenv("BLINDNAV_ADMIN_PASSWORD", "admin123")
            rel_user = os.getenv("BLINDNAV_USER_USER", "user").strip() or "user"
            rel_pass = os.getenv("BLINDNAV_USER_PASSWORD", "user123")
            admin_salt, admin_hash = _hash_password(admin_pass)
            rel_salt, rel_hash = _hash_password(rel_pass)
            self._users = {
                admin_user: {
                    "role": "admin",
                    "display_name": "Quản trị kỹ thuật",
                    "salt": admin_salt,
                    "hash": admin_hash,
                },
                rel_user: {
                    "role": "user",
                    "display_name": "Người thân",
                    "salt": rel_salt,
                    "hash": rel_hash,
                },
            }
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        try:
            self.users_path.write_text(
                json.dumps(self._users, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _prune_sessions_unlocked(self, now: float) -> None:
        expired = [tok for tok, info in self._sessions.items() if float(info.get("expires_at", 0.0)) <= now]
        for tok in expired:
            self._sessions.pop(tok, None)

    def login(self, username: str, password: str) -> Optional[tuple[str, Dict[str, str]]]:
        uname = (username or "").strip()
        if not uname or not password:
            return None
        with self._lock:
            rec = self._users.get(uname)
            if not rec:
                return None
            if not _verify_password(password, rec.get("salt", ""), rec.get("hash", "")):
                return None
            now = time.time()
            self._prune_sessions_unlocked(now)
            token = secrets.token_urlsafe(32)
            profile = {
                "username": uname,
                "role": str(rec.get("role", "user")),
                "display_name": str(rec.get("display_name", uname)),
            }
            self._sessions[token] = {
                **profile,
                "created_at": now,
                "expires_at": now + SESSION_TTL_S,
            }
            return token, profile

    def login_by_role(self, role: str) -> Optional[tuple[str, Dict[str, str]]]:
        target = (role or "").strip().lower()
        if target not in ("admin", "user"):
            return None
        with self._lock:
            for uname, rec in self._users.items():
                if str(rec.get("role", "")) == target:
                    now = time.time()
                    self._prune_sessions_unlocked(now)
                    token = secrets.token_urlsafe(32)
                    profile = {
                        "username": uname,
                        "role": target,
                        "display_name": str(rec.get("display_name", uname)),
                    }
                    self._sessions[token] = {
                        **profile,
                        "created_at": now,
                        "expires_at": now + SESSION_TTL_S,
                    }
                    return token, profile
        return None

    def logout(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._lock:
            self._sessions.pop(token, None)

    def get_session(self, token: Optional[str]) -> Optional[Dict[str, str]]:
        if not token:
            return None
        now = time.time()
        with self._lock:
            info = self._sessions.get(token)
            if not info:
                return None
            if float(info.get("expires_at", 0.0)) <= now:
                self._sessions.pop(token, None)
                return None
            return {
                "username": str(info["username"]),
                "role": str(info["role"]),
                "display_name": str(info["display_name"]),
            }

    @staticmethod
    def extract_token_from_request(request: Request) -> Optional[str]:
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            tok = auth_hdr[7:].strip()
            if tok:
                return tok
        tok = request.cookies.get(SESSION_COOKIE_NAME)
        if tok:
            return tok
        return None

    @staticmethod
    def extract_token_from_ws(ws: WebSocket) -> Optional[str]:
        tok = ws.cookies.get(SESSION_COOKIE_NAME)
        if tok:
            return tok
        qtok = ws.query_params.get("token")
        if qtok:
            return qtok
        return None

    def require_user(self, request: Request) -> Dict[str, str]:
        user = self.get_session(self.extract_token_from_request(request))
        if user is None:
            raise HTTPException(status_code=401, detail="Vui lòng đăng nhập để tiếp tục.")
        return user

    def require_admin(self, request: Request) -> Dict[str, str]:
        user = self.require_user(request)
        if user.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Chỉ tài khoản admin mới có quyền truy cập chức năng này.")
        return user


def filter_settings_for_role(settings: Dict[str, Any], role: str) -> Dict[str, Any]:
    if role == "admin":
        return settings
    return {k: v for k, v in settings.items() if k in USER_READ_SETTINGS_KEYS}


def filter_telemetry_for_user(data: Dict[str, Any]) -> Dict[str, Any]:
    """Strip hardware/AI/debug internals for relative (user) accounts."""
    fp = data.get("free_path") or {}
    imu = data.get("imu") or {}
    fall = data.get("fall") or {}
    us = data.get("ultrasonic") or {}
    gps = data.get("gps") or {}
    tts = data.get("tts") or {}
    vlm = data.get("vlm") or {}
    hw = data.get("hardware") or {}
    cam = hw.get("camera") or {}
    us_hw = hw.get("ultrasonic") or {}
    gps_hw = hw.get("gps") or {}
    obstacles = [
        {
            "class_name": o.get("class_name", "vật cản"),
            "lane": o.get("lane", "center"),
            "zone": o.get("zone", "CENTER"),
            "distance_m": o.get("distance_m"),
            "is_emergency": bool(o.get("is_emergency", False)),
        }
        for o in (data.get("obstacles") or [])
    ]
    fall_safe = {
        "state": fall.get("state", "NORMAL"),
        "is_countdown": bool(fall.get("is_countdown", False)),
        "sos_active": bool(fall.get("sos_active", False)),
        "countdown_remaining_s": fall.get("countdown_remaining_s", 0.0),
        "countdown_total_s": fall.get("countdown_total_s", 10.0),
        "sos_event": fall.get("sos_event"),
        "acked": bool(fall.get("acked", False)),
        "acked_by": fall.get("acked_by", ""),
        "acked_ts": fall.get("acked_ts", 0.0),
        "silenced": bool(fall.get("silenced", False)),
        "silence_seq": int(fall.get("silence_seq", 0)),
        "has_snapshot": bool(fall.get("has_snapshot", False)),
    }
    return {
        "timestamp": data.get("timestamp"),
        "device_name": data.get("device_name", "BlindNav"),
        "emergency": bool(data.get("emergency", False)),
        "emergency_reason": data.get("emergency_reason", ""),
        "unacked_alerts": int(data.get("unacked_alerts", 0)),
        "free_path": {
            "priority": fp.get("priority", "NONE"),
            "top_class": fp.get("top_class", ""),
            "top_zone": fp.get("top_zone", ""),
            "top_distance_m": fp.get("top_distance_m"),
            "zone_distances": fp.get("zone_distances") or {},
            "zone_clear": fp.get("zone_clear") or {},
        },
        "imu": {
            "pitch_deg": imu.get("pitch_deg", 0.0),
            "roll_deg": imu.get("roll_deg", 0.0),
            "est_height_m": imu.get("est_height_m", 1.0),
            "box_height_m": imu.get("box_height_m", 1.0),
            "low_height_threshold_m": imu.get("low_height_threshold_m", 0.5),
            "low_height_enabled": bool(imu.get("low_height_enabled", True)),
            "low_height_alert": bool(imu.get("low_height_alert", False)),
            "available": bool(imu.get("available", False)),
            "simulated": bool(imu.get("simulated", False)),
            "status": str(imu.get("status", "error")),
            "message": str(imu.get("message", "")),
        },
        "fall": fall_safe,
        "sos": fall_safe,
        "sos_active": bool(data.get("sos_active", False)),
        "sos_event": data.get("sos_event"),
        "ultrasonic": {
            "distance_m": us.get("distance_m"),
            "emergency_distance_m": us.get("emergency_distance_m", 1.0),
            "status": str(us.get("status", us_hw.get("status", "error"))),
            "simulated": bool(us.get("simulated", False)),
            "message": str(us.get("message") or us_hw.get("message") or ""),
        },
        "gps": {
            "lat": gps.get("lat"),
            "lng": gps.get("lng"),
            "has_fix": bool(gps.get("has_fix", False)),
            "simulated": bool(gps.get("simulated", False)),
            "status": str(gps.get("status", gps_hw.get("status", "error"))),
            "message": str(gps_hw.get("message", "")),
            "trail": gps.get("trail") or [],
            "place_name": gps.get("place_name", ""),
            "satellites": gps.get("satellites", 0),
        },
        "obstacles": obstacles,
        "camera_available": bool(cam.get("available", False) or cam.get("mode") in ("camera", "video")),
        "camera_status": str(cam.get("status", "error")),
        "camera_mode": str(cam.get("mode", "error")),
        "camera_error": str(cam.get("last_error") or cam.get("message") or ""),
        "tts": {
            "speaker_volume": tts.get("speaker_volume", 100),
            "enabled": bool(tts.get("enabled", True)),
            "mode": tts.get("mode", "safe"),
            "beep_interval_s": tts.get("beep_interval_s", 0.0),
            "last_id": tts.get("last_id", 0),
            "last_text": tts.get("last_text", ""),
            "last_ts": tts.get("last_ts", 0.0),
            "last_priority": tts.get("last_priority", "normal"),
            "hardware_played": bool(tts.get("hardware_played", False)),
            "beep_hardware_played": bool(tts.get("beep_hardware_played", False)),
        },
        "caregiver_last_message": data.get("caregiver_last_message"),
        "vlm": {
            "active": bool(vlm.get("active", False)),
            "running": bool(vlm.get("running", False)),
            "last_text": vlm.get("last_text", ""),
            "last_error": vlm.get("last_error", ""),
            "last_ts": vlm.get("last_ts", 0.0),
            "last_fallback": bool(vlm.get("last_fallback", False)),
        },
    }
