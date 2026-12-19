"""
exceptions.py - Exception hierarchy & thread-safe Event/Warning store
====================================================================
Đảm bảo mọi lỗi phần cứng, model, tracker, suy luận đều được bắt gọn,
chuyển thành cảnh báo rõ ràng (WARNING/ERROR) và tuyệt đối KHÔNG làm sập backend.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional


class EdgeAppError(Exception):
    """Base exception for all BlindNav Edge backend errors."""

    code: str = "EDGE_ERROR"
    http_status: int = 500
    severity: str = "ERROR"

    def __init__(self, message: str, *, code: Optional[str] = None, detail: Optional[str] = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        self.detail = detail or ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": False,
            "code": self.code,
            "severity": self.severity,
            "error": self.message,
            "detail": self.detail,
        }


class HardwareUnavailableError(EdgeAppError):
    code = "HARDWARE_UNAVAILABLE"
    http_status = 503
    severity = "WARN"


class CameraError(HardwareUnavailableError):
    code = "CAMERA_ERROR"


class UltrasonicError(HardwareUnavailableError):
    code = "ULTRASONIC_ERROR"


class GpsError(HardwareUnavailableError):
    code = "GPS_ERROR"


class ModelLoadError(EdgeAppError):
    code = "MODEL_LOAD_ERROR"
    http_status = 400
    severity = "ERROR"


class InferenceError(EdgeAppError):
    code = "INFERENCE_ERROR"
    http_status = 500
    severity = "WARN"


class TrackerError(EdgeAppError):
    code = "TRACKER_ERROR"
    http_status = 400
    severity = "WARN"


class ConfigValidationError(EdgeAppError):
    code = "CONFIG_INVALID"
    http_status = 422
    severity = "WARN"


@dataclass
class LogEntry:
    ts: str
    epoch: float
    src: str
    lv: str  # INFO | WARN | ERR | SYS
    msg: str
    code: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ActiveWarning:
    key: str
    source: str
    code: str
    message: str
    severity: str = "WARN"  # WARN | ERR
    since: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    count: int = 1
    degraded_mode: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "source": self.source,
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "since": self.since,
            "last_seen": self.last_seen,
            "count": self.count,
            "degraded_mode": self.degraded_mode,
        }


class EventLogger:
    """Thread-safe log ring buffer + active hardware/AI warning tracker."""

    def __init__(self, max_logs: int = 400):
        self._lock = threading.RLock()
        self._logs: Deque[LogEntry] = deque(maxlen=max_logs)
        self._warnings: Dict[str, ActiveWarning] = {}
        self._py_logger = logging.getLogger("blindnav.edge")

    def log(self, src: str, lv: str, msg: str, code: str = "") -> None:
        lv_norm = lv.upper()
        if lv_norm == "WARNING":
            lv_norm = "WARN"
        elif lv_norm == "ERROR":
            lv_norm = "ERR"

        now = time.time()
        entry = LogEntry(
            ts=time.strftime("%H:%M:%S", time.localtime(now)),
            epoch=now,
            src=src,
            lv=lv_norm,
            msg=str(msg),
            code=code,
        )
        with self._lock:
            self._logs.appendleft(entry)

        py_lv = {
            "ERR": logging.ERROR,
            "WARN": logging.WARNING,
            "SYS": logging.INFO,
            "INFO": logging.INFO,
        }.get(lv_norm, logging.INFO)
        self._py_logger.log(py_lv, "[%s] %s", src, msg)

    def set_warning(
        self,
        key: str,
        source: str,
        code: str,
        message: str,
        *,
        severity: str = "WARN",
        degraded_mode: str = "",
        log_always: bool = False,
    ) -> None:
        now = time.time()
        should_log = log_always
        with self._lock:
            existing = self._warnings.get(key)
            if existing is None:
                self._warnings[key] = ActiveWarning(
                    key=key,
                    source=source,
                    code=code,
                    message=message,
                    severity=severity,
                    since=now,
                    last_seen=now,
                    count=1,
                    degraded_mode=degraded_mode,
                )
                should_log = True
            else:
                changed = existing.message != message or existing.code != code
                existing.message = message
                existing.code = code
                existing.severity = severity
                existing.degraded_mode = degraded_mode
                existing.last_seen = now
                existing.count += 1
                if changed:
                    should_log = True

        if should_log:
            self.log(source, "ERR" if severity == "ERR" else "WARN", message, code=code)

    def clear_warning(self, key: str, resolved_msg: Optional[str] = None) -> None:
        with self._lock:
            removed = self._warnings.pop(key, None)
        if removed and resolved_msg:
            self.log(removed.source, "INFO", resolved_msg, code="RESOLVED")

    def get_warnings(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = sorted(self._warnings.values(), key=lambda w: w.last_seen, reverse=True)
            return [w.to_dict() for w in items]

    def get_logs(self, source: Optional[str] = None, level: Optional[str] = None, limit: int = 120) -> List[Dict[str, Any]]:
        with self._lock:
            entries = list(self._logs)
        if source and source != "all":
            entries = [e for e in entries if e.src == source]
        if level and level != "all":
            lv = level.upper()
            entries = [e for e in entries if e.lv == lv]
        return [e.to_dict() for e in entries[: max(1, min(limit, 400))]]

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()
        self.log("SYSTEM", "SYS", "Đã xóa nhật ký hệ thống.")
