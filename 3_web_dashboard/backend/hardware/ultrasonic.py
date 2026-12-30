"""
ultrasonic.py - Quản lý cảm biến siêu âm HC-SR04 chống crash
============================================================
Tái sử dụng trực tiếp `HCSR04Sensor` từ `2_edge_device/modules/sensors/ultrasonic_hcsr04.py`.
Nếu thiếu `RPi.GPIO` hoặc cảm biến không phản hồi -> phát WARNING rõ ràng và chạy tiếp
ở chế độ mô phỏng/offline mà tuyệt đối không làm sập backend.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Callable, Dict, Optional

from ..config import EDGE_DEVICE_DIR
from ..exceptions import EventLogger

logger = logging.getLogger("blindnav.ultrasonic")

if str(EDGE_DEVICE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DEVICE_DIR))

try:
    from modules.sensors.ultrasonic_hcsr04 import HAS_RPI_GPIO, HCSR04Sensor
    _IMPORT_OK = True
except Exception as exc:
    HAS_RPI_GPIO = False
    HCSR04Sensor = None
    _IMPORT_OK = False
    logger.warning("Could not import HCSR04Sensor (%s); using built-in simulated fallback.", exc)


class UltrasonicManager:
    def __init__(
        self,
        events: EventLogger,
        trig_pin: int = 27,
        echo_pin: int = 17,
        poll_rate_hz: int = 15,
        emergency_distance_m: float = 1.0,
        beam_angle_deg: float = 30.0,
    ):
        self.events = events
        self.trig_pin = int(trig_pin)
        self.echo_pin = int(echo_pin)
        self.poll_rate_hz = int(poll_rate_hz)
        self.emergency_distance_m = float(emergency_distance_m)
        self.beam_angle_deg = float(beam_angle_deg)

        self._sensor = None
        self._sim_distance: Optional[float] = None
        self._manual_sim_active: bool = False
        self._last_distance: Optional[float] = None
        self._last_ts: float = 0.0
        self._last_emergency: bool = False
        self._emergency_cb: Optional[Callable[[float], None]] = None

        self.status: str = "error"
        self.available: bool = False
        self.simulated: bool = False
        self.message: str = "Đang khởi tạo cảm biến siêu âm..."
        self.last_error: str = ""

    def set_emergency_callback(self, cb: Callable[[float], None]) -> None:
        self._emergency_cb = cb
        if self._sensor is not None:
            try:
                self._sensor.set_emergency_callback(cb)
            except Exception:
                pass

    def start(self) -> None:
        self.stop()
        self._manual_sim_active = False
        self._sim_distance = None
        self._last_distance = None
        if not _IMPORT_OK or HCSR04Sensor is None:
            self.available = False
            self.simulated = False
            self.status = "error"
            self.last_error = "Không import được driver HCSR04Sensor"
            self.message = "Lỗi: Thiếu driver cảm biến siêu âm HC-SR04."
            self.events.set_warning(
                "hw.ultrasonic",
                "HC-SR04",
                "ULTRASONIC_DRIVER_MISSING",
                self.message,
                severity="ERR",
                degraded_mode="",
            )
            return

        try:
            self._sensor = HCSR04Sensor(
                trig_pin=self.trig_pin,
                echo_pin=self.echo_pin,
                poll_rate_hz=self.poll_rate_hz,
                emergency_distance_m=self.emergency_distance_m,
                allow_simulation=False,
            )
            if self._emergency_cb:
                self._sensor.set_emergency_callback(self._emergency_cb)
            self._sensor.start()

            if self._sensor.is_simulated:
                self.available = False
                self.simulated = False
                self.status = "error"
                self.last_error = "Không có RPi.GPIO hoặc chưa đấu nối HC-SR04"
                self.message = f"Lỗi: Không kết nối được HC-SR04 (TRIG={self.trig_pin}, ECHO={self.echo_pin})."
                self.events.set_warning(
                    "hw.ultrasonic",
                    "HC-SR04",
                    "ULTRASONIC_ERROR",
                    self.message,
                    severity="ERR",
                    degraded_mode="",
                )
            else:
                self.available = True
                self.simulated = False
                self.status = "ok"
                self.last_error = ""
                self.message = f"HC-SR04 đang hoạt động (TRIG={self.trig_pin}, ECHO={self.echo_pin})."
                self.events.clear_warning("hw.ultrasonic", resolved_msg=self.message)
        except Exception as exc:
            self._sensor = None
            self.available = False
            self.simulated = False
            self.status = "error"
            self.last_error = str(exc)
            self.message = f"Lỗi khởi tạo HC-SR04: {exc}"
            self.events.set_warning(
                "hw.ultrasonic",
                "HC-SR04",
                "ULTRASONIC_ERROR",
                self.message,
                severity="ERR",
                degraded_mode="",
            )

    def stop(self) -> None:
        if self._sensor is not None:
            try:
                self._sensor.stop()
            except Exception:
                pass
            self._sensor = None

    def reconnect(self) -> Dict[str, Any]:
        self.start()
        return self.get_status()

    def set_pins(self, trig_pin: int, echo_pin: int, poll_rate_hz: Optional[int] = None) -> Dict[str, Any]:
        self.trig_pin = int(trig_pin)
        self.echo_pin = int(echo_pin)
        if poll_rate_hz is not None:
            self.poll_rate_hz = max(2, min(20, int(poll_rate_hz)))
        return self.reconnect()

    def set_emergency_distance(self, threshold_m: float) -> None:
        self.emergency_distance_m = max(0.2, min(3.5, float(threshold_m)))
        if self._sensor is not None:
            self._sensor.emergency_distance_m = self.emergency_distance_m

    def set_simulated_distance(self, distance_m: float) -> None:
        val = max(0.05, min(4.0, float(distance_m)))
        self._manual_sim_active = True
        self._sim_distance = val
        self._last_distance = val
        self._last_ts = time.time()
        self._last_emergency = val < self.emergency_distance_m
        self.simulated = True
        if self._sensor is not None and self._sensor.is_simulated:
            self._sensor.set_simulated_distance(val, manual=True)

    def clear_simulation(self) -> None:
        self._manual_sim_active = False
        self._sim_distance = None
        self.simulated = False
        if not self.available:
            self._last_distance = None
            self._last_emergency = False

    def get_reading(self) -> Dict[str, Any]:
        if self._manual_sim_active and self._sim_distance is not None:
            return {
                "distance_m": round(self._sim_distance, 2),
                "timestamp": time.time(),
                "is_emergency": self._sim_distance < self.emergency_distance_m,
                "emergency_distance_m": self.emergency_distance_m,
                "beam_angle_deg": self.beam_angle_deg,
                "simulated": True,
                "status": "warning",
            }
        if self._sensor is not None and self.available:
            try:
                dist, ts, is_emg = self._sensor.get_latest_reading()
                if dist is None:
                    diag = self._sensor.get_diagnostics() if hasattr(self._sensor, "get_diagnostics") else {}
                    reason = diag.get("last_reason") or ""
                    self.status = "error"
                    detail = f" ({reason})" if reason and reason != "ok" else ""
                    self.message = f"HC-SR04 (TRIG={self.trig_pin}, ECHO={self.echo_pin}) mất tín hiệu{detail}."
                    self.events.set_warning(
                        "hw.ultrasonic",
                        "HC-SR04",
                        "ULTRASONIC_TIMEOUT",
                        self.message,
                        severity="ERR",
                        degraded_mode="",
                    )
                else:
                    self._last_distance = round(float(dist), 2)
                    self._last_ts = ts
                    self._last_emergency = bool(is_emg)
                    if self.status != "ok":
                        self.status = "ok"
                        self.message = "HC-SR04 đang nhận tín hiệu echo ổn định."
                        self.events.clear_warning("hw.ultrasonic", resolved_msg=self.message)
                return {
                    "distance_m": self._last_distance if dist is not None else None,
                    "timestamp": ts,
                    "is_emergency": bool(is_emg) if dist is not None else False,
                    "emergency_distance_m": self.emergency_distance_m,
                    "beam_angle_deg": self.beam_angle_deg,
                    "simulated": False,
                    "status": self.status,
                }
            except Exception as exc:
                self.last_error = str(exc)
                self.status = "error"
                self.events.set_warning(
                    "hw.ultrasonic",
                    "HC-SR04",
                    "ULTRASONIC_READ_ERR",
                    f"Lỗi đọc cảm biến siêu âm: {exc}",
                    severity="ERR",
                    degraded_mode="",
                )

        return {
            "distance_m": None,
            "timestamp": time.time(),
            "is_emergency": False,
            "emergency_distance_m": self.emergency_distance_m,
            "beam_angle_deg": self.beam_angle_deg,
            "simulated": False,
            "status": "error",
        }

    def get_status(self, reading: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if reading is None:
            reading = self.get_reading()
        diag = {}
        if self._sensor is not None and hasattr(self._sensor, "get_diagnostics"):
            try:
                diag = self._sensor.get_diagnostics()
            except Exception:
                diag = {}
        return {
            "name": "Ultrasonic HC-SR04",
            "status": self.status,
            "available": self.available,
            "simulated": self.simulated,
            "has_rpi_gpio": bool(HAS_RPI_GPIO),
            "trig_pin": self.trig_pin,
            "echo_pin": self.echo_pin,
            "poll_rate_hz": self.poll_rate_hz,
            "distance_m": reading["distance_m"],
            "emergency_distance_m": self.emergency_distance_m,
            "diagnostics": diag.get("last_reason", "") if diag else "",
            "message": self.message,
            "last_error": self.last_error,
        }
