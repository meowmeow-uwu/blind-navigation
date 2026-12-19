"""
gps.py - Quản lý module GPS (UART/USB Serial NMEA) chống crash
==============================================================
- Tự dò cổng GPS thực tế trên Raspberry Pi 4 (`/dev/serial0`, `/dev/ttyAMA0`, `/dev/ttyUSB0`, `/dev/ttyACM0`).
- Bộ phân tích NMEA thuần Python ($GPGGA/$GNGGA/$GPRMC/$GNRMC) không bắt buộc `pynmea2`.
- Nếu thiếu `pyserial` hoặc không có module GPS / chưa fix vệ tinh -> phát WARNING rõ ràng,
  giữ hệ thống hoạt động bình thường với tọa độ mô phỏng hoặc tọa độ gần nhất.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from ..exceptions import EventLogger

logger = logging.getLogger("blindnav.gps")

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    serial = None
    HAS_SERIAL = False


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _dm_to_deg(raw: str, hemi: str) -> Optional[float]:
    if not raw or not hemi:
        return None
    try:
        val = float(raw)
        deg = int(val // 100)
        minutes = val - deg * 100
        dec = deg + minutes / 60.0
        if hemi in ("S", "W"):
            dec = -dec
        return dec
    except ValueError:
        return None


def parse_nmea_sentence(line: str) -> Dict[str, Any]:
    """Zero-dependency NMEA parser for GGA and RMC sentences."""
    if not line.startswith("$"):
        return {}
    body = line.split("*", 1)[0]
    parts = body.split(",")
    if len(parts) < 6:
        return {}
    talker = parts[0][3:] if len(parts[0]) >= 6 else parts[0][1:]
    out: Dict[str, Any] = {}

    if talker == "GGA" and len(parts) >= 9:
        fix = parts[6]
        if fix and fix != "0":
            lat = _dm_to_deg(parts[2], parts[3])
            lng = _dm_to_deg(parts[4], parts[5])
            if lat is not None and lng is not None:
                out["lat"] = lat
                out["lng"] = lng
                out["fix"] = True
        try:
            out["satellites"] = int(parts[7]) if parts[7] else 0
        except ValueError:
            pass
        try:
            out["hdop"] = float(parts[8]) if parts[8] else 99.9
        except ValueError:
            pass
    elif talker == "RMC" and len(parts) >= 9:
        status = parts[2]
        if status == "A":
            lat = _dm_to_deg(parts[3], parts[4])
            lng = _dm_to_deg(parts[5], parts[6])
            if lat is not None and lng is not None:
                out["lat"] = lat
                out["lng"] = lng
                out["fix"] = True
            try:
                knots = float(parts[7]) if parts[7] else 0.0
                out["speed_mps"] = knots * 0.514444
            except ValueError:
                pass
            try:
                out["heading_deg"] = float(parts[8]) if parts[8] else 0.0
            except ValueError:
                pass
    return out


class GpsManager:
    CANDIDATE_PORTS = ["/dev/serial0", "/dev/ttyAMA0", "/dev/ttyUSB0", "/dev/ttyACM0"]

    def __init__(
        self,
        events: EventLogger,
        port: str = "auto",
        baudrate: int = 9600,
        home_lat: float = 16.0738,
        home_lng: float = 108.1499,
        geofence_radius_m: float = 250.0,
    ):
        self.events = events
        self.configured_port = port
        self.baudrate = int(baudrate)
        self.home_lat = float(home_lat)
        self.home_lng = float(home_lng)
        self.geofence_radius_m = float(geofence_radius_m)

        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._ser = None

        self.active_port: str = ""
        self.available: bool = False
        self.simulated: bool = True
        self.has_fix: bool = False
        self.status: str = "warning"
        self.message: str = "Đang khởi tạo module GPS..."
        self.last_error: str = ""

        self._lat: float = self.home_lat
        self._lng: float = self.home_lng
        self._heading_deg: float = 35.0
        self._speed_mps: float = 0.0
        self._satellites: int = 0
        self._hdop: float = 99.9
        self._last_fix_ts: float = 0.0
        self._trail: Deque[List[float]] = deque(maxlen=80)
        self._trail.append([self.home_lat, self.home_lng])
        self._sim_override: Optional[Tuple[float, float]] = None

    def _find_port(self) -> str:
        if self.configured_port and self.configured_port != "auto":
            return self.configured_port if os.path.exists(self.configured_port) else ""
        for p in self.CANDIDATE_PORTS:
            if os.path.exists(p):
                return p
        return ""

    def start(self) -> None:
        self.stop()
        self._open_serial_or_warn()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="GpsReader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.6)
        self._close_serial()

    def _close_serial(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def _open_serial_or_warn(self) -> None:
        self._close_serial()
        if not HAS_SERIAL:
            self.available = False
            self.simulated = True
            self.status = "warning"
            self.last_error = "Chưa cài thư viện pyserial"
            self.message = "Thiếu thư viện pyserial cho module GPS. Hệ thống vẫn chạy với tọa độ mô phỏng."
            self.events.set_warning(
                "hw.gps",
                "GPS",
                "GPS_SERIAL_LIB_MISSING",
                self.message,
                degraded_mode="simulated",
            )
            return

        port = self._find_port()
        if not port:
            self.available = False
            self.simulated = True
            self.active_port = ""
            self.status = "warning"
            self.last_error = "Không tìm thấy cổng serial GPS (/dev/serial0, /dev/ttyAMA0, /dev/ttyUSB0)"
            self.message = "Không phát hiện module GPS phần cứng. Hệ thống vẫn chạy với tọa độ mặc định/mô phỏng."
            self.events.set_warning(
                "hw.gps",
                "GPS",
                "GPS_MISSING",
                self.message,
                degraded_mode="simulated",
            )
            return

        try:
            self._ser = serial.Serial(port, baudrate=self.baudrate, timeout=1.0)
            self.active_port = port
            self.available = True
            self.simulated = False
            self.last_error = ""
            self.status = "warning"
            self.message = f"Đã kết nối cổng GPS {port} ({self.baudrate} baud), đang chờ tín hiệu vệ tinh (fix)..."
            self.events.set_warning(
                "hw.gps",
                "GPS",
                "GPS_WAITING_FIX",
                self.message,
                degraded_mode="waiting_fix",
            )
        except Exception as exc:
            self._ser = None
            self.available = False
            self.simulated = True
            self.active_port = ""
            self.status = "warning"
            self.last_error = str(exc)
            self.message = f"Không thể mở cổng GPS {port} ({exc}). Vẫn tiếp tục chạy ở chế độ mô phỏng."
            self.events.set_warning(
                "hw.gps",
                "GPS",
                "GPS_PORT_ERROR",
                self.message,
                degraded_mode="simulated",
            )

    def _loop(self) -> None:
        while self._running:
            if self._ser is None:
                time.sleep(0.5)
                continue

            try:
                raw = self._ser.readline()
                if not raw:
                    if self.has_fix and (time.time() - self._last_fix_ts > 8.0):
                        self.has_fix = False
                        self.status = "warning"
                        self.message = f"Module GPS {self.active_port} tạm mất fix vệ tinh — giữ tọa độ gần nhất."
                        self.events.set_warning(
                            "hw.gps",
                            "GPS",
                            "GPS_NO_FIX",
                            self.message,
                            degraded_mode="last_known",
                        )
                    continue

                line = raw.decode("ascii", errors="ignore").strip()
                parsed = parse_nmea_sentence(line)
                if not parsed:
                    continue

                with self._lock:
                    if "satellites" in parsed:
                        self._satellites = parsed["satellites"]
                    if "hdop" in parsed:
                        self._hdop = parsed["hdop"]
                    if "speed_mps" in parsed:
                        self._speed_mps = parsed["speed_mps"]
                    if "heading_deg" in parsed:
                        self._heading_deg = parsed["heading_deg"]
                    if parsed.get("fix") and "lat" in parsed and "lng" in parsed:
                        self._lat = parsed["lat"]
                        self._lng = parsed["lng"]
                        self._last_fix_ts = time.time()
                        self.has_fix = True
                        self.status = "ok"
                        self.message = f"GPS {self.active_port} đã khóa tọa độ ({self._satellites} vệ tinh)."
                        if not self._trail or haversine_m(self._trail[-1][0], self._trail[-1][1], self._lat, self._lng) > 1.5:
                            self._trail.append([round(self._lat, 6), round(self._lng, 6)])
                        self.events.clear_warning("hw.gps", resolved_msg=self.message)
            except Exception as exc:
                self.last_error = str(exc)
                self.available = False
                self.simulated = True
                self.has_fix = False
                self.status = "warning"
                self.message = f"Lỗi đọc dữ liệu GPS ({exc}). Chuyển sang giữ tọa độ/mô phỏng."
                self.events.set_warning(
                    "hw.gps",
                    "GPS",
                    "GPS_READ_ERROR",
                    self.message,
                    degraded_mode="simulated",
                )
                self._close_serial()
                time.sleep(0.5)

    def reconnect(self) -> Dict[str, Any]:
        self._open_serial_or_warn()
        return self.get_status()

    def set_home(self, lat: Optional[float] = None, lng: Optional[float] = None, radius_m: Optional[float] = None) -> None:
        with self._lock:
            if lat is not None and lng is not None:
                self.home_lat = float(lat)
                self.home_lng = float(lng)
            else:
                self.home_lat = self._lat
                self.home_lng = self._lng
            if radius_m is not None:
                self.geofence_radius_m = max(10.0, float(radius_m))

    def set_simulated_location(self, lat: float, lng: float, speed_mps: float = 0.0) -> None:
        with self._lock:
            self._sim_override = (float(lat), float(lng))
            self._lat = float(lat)
            self._lng = float(lng)
            self._speed_mps = float(speed_mps)
            self._trail.append([round(self._lat, 6), round(self._lng, 6)])

    def clear_simulated_override(self) -> None:
        with self._lock:
            self._sim_override = None
            if self.simulated:
                self._lat = self.home_lat
                self._lng = self.home_lng
                self._speed_mps = 0.0

    def get_data(self) -> Dict[str, Any]:
        with self._lock:
            dist_home = round(haversine_m(self._lat, self._lng, self.home_lat, self.home_lng), 1)
            breach = dist_home > self.geofence_radius_m
            return {
                "lat": round(self._lat, 6),
                "lng": round(self._lng, 6),
                "home_lat": round(self.home_lat, 6),
                "home_lng": round(self.home_lng, 6),
                "geofence_radius_m": round(self.geofence_radius_m, 1),
                "home_distance_m": dist_home,
                "geofence_breach": breach,
                "heading_deg": round(self._heading_deg, 1),
                "speed_mps": round(self._speed_mps, 2),
                "satellites": self._satellites if not self.simulated else 0,
                "hdop": round(self._hdop, 1) if self._hdop < 99 else None,
                "has_fix": self.has_fix,
                "simulated": self.simulated,
                "status": self.status,
                "trail": list(self._trail),
            }

    def get_status(self) -> Dict[str, Any]:
        data = self.get_data()
        return {
            "name": "GPS Module",
            "status": self.status,
            "available": self.available,
            "simulated": self.simulated,
            "has_fix": self.has_fix,
            "has_pyserial": HAS_SERIAL,
            "port": self.active_port or self.configured_port,
            "baudrate": self.baudrate,
            "lat": data["lat"],
            "lng": data["lng"],
            "satellites": data["satellites"],
            "message": self.message,
            "last_error": self.last_error,
        }
