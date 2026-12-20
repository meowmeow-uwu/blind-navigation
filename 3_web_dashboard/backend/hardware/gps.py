"""
gps.py - Quản lý module GPS (gpsd / pyserial / Linux termios fallback) chống crash
==================================================================================
Hỗ trợ đầy đủ các cách nối GPS phổ biến trên Raspberry Pi 4 & Laptop:
1. Dịch vụ `gpsd` (127.0.0.1:2947) nếu Pi đang chạy gpsd (tránh xung đột độc chiếm cổng serial).
2. Cổng UART/USB trực tiếp: `/dev/serial0`, `/dev/ttyAMA0`, `/dev/ttyUSB*`, `/dev/ttyACM*`, `/dev/ttyS0`.
   - Hỗ trợ `pyserial` VÀ fallback thuần Linux `termios` (đọc được ngay cả khi chưa cài `pyserial`).
   - Tự động dò cổng + baudrate (9600 / 38400 / 115200) có dữ liệu NMEA thực sự (`$GP/$GN/$GL/$BD`),
     tránh bám nhầm vào cổng ảo không có GPS.
3. Giải mã NMEA thuần Python (GGA / RMC / GLL) + chẩn đoán chi tiết (`nmea_sentences`, `last_nmea`,
   lỗi phân quyền `dialout`, chưa fix vệ tinh ngoài trời).
4. Không bao giờ crash khi thiếu phần cứng: phát WARNING rõ ràng và giữ tọa độ mặc định/gần nhất.
"""

from __future__ import annotations

import glob
import json
import logging
import math
import os
import select
import socket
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

try:
    import termios
    HAS_TERMIOS = True
except ImportError:
    termios = None
    HAS_TERMIOS = False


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
    """Zero-dependency NMEA parser for GGA, RMC, and GLL sentences (GP/GN/GL/BD)."""
    if not line.startswith("$"):
        return {}
    body = line.split("*", 1)[0]
    parts = body.split(",")
    if len(parts) < 5:
        return {}
    header = parts[0][1:]
    talker = header[-3:] if len(header) >= 3 else header
    out: Dict[str, Any] = {"sentence": header}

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
    elif talker == "GLL" and len(parts) >= 7:
        if parts[6] == "A":
            lat = _dm_to_deg(parts[1], parts[2])
            lng = _dm_to_deg(parts[3], parts[4])
            if lat is not None and lng is not None:
                out["lat"] = lat
                out["lng"] = lng
                out["fix"] = True
    return out


class _PosixTermiosSerial:
    """Zero-dependency Linux/Raspberry Pi serial reader using stdlib termios."""

    def __init__(self, port: str, baudrate: int = 9600, timeout: float = 0.8):
        if not HAS_TERMIOS:
            raise RuntimeError("termios not available on this OS")
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._buf = bytearray()
        self.fd = os.open(port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(self.fd)
            baud_const = getattr(termios, f"B{baudrate}", termios.B9600)
            attrs[0] = 0  # iflag
            attrs[1] = 0  # oflag
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[3] = 0  # lflag (raw)
            attrs[4] = baud_const
            attrs[5] = baud_const
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 1
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        except Exception:
            os.close(self.fd)
            raise

    def readline(self) -> bytes:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line
            wait = max(0.02, deadline - time.monotonic())
            rlist, _, _ = select.select([self.fd], [], [], min(0.15, wait))
            if not rlist:
                continue
            try:
                chunk = os.read(self.fd, 512)
                if chunk:
                    self._buf.extend(chunk)
                    if len(self._buf) > 4096:
                        del self._buf[:-1024]
            except BlockingIOError:
                continue
            except OSError:
                break
        return b""

    def close(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except Exception:
                pass
            self.fd = None


def _open_serial_port(port: str, baudrate: int, timeout: float = 0.8):
    if HAS_SERIAL:
        return serial.Serial(port, baudrate=baudrate, timeout=timeout), "pyserial"
    if HAS_TERMIOS:
        return _PosixTermiosSerial(port, baudrate=baudrate, timeout=timeout), "termios"
    raise RuntimeError("Thiếu pyserial (và OS không hỗ trợ termios)")


def _probe_port_for_nmea(port: str, baudrate: int, duration_s: float = 0.9) -> Tuple[bool, str, str]:
    """Open port briefly and verify whether NMEA sentences (`$GP/$GN/$GL/$BD`) arrive."""
    ser = None
    try:
        ser, mode = _open_serial_port(port, baudrate, timeout=0.35)
        deadline = time.monotonic() + duration_s
        saw_bytes = False
        while time.monotonic() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            saw_bytes = True
            txt = raw.decode("ascii", errors="ignore").strip()
            if txt.startswith("$") and any(k in txt[:8] for k in ("GP", "GN", "GL", "BD", "GA")):
                return True, mode, txt
        return False, mode, "no_nmea" if not saw_bytes else "non_nmea_bytes"
    except PermissionError:
        return False, "", "permission_denied"
    except Exception as exc:
        return False, "", str(exc)
    finally:
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass


def _try_connect_gpsd(timeout: float = 0.5) -> Optional[socket.socket]:
    try:
        sock = socket.create_connection(("127.0.0.1", 2947), timeout=timeout)
        sock.settimeout(1.0)
        sock.sendall(b'?WATCH={"enable":true,"json":true};\n')
        return sock
    except Exception:
        return None


class GpsManager:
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
        self.configured_port = (port or "auto").strip()
        self.baudrate = int(baudrate)
        self.home_lat = float(home_lat)
        self.home_lng = float(home_lng)
        self.geofence_radius_m = float(geofence_radius_m)

        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._ser = None
        self._gpsd_sock: Optional[socket.socket] = None
        self._gpsd_file = None

        self.active_port: str = ""
        self.active_baudrate: int = self.baudrate
        self.backend_mode: str = "simulated"  # "gpsd" | "pyserial" | "termios" | "simulated"
        self.available: bool = False
        self.simulated: bool = True
        self.has_fix: bool = False
        self.status: str = "warning"
        self.message: str = "Đang khởi tạo module GPS..."
        self.last_error: str = ""
        self.detected_ports: List[str] = []
        self.nmea_sentences: int = 0
        self.last_nmea: str = ""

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

    def _discover_candidate_ports(self) -> List[str]:
        candidates: List[str] = []
        seen = set()

        def add_if_exists(p: str) -> None:
            if not p or not os.path.exists(p):
                return
            real = os.path.realpath(p)
            if real in seen:
                return
            seen.add(real)
            candidates.append(p)

        if self.configured_port and self.configured_port not in ("auto", "gpsd"):
            add_if_exists(self.configured_port)
            return candidates

        # Priority order for Raspberry Pi 4 & USB GPS dongles
        for p in ("/dev/serial0", "/dev/ttyAMA0"):
            add_if_exists(p)
        for pattern in ("/dev/ttyUSB*", "/dev/ttyACM*"):
            for p in sorted(glob.glob(pattern)):
                add_if_exists(p)
        # /dev/ttyS0 (Pi 4 mini-UART when Bluetooth is enabled)
        add_if_exists("/dev/ttyS0")
        return candidates

    def start(self) -> None:
        self.stop()
        self._open_best_gps()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="GpsReader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.8)
        self._close_handles()

    def _close_handles(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        if self._gpsd_file is not None:
            try:
                self._gpsd_file.close()
            except Exception:
                pass
            self._gpsd_file = None
        if self._gpsd_sock is not None:
            try:
                self._gpsd_sock.close()
            except Exception:
                pass
            self._gpsd_sock = None

    def _open_best_gps(self) -> None:
        self._close_handles()
        self.detected_ports = self._discover_candidate_ports()
        self.nmea_sentences = 0
        self.last_nmea = ""
        self.has_fix = False

        # 1) Try gpsd first if configured as auto or gpsd
        if self.configured_port in ("auto", "gpsd"):
            sock = _try_connect_gpsd()
            if sock is not None:
                self._gpsd_sock = sock
                self._gpsd_file = sock.makefile("r", encoding="utf-8", errors="ignore")
                self.active_port = "gpsd://127.0.0.1:2947"
                self.backend_mode = "gpsd"
                self.available = True
                self.simulated = False
                self.last_error = ""
                self.status = "warning"
                self.message = "Đã kết nối dịch vụ gpsd (127.0.0.1:2947), đang chờ tín hiệu vệ tinh (fix)..."
                self.events.set_warning(
                    "hw.gps",
                    "GPS",
                    "GPS_WAITING_FIX",
                    self.message,
                    degraded_mode="waiting_fix",
                )
                return

        if not self.detected_ports:
            self.available = False
            self.simulated = True
            self.backend_mode = "simulated"
            self.active_port = ""
            self.status = "warning"
            self.last_error = "Không tìm thấy cổng serial GPS (/dev/serial0, /dev/ttyAMA0, /dev/ttyUSB*, /dev/ttyS0)"
            self.message = "Không phát hiện module GPS phần cứng. Hệ thống vẫn chạy với tọa độ mặc định/mô phỏng."
            self.events.set_warning("hw.gps", "GPS", "GPS_MISSING", self.message, degraded_mode="simulated")
            return

        if not (HAS_SERIAL or HAS_TERMIOS):
            self.available = False
            self.simulated = True
            self.backend_mode = "simulated"
            self.status = "warning"
            self.last_error = "Thiếu pyserial"
            self.message = "Thiếu thư viện pyserial để đọc GPS. Cài `pip install pyserial` hoặc chạy trên Linux."
            self.events.set_warning("hw.gps", "GPS", "GPS_SERIAL_LIB_MISSING", self.message, degraded_mode="simulated")
            return

        # 2) Explicit port configured -> open directly without rejecting waiting modules
        if self.configured_port not in ("auto", "gpsd"):
            port = self.detected_ports[0]
            try:
                self._ser, mode = _open_serial_port(port, self.baudrate, timeout=1.0)
                self.active_port = port
                self.active_baudrate = self.baudrate
                self.backend_mode = mode
                self.available = True
                self.simulated = False
                self.last_error = ""
                self.status = "warning"
                self.message = f"Đã mở cổng GPS {port} ({self.baudrate} baud, {mode}), đang chờ dữ liệu NMEA/fix..."
                self.events.set_warning("hw.gps", "GPS", "GPS_WAITING_FIX", self.message, degraded_mode="waiting_fix")
                return
            except PermissionError:
                self._set_permission_warning(port)
                return
            except Exception as exc:
                self._set_open_error_warning(port, str(exc))
                return

        # 3) Auto-probe candidate ports & common baudrates for real NMEA traffic
        baud_candidates = []
        for b in (self.baudrate, 9600, 38400, 115200):
            if b not in baud_candidates:
                baud_candidates.append(b)

        perm_denied_ports: List[str] = []
        for port in self.detected_ports:
            # Skip probing high-speed bauds on generic PC /dev/ttyS0 unless it's Raspberry Pi
            bauds = baud_candidates if port != "/dev/ttyS0" else [self.baudrate, 9600]
            for baud in bauds:
                ok, mode, info = _probe_port_for_nmea(port, baud, duration_s=0.75)
                if info == "permission_denied":
                    perm_denied_ports.append(port)
                    break
                if ok:
                    try:
                        self._ser, mode = _open_serial_port(port, baud, timeout=1.0)
                        self.active_port = port
                        self.active_baudrate = baud
                        self.backend_mode = mode
                        self.available = True
                        self.simulated = False
                        self.last_error = ""
                        self.last_nmea = info
                        self.nmea_sentences = 1
                        self.status = "warning"
                        self.message = (
                            f"Đã phát hiện GPS tại {port} ({baud} baud, {mode}), đang nhận NMEA — chờ khóa vệ tinh (ra chỗ thoáng trời)."
                        )
                        self.events.set_warning(
                            "hw.gps", "GPS", "GPS_WAITING_FIX", self.message, degraded_mode="waiting_fix"
                        )
                        return
                    except Exception as exc:
                        self._set_open_error_warning(port, str(exc))
                        return

        # No port produced valid NMEA
        self.available = False
        self.simulated = True
        self.backend_mode = "simulated"
        self.active_port = ""
        self.status = "warning"
        if perm_denied_ports:
            self._set_permission_warning(perm_denied_ports[0])
            return
        ports_str = ", ".join(self.detected_ports)
        self.last_error = f"Không nhận được chuỗi NMEA ($GP/$GN) trên các cổng: {ports_str}"
        self.message = (
            f"Đã quét cổng [{ports_str}] nhưng không thấy tín hiệu NMEA GPS "
            "(kiểm tra dây TX→RX, nguồn 3.3V/5V, bật UART trong raspi-config hoặc tắt serial console). "
            "Hệ thống vẫn chạy với tọa độ mặc định."
        )
        self.events.set_warning("hw.gps", "GPS", "GPS_NO_NMEA", self.message, degraded_mode="simulated")

    def _set_permission_warning(self, port: str) -> None:
        self.available = False
        self.simulated = True
        self.backend_mode = "simulated"
        self.status = "warning"
        self.last_error = f"Permission denied khi mở {port}"
        self.message = f"Không có quyền mở cổng GPS {port}. Chạy `sudo usermod -aG dialout $USER` rồi đăng nhập lại."
        self.events.set_warning("hw.gps", "GPS", "GPS_PERMISSION_DENIED", self.message, degraded_mode="simulated")

    def _set_open_error_warning(self, port: str, err: str) -> None:
        self.available = False
        self.simulated = True
        self.backend_mode = "simulated"
        self.status = "warning"
        self.last_error = err
        self.message = f"Không thể mở cổng GPS {port} ({err}). Vẫn tiếp tục chạy ở chế độ mô phỏng."
        self.events.set_warning("hw.gps", "GPS", "GPS_PORT_ERROR", self.message, degraded_mode="simulated")

    def _apply_fix(
        self,
        lat: float,
        lng: float,
        *,
        speed_mps: Optional[float] = None,
        heading_deg: Optional[float] = None,
        satellites: Optional[int] = None,
        hdop: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._lat = float(lat)
            self._lng = float(lng)
            if speed_mps is not None:
                self._speed_mps = float(speed_mps)
            if heading_deg is not None:
                self._heading_deg = float(heading_deg)
            if satellites is not None:
                self._satellites = int(satellites)
            if hdop is not None:
                self._hdop = float(hdop)
            self._last_fix_ts = time.time()
            self.has_fix = True
            self.status = "ok"
            self.message = f"GPS {self.active_port} đã khóa tọa độ ({self._satellites} vệ tinh)."
            if not self._trail or haversine_m(self._trail[-1][0], self._trail[-1][1], self._lat, self._lng) > 1.5:
                self._trail.append([round(self._lat, 6), round(self._lng, 6)])
        self.events.clear_warning("hw.gps", resolved_msg=self.message)

    def _loop(self) -> None:
        while self._running:
            if self._gpsd_file is not None:
                self._read_gpsd_step()
                continue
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
                        self.events.set_warning("hw.gps", "GPS", "GPS_NO_FIX", self.message, degraded_mode="last_known")
                    continue

                line = raw.decode("ascii", errors="ignore").strip()
                if not line.startswith("$"):
                    continue
                self.nmea_sentences += 1
                self.last_nmea = line[:96]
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
                    self._apply_fix(parsed["lat"], parsed["lng"])
            except Exception as exc:
                self.last_error = str(exc)
                self.available = False
                self.simulated = True
                self.has_fix = False
                self.status = "warning"
                self.message = f"Lỗi đọc dữ liệu GPS ({exc}). Chuyển sang giữ tọa độ/mô phỏng."
                self.events.set_warning("hw.gps", "GPS", "GPS_READ_ERROR", self.message, degraded_mode="simulated")
                self._close_handles()
                time.sleep(0.5)

    def _read_gpsd_step(self) -> None:
        try:
            line = self._gpsd_file.readline()
            if not line:
                time.sleep(0.2)
                return
            obj = json.loads(line)
            cls = obj.get("class")
            if cls == "SKY":
                sats = [s for s in obj.get("satellites", []) if s.get("used")]
                with self._lock:
                    self._satellites = len(sats)
                    if obj.get("hdop") is not None:
                        self._hdop = float(obj["hdop"])
            elif cls == "TPV":
                self.nmea_sentences += 1
                self.last_nmea = f"gpsd mode={obj.get('mode')} lat={obj.get('lat')} lon={obj.get('lon')}"
                if int(obj.get("mode", 0)) >= 2 and obj.get("lat") is not None and obj.get("lon") is not None:
                    self._apply_fix(
                        float(obj["lat"]),
                        float(obj["lon"]),
                        speed_mps=float(obj["speed"]) if obj.get("speed") is not None else None,
                        heading_deg=float(obj["track"]) if obj.get("track") is not None else None,
                    )
        except socket.timeout:
            pass
        except Exception as exc:
            self.last_error = str(exc)
            self._close_handles()
            self.available = False
            self.simulated = True
            self.status = "warning"
            self.message = f"Mất kết nối gpsd ({exc}). Chuyển sang chế độ dự phòng."
            self.events.set_warning("hw.gps", "GPS", "GPSD_ERROR", self.message, degraded_mode="simulated")

    def set_config(self, port: Optional[str] = None, baudrate: Optional[int] = None) -> Dict[str, Any]:
        if port is not None:
            self.configured_port = str(port).strip() or "auto"
        if baudrate is not None:
            self.baudrate = int(baudrate)
        return self.reconnect()

    def reconnect(self) -> Dict[str, Any]:
        self._open_best_gps()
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
            "backend_mode": self.backend_mode,
            "has_pyserial": HAS_SERIAL,
            "port": self.active_port or self.configured_port,
            "baudrate": self.active_baudrate,
            "detected_ports": ", ".join(self.detected_ports) if self.detected_ports else "none",
            "nmea_sentences": self.nmea_sentences,
            "last_nmea": self.last_nmea,
            "lat": data["lat"],
            "lng": data["lng"],
            "satellites": data["satellites"],
            "message": self.message,
            "last_error": self.last_error,
        }
