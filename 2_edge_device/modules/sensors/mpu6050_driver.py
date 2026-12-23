"""
mpu6050_driver.py - Driver GY-521 (MPU-6050) qua I2C1 (0x68) cho Raspberry Pi 4
================================================================================
- Đọc gia tốc 3 trục (ax, ay, az) [g] và gyro 3 trục (gx, gy, gz) [deg/s] ở 50 Hz.
- Hiệu chuẩn offset khi khởi động (2 giây đứng yên).
- Bộ lọc bù Complementary Filter (alpha = 0.96) tính góc Pitch / Roll ổn định.
- Hỗ trợ chân ngắt cứng GPIO4 (INT) tùy chọn.
- Chống crash: nếu thiếu `smbus2` hoặc không tìm thấy 0x68 -> đánh dấu simulated/warning,
  cho phép chạy giả lập & inject_sample() để unit test.
"""

from __future__ import annotations

from collections import deque
import json
import logging
import math
from pathlib import Path
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("blindnav.mpu6050")

try:
    from smbus2 import SMBus
    HAS_SMBUS = True
except ImportError:
    SMBus = None
    HAS_SMBUS = False

try:
    import RPi.GPIO as GPIO
    HAS_RPI_GPIO = True
except (ImportError, RuntimeError):
    GPIO = None
    HAS_RPI_GPIO = False

# MPU-6050 Registers
_REG_PWR_MGMT_1 = 0x6B
_REG_SMPLRT_DIV = 0x19
_REG_CONFIG = 0x1A
_REG_GYRO_CONFIG = 0x1B
_REG_ACCEL_CONFIG = 0x1C
_REG_INT_ENABLE = 0x38
_REG_ACCEL_XOUT_H = 0x3B

_ACCEL_SCALE_2G = 16384.0     # LSB / g (±2g)
_ACCEL_SCALE_8G = 4096.0      # LSB / g (±8g — better headroom for impact > 2.5g..3.2g!)
_GYRO_SCALE_500 = 65.5        # LSB / (deg/s) (±500 deg/s)


@dataclass
class ImuSample:
    timestamp: float
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    svm_g: float
    gyro_mag_dps: float
    pitch_deg: float
    roll_deg: float
    simulated: bool = False
    yaw_deg: float = 0.0
    q: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("ax", "ay", "az", "svm_g"):
            d[k] = round(float(d[k]), 3)
        for k in ("gx", "gy", "gz", "gyro_mag_dps", "pitch_deg", "roll_deg", "yaw_deg"):
            d[k] = round(float(d[k]), 2)
        d["q"] = [round(float(v), 5) for v in d["q"]]
        return d


def _to_int16(msb: int, lsb: int) -> int:
    val = (msb << 8) | lsb
    return val - 65536 if val >= 0x8000 else val


# ------------------------------------------------------------------
# Pure-Python 3D math helpers (quaternion & Rodrigues / orthonormal basis)
# ------------------------------------------------------------------
_AXIS_NAMES = ("X", "Y", "Z")


def _wrap_deg(angle: float) -> float:
    return ((float(angle) + 180.0) % 360.0) - 180.0


def _vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vec_scale(v: Sequence[float], s: float) -> List[float]:
    return [v[0] * s, v[1] * s, v[2] * s]


def _mat3_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def matrix_det_3x3(m: Sequence[Sequence[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def is_orthonormal_3x3(m: Sequence[Sequence[float]], tol: float = 1e-3) -> bool:
    for i in range(3):
        for j in range(3):
            dot_ij = m[0][i] * m[0][j] + m[1][i] * m[1][j] + m[2][i] * m[2][j]
            target = 1.0 if i == j else 0.0
            if abs(dot_ij - target) > tol:
                return False
    return abs(matrix_det_3x3(m) - 1.0) <= tol


def dominant_axis_info(vec: Sequence[float]) -> Tuple[str, int, float]:
    idx = max(range(3), key=lambda i: abs(vec[i]))
    sgn = "+" if vec[idx] >= 0.0 else "-"
    nm = _vec_norm(vec)
    pct = (abs(float(vec[idx])) / nm * 100.0) if nm > 1e-6 else 0.0
    return f"{sgn}{_AXIS_NAMES[idx]}", idx, pct


def ortho_map_from_vec(vec: Sequence[float]) -> Tuple[List[List[float]], str]:
    idx = max(range(3), key=lambda i: abs(vec[i]))
    sg = 1 if vec[idx] >= 0.0 else -1
    if idx == 0 and sg == 1:
        return [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], "(-y,+x,+z)"
    if idx == 0 and sg == -1:
        return [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], "(+y,-x,+z)"
    if idx == 1 and sg == 1:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "(+x,+y,+z)"
    if idx == 1 and sg == -1:
        return [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], "(-x,-y,+z)"
    if idx == 2 and sg == 1:
        return [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], "(+x,+z,-y)"
    return [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], "(+x,-z,+y)"


def rodrigues_rotation(src: Sequence[float], tgt: Sequence[float]) -> List[List[float]]:
    """Same logic as check_mpu_axis.get_rot(): rotate vector `src` onto `tgt`."""
    sn = _vec_norm(src)
    tn = _vec_norm(tgt)
    if sn < 1e-6 or tn < 1e-6:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    a = _vec_scale(src, 1.0 / sn)
    b = _vec_scale(tgt, 1.0 / tn)
    c = _vec_dot(a, b)
    if c > 0.9999:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if c < -0.9999:
        ref = [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]
        ax = _vec_cross(a, ref)
        ax_n = _vec_norm(ax)
        ax = _vec_scale(ax, 1.0 / ax_n)
        return [
            [2.0 * ax[i] * ax[j] - (1.0 if i == j else 0.0) for j in range(3)]
            for i in range(3)
        ]
    v = _vec_cross(a, b)
    s = _vec_norm(v)
    kmat = [
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ]
    k2 = _mat3_mul(kmat, kmat)
    factor = (1.0 - c) / (s * s)
    return [
        [(1.0 if i == j else 0.0) + kmat[i][j] + k2[i][j] * factor for j in range(3)]
        for i in range(3)
    ]


def build_orthonormal_basis(up: Sequence[float], fwd_tilt: Sequence[float]) -> Tuple[List[List[float]], bool, str]:
    """Same logic as check_mpu_axis.get_bas(): build +Y=UP, +Z=FWD, +X=LEFT basis."""
    un = _vec_norm(up)
    if un < 1e-6:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], False, ""
    uy = _vec_scale(up, 1.0 / un)
    proj = _vec_dot(fwd_tilt, uy)
    fp = [-(fwd_tilt[i] - proj * uy[i]) for i in range(3)]
    fn = _vec_norm(fp)
    if fn < 0.15:
        return rodrigues_rotation(up, [0.0, 1.0, 0.0]), False, ""
    uz = _vec_scale(fp, 1.0 / fn)
    ux = _vec_cross(uy, uz)
    ux_n = _vec_norm(ux)
    ux = _vec_scale(ux, 1.0 / ux_n)
    fwd_axis, _, _ = dominant_axis_info(fp)
    return [ux, uy, uz], True, fwd_axis


def quat_normalize(q: Sequence[float]) -> Tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_conj(q: Sequence[float]) -> Tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def quat_mul(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_from_euler_yxz(pitch_deg: float, yaw_deg: float, roll_deg: float) -> Tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) matching Three.js Euler order 'YXZ' (Y=yaw, X=pitch, Z=roll)."""
    hx = math.radians(pitch_deg) * 0.5
    hy = math.radians(yaw_deg) * 0.5
    hz = math.radians(roll_deg) * 0.5
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    # q = qY * qX * qZ
    w = cy * cx * cz + sy * sx * sz
    x = cy * sx * cz + sy * cx * sz
    y = sy * cx * cz - cy * sx * sz
    z = cy * cx * sz - sy * sx * cz
    return quat_normalize((w, x, y, z))


def euler_yxz_from_quat(q: Sequence[float]) -> Tuple[float, float, float]:
    """Return (pitch_deg, yaw_deg, roll_deg) matching Three.js Euler order 'YXZ'."""
    w, x, y, z = quat_normalize(q)
    # Rotation matrix entries for YXZ: R[1][2] = -sin(pitch)
    sinp = max(-1.0, min(1.0, -(2.0 * (y * z - w * x))))
    pitch = math.asin(sinp)
    if abs(sinp) < 0.99999:
        yaw = math.atan2(2.0 * (x * z + w * y), 1.0 - 2.0 * (x * x + y * y))
        roll = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z))
    else:
        yaw = math.atan2(-(2.0 * (x * z - w * y)), 1.0 - 2.0 * (y * y + z * z))
        roll = 0.0
    return (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))


def save_mpu_axis_json(
    path: Path | str,
    *,
    up_vec: Sequence[float],
    gyro_bias_dps: Sequence[float],
    rot_matrix: Sequence[Sequence[float]],
    full_3d_yaw: bool,
    fwd_axis: str = "",
    samples: int = 0,
    bus: int = 1,
    addr: int = 0x68,
    int_pin: int = 4,
    rate_hz: int = 50,
    box_height_m: Optional[float] = None,
    vert_sign: Optional[int] = None,
    make_backup: bool = True,
) -> Dict[str, Any]:
    """Backup existing mpu_axis.json and write updated calibration matching check_mpu_axis.py."""
    g_ms = 9.80665
    d_rad = math.pi / 180.0
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if make_backup and target.exists():
        ts_bak = time.strftime("%Y%m%d_%H%M%S")
        backup_path = target.with_name(f"{target.stem}.{ts_bak}.bak{target.suffix}")
        shutil.copy2(str(target), str(backup_path))

    existing: Dict[str, Any] = {}
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    up_a, _idx, pct = dominant_axis_info(up_vec)
    map_r, m_str = ortho_map_from_vec(up_vec)
    pt = math.degrees(math.atan2(float(up_vec[0]), max(1e-6, math.hypot(float(up_vec[1]), float(up_vec[2])))))
    rl = math.degrees(math.atan2(float(up_vec[1]), max(1e-6, math.hypot(float(up_vec[0]), float(up_vec[2])))))

    data: Dict[str, Any] = {
        **existing,
        "bus": int(bus),
        "addr": f"0x{int(addr):02x}",
        "who_am_i": existing.get("who_am_i", f"0x{int(addr):02x}"),
        "who_known": bool(existing.get("who_known", True)),
        "int_pin": int(int_pin),
        "int_high_cnt": int(existing.get("int_high_cnt", 0)),
        "rate_hz": int(rate_hz),
        "samples": int(samples),
        "avg_acc_g": [round(float(x), 5) for x in up_vec],
        "avg_acc_ms2": [round(float(x) * g_ms, 4) for x in up_vec],
        "avg_gyro_dps": [round(float(x), 4) for x in gyro_bias_dps],
        "avg_gyro_rad": [round(float(x) * d_rad, 5) for x in gyro_bias_dps],
        "dominant_up_axis": up_a,
        "alignment_pct": round(pct, 2),
        "pitch_deg": round(pt, 2),
        "roll_deg": round(rl, 2),
        "full_3d_yaw": bool(full_3d_yaw),
        "fwd_axis": str(fwd_axis),
        "ortho_map_to_pbl5_y": m_str,
        "rot_to_pbl5_y": [[round(float(v), 6) for v in row] for row in rot_matrix],
        "ortho_rot": [[round(float(v), 1) for v in row] for row in map_r],
    }
    if box_height_m is not None:
        data["box_height_m"] = round(max(0.0, min(3.0, float(box_height_m))), 3)
    if vert_sign is not None:
        data["vert_sign"] = -1 if int(vert_sign) < 0 else 1
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(target)
    return data


class MPU6050Driver:
    """Thread-safe 50 Hz MPU-6050 reader with complementary filter & graceful fallback."""

    def __init__(
        self,
        i2c_bus: int = 1,
        address: int = 0x68,
        int_pin: int = 4,
        sample_rate_hz: int = 50,
        alpha: float = 0.96,
        calibrate_seconds: float = 2.0,
        allow_simulation: bool = True,
        rot_matrix: Optional[Any] = None,
    ) -> None:
        self.i2c_bus = int(i2c_bus)
        self.address = int(address)
        self.int_pin = int(int_pin)
        self.sample_rate_hz = max(10, min(200, int(sample_rate_hz)))
        self.sample_interval = 1.0 / float(self.sample_rate_hz)
        self.alpha = float(alpha)
        self.calibrate_seconds = float(calibrate_seconds)
        self.allow_simulation = bool(allow_simulation)

        self._bus = None
        self._bus_lock = threading.RLock()
        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._callback: Optional[Callable[[ImuSample], None]] = None

        self._accel_scale = _ACCEL_SCALE_8G
        self._gyro_scale = _GYRO_SCALE_500
        self._gyro_bias = [0.0, 0.0, 0.0]
        self._accel_bias = [0.0, 0.0, 0.0]
        self._rot_matrix = rot_matrix
        self._pitch = 0.0
        self._roll = 0.0
        self._yaw = 0.0
        self._q_raw: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        self._q_ref: Optional[Tuple[float, float, float, float]] = None
        self._q_disp: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        self._disp_pitch = 0.0
        self._disp_roll = 0.0
        self._disp_yaw = 0.0
        self._last_ts = time.monotonic()
        self._raw_buf: deque = deque(maxlen=250)
        self._cal_step1_up: Optional[List[float]] = None
        self._cal_step1_gyro: Optional[List[float]] = None
        self._cal_step1_samples: int = 0
        # Multi-direction calibration wizard state
        self._cal_refs: Dict[str, List[float]] = {}
        self._cal_gyro_ref: Optional[List[float]] = None
        self._cal_zero_samples: int = 0
        self._cal_signs: Dict[str, int] = {"pitch": 1, "roll": 1}
        # Noise filtering, ZUPT & vertical height tracking
        self._a_lpf: Optional[List[float]] = None
        self._g_lpf: Optional[List[float]] = None
        self._stationary_since: Optional[float] = None
        self._is_stationary: bool = False
        self._box_height_m: float = 1.0
        self._vert_sign: int = 1
        self._vz_mps: float = 0.0
        self._dz_m: float = 0.0
        self._drop_start_ts: Optional[float] = None
        self._drop_hold_until: float = 0.0
        self._last_free_fall_ts: float = 0.0
        self._recent_peak_g: float = 1.0
        self._recent_peak_ts: float = 0.0
        self._last_sample_mono: float = 0.0
        self._lift_hold_until: float = 0.0
        self._stroke_dir: int = 0
        self._brake_lock_until: float = 0.0
        self._min_height_m: float = 1.0
        self._last_drop_m: float = 0.0
        self._height_source: str = "imu_rel"
        self._last_disp_pitch = 0.0
        self._last_disp_roll = 0.0
        self._last_disp_yaw = 0.0

        self.available = False
        self.simulated = True
        self.calibrated = False
        self.status = "warning"
        self.message = "Đang khởi tạo MPU-6050..."
        self.last_error = ""
        self._latest = ImuSample(
            timestamp=time.time(),
            ax=0.0, ay=0.0, az=1.0,
            gx=0.0, gy=0.0, gz=0.0,
            svm_g=1.0, gyro_mag_dps=0.0,
            pitch_deg=0.0, roll_deg=0.0,
            simulated=True,
            yaw_deg=0.0,
            q=(1.0, 0.0, 0.0, 0.0),
        )

    def set_callback(self, cb: Callable[[ImuSample], None]) -> None:
        self._callback = cb

    def _init_hardware(self) -> bool:
        if not HAS_SMBUS:
            self.last_error = "Chưa cài thư viện smbus2"
            self.message = "Thiếu smbus2 cho GY-521 MPU-6050. Hệ thống vẫn chạy ở chế độ mô phỏng."
            return False
        try:
            bus = SMBus(self.i2c_bus)
            # Wake up MPU-6050 (clear sleep bit)
            bus.write_byte_data(self.address, _REG_PWR_MGMT_1, 0x00)
            time.sleep(0.05)
            # Set DLPF ~42Hz bandwidth to filter motor/walking vibration
            bus.write_byte_data(self.address, _REG_CONFIG, 0x03)
            # Sample rate = 1kHz / (1 + 19) = 50 Hz
            div = max(0, min(255, int(1000 / self.sample_rate_hz) - 1))
            bus.write_byte_data(self.address, _REG_SMPLRT_DIV, div)
            # Set Accel ±8g (required for fall impact peaks > 2.5g / 3.2g!)
            bus.write_byte_data(self.address, _REG_ACCEL_CONFIG, 0x10)
            self._accel_scale = _ACCEL_SCALE_8G
            # Set Gyro ±500 deg/s
            bus.write_byte_data(self.address, _REG_GYRO_CONFIG, 0x08)
            self._gyro_scale = _GYRO_SCALE_500
            # Enable Data Ready interrupt on INT pin (optional)
            try:
                bus.write_byte_data(self.address, _REG_INT_ENABLE, 0x01)
                if HAS_RPI_GPIO and self.int_pin >= 0:
                    GPIO.setwarnings(False)
                    GPIO.setmode(GPIO.BCM)
                    GPIO.setup(self.int_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
            except Exception:
                pass
            # Verify 14-byte burst read
            _ = bus.read_i2c_block_data(self.address, _REG_ACCEL_XOUT_H, 14)
            self._bus = bus
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.message = (
                f"Không phát hiện GY-521 MPU-6050 tại I2C-{self.i2c_bus} 0x{self.address:02x} ({exc}). "
                "Kiểm tra bật I2C (raspi-config) và dây SDA/SCL (GPIO2/GPIO3). Vẫn chạy chế độ mô phỏng."
            )
            return False

    def _read_raw_imu(self) -> tuple[float, float, float, float, float, float]:
        with self._bus_lock:
            buf = self._bus.read_i2c_block_data(self.address, _REG_ACCEL_XOUT_H, 14)
        ax = _to_int16(buf[0], buf[1]) / self._accel_scale
        ay = _to_int16(buf[2], buf[3]) / self._accel_scale
        az = _to_int16(buf[4], buf[5]) / self._accel_scale
        gx = _to_int16(buf[8], buf[9]) / self._gyro_scale
        gy = _to_int16(buf[10], buf[11]) / self._gyro_scale
        gz = _to_int16(buf[12], buf[13]) / self._gyro_scale
        return ax, ay, az, gx, gy, gz

    def set_rot_matrix(self, rot_matrix: Optional[Any], reset_filter: bool = True) -> None:
        """Hot-update rotation matrix thread-safely without restarting driver."""
        with self._lock:
            self._rot_matrix = rot_matrix
            if reset_filter:
                self._yaw = 0.0
                self._q_ref = None
                self._disp_yaw = 0.0
                self._vz_mps = 0.0
                self._dz_m = 0.0
                self._a_lpf = None
                self._g_lpf = None

    def set_box_height(self, height_m: float) -> float:
        h = max(0.0, min(3.0, float(height_m)))
        with self._lock:
            self._box_height_m = h
            self._vz_mps = 0.0
            self._dz_m = 0.0
            self._min_height_m = h
            self._last_drop_m = 0.0
            self._drop_start_ts = None
            self._drop_hold_until = 0.0
            self._last_free_fall_ts = 0.0
            self._recent_peak_g = 1.0
            self._recent_peak_ts = 0.0
            self._lift_hold_until = 0.0
            self._stroke_dir = 0
            self._brake_lock_until = 0.0
            self._height_source = "imu_rel"
        return h

    def set_vert_sign(self, sign: int) -> int:
        s = -1 if int(sign) < 0 else 1
        with self._lock:
            self._vert_sign = s
            self._vz_mps = 0.0
            self._dz_m = 0.0
        return s

    def flip_vertical(
        self,
        flip_ai_axis: bool = False,
        *,
        axis_json_path: Optional[Path | str] = None,
        make_backup: bool = True,
    ) -> Dict[str, Any]:
        """Toggle vertical up/down polarity (+1 <-> -1) for 3D height motion.
        When flip_ai_axis=True, also rotates rot_matrix 180 deg around +Z (diag(-1,-1,1) @ R),
        preserving det=+1 and orthonormality while flipping +Y (UP) <-> -Y for Fall AI.
        """
        new_rot: Optional[List[List[float]]] = None
        with self._lock:
            self._vert_sign = -self._vert_sign
            self._vz_mps = 0.0
            self._dz_m = 0.0
            self._a_lpf = None
            self._g_lpf = None
            if flip_ai_axis:
                base_r = (
                    [[float(v) for v in row] for row in self._rot_matrix]
                    if self._rot_matrix is not None
                    else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                )
                # 180° rotation about +Z: flips X and Y, preserves Z and det = +1
                new_rot = [
                    [-base_r[0][0], -base_r[0][1], -base_r[0][2]],
                    [-base_r[1][0], -base_r[1][1], -base_r[1][2]],
                    [base_r[2][0], base_r[2][1], base_r[2][2]],
                ]
                self._rot_matrix = new_rot
                self._pitch = 0.0
                self._roll = 0.0
                self._yaw = 0.0
                self._q_ref = None
                self._q_raw = (1.0, 0.0, 0.0, 0.0)
                self._q_disp = (1.0, 0.0, 0.0, 0.0)
                self._disp_pitch = 0.0
                self._disp_roll = 0.0
                self._disp_yaw = 0.0
                self._last_disp_pitch = 0.0
                self._last_disp_roll = 0.0
                self._last_disp_yaw = 0.0
            v_sign = self._vert_sign
            h_val = self._box_height_m
            gyro_bias = list(self._gyro_bias)
            up_ref = list(self._cal_refs.get("zero", [0.0, 1.0 if v_sign > 0 else -1.0, 0.0]))
            if flip_ai_axis:
                up_ref = [-up_ref[0], -up_ref[1], -up_ref[2]]
                if "zero" in self._cal_refs:
                    self._cal_refs["zero"] = list(up_ref)

        saved = False
        if flip_ai_axis and axis_json_path and new_rot is not None:
            # Update existing mpu_axis.json cleanly with backup
            target = Path(axis_json_path)
            existing: Dict[str, Any] = {}
            if target.exists():
                try:
                    existing = json.loads(target.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}
            up_vec = existing.get("avg_acc_g", up_ref)
            save_mpu_axis_json(
                target,
                up_vec=up_vec,
                gyro_bias_dps=existing.get("avg_gyro_dps", gyro_bias),
                rot_matrix=new_rot,
                full_3d_yaw=bool(existing.get("full_3d_yaw", False)),
                fwd_axis=str(existing.get("fwd_axis", "")),
                samples=int(existing.get("samples", 0)),
                bus=self.i2c_bus,
                addr=self.address,
                int_pin=self.int_pin,
                rate_hz=self.sample_rate_hz,
                box_height_m=h_val,
                vert_sign=v_sign,
                make_backup=make_backup,
            )
            saved = True

        return {
            "vert_sign": v_sign,
            "flip_ai_axis": bool(flip_ai_axis and new_rot is not None),
            "rot_det": round(matrix_det_3x3(new_rot), 5) if new_rot is not None else round(matrix_det_3x3(self._rot_matrix), 5) if self._rot_matrix is not None else 1.0,
            "rot_matrix": [[round(float(v), 6) for v in row] for row in new_rot] if new_rot is not None else None,
            "saved": saved,
        }

    def _build_basis_from_refs(self) -> Tuple[Optional[List[List[float]]], bool, str, Dict[str, int]]:
        """Build orthonormal +Y=UP,+Z=FWD,+X=LEFT basis from multi-direction wizard refs."""
        up_vec = self._cal_refs.get("zero")
        if up_vec is None or _vec_norm(up_vec) < 0.2:
            return None, False, "", {"pitch": 1, "roll": 1}
        uy = _vec_scale(up_vec, 1.0 / _vec_norm(up_vec))

        def _horiz(v: Sequence[float]) -> List[float]:
            p = _vec_dot(v, uy)
            return [v[i] - p * uy[i] for i in range(3)]

        z_parts: List[List[float]] = []
        if "front" in self._cal_refs:
            # Tilting front face down -> reaction vector points toward -Z -> negate for +Z
            hf = _horiz(self._cal_refs["front"])
            nf = _vec_norm(hf)
            if nf >= 0.15:
                z_parts.append(_vec_scale(hf, -1.0 / nf))
        if "back" in self._cal_refs:
            # Tilting back face down -> reaction vector points toward +Z
            hb = _horiz(self._cal_refs["back"])
            nb = _vec_norm(hb)
            if nb >= 0.15:
                z_parts.append(_vec_scale(hb, 1.0 / nb))

        x_parts: List[List[float]] = []
        if "right" in self._cal_refs:
            # Tilting right (+X) face down -> reaction vector points toward -X -> negate for +X
            hr = _horiz(self._cal_refs["right"])
            nr = _vec_norm(hr)
            if nr >= 0.15:
                x_parts.append(_vec_scale(hr, -1.0 / nr))
        if "left" in self._cal_refs:
            # Tilting left (-X) face down -> reaction vector points toward +X
            hl = _horiz(self._cal_refs["left"])
            nl = _vec_norm(hl)
            if nl >= 0.15:
                x_parts.append(_vec_scale(hl, 1.0 / nl))

        z_vec: Optional[List[float]] = None
        if z_parts:
            zs = [sum(v[i] for v in z_parts) for i in range(3)]
            zn = _vec_norm(zs)
            if zn >= 0.15:
                z_vec = _vec_scale(zs, 1.0 / zn)

        x_vec: Optional[List[float]] = None
        if x_parts:
            xs = [sum(v[i] for v in x_parts) for i in range(3)]
            xn = _vec_norm(xs)
            if xn >= 0.15:
                x_vec = _vec_scale(xs, 1.0 / xn)

        if z_vec is None and x_vec is None:
            return rodrigues_rotation(up_vec, [0.0, 1.0, 0.0]), False, "", {"pitch": 1, "roll": 1}

        if z_vec is None and x_vec is not None:
            # Right-handed: X × Y = Z
            z_cand = _vec_cross(x_vec, uy)
            zn = _vec_norm(z_cand)
            if zn < 0.15:
                return rodrigues_rotation(up_vec, [0.0, 1.0, 0.0]), False, "", {"pitch": 1, "roll": 1}
            z_vec = _vec_scale(z_cand, 1.0 / zn)

        # Orthogonalize ux = uy × uz (right-handed, det = +1 guaranteed)
        ux = _vec_cross(uy, z_vec)
        ux_n = _vec_norm(ux)
        if ux_n < 0.15:
            return rodrigues_rotation(up_vec, [0.0, 1.0, 0.0]), False, "", {"pitch": 1, "roll": 1}
        ux = _vec_scale(ux, 1.0 / ux_n)

        # Check right/left sign consistency (display-only sign never breaks det=+1)
        signs = {"pitch": 1, "roll": 1}
        if x_vec is not None and _vec_dot(ux, x_vec) < 0.0:
            signs["roll"] = -1

        fwd_axis, _, _ = dominant_axis_info(z_vec)
        return [ux, uy, z_vec], True, fwd_axis, signs

    def calibrate_direction(
        self,
        direction: str,
        *,
        height_m: Optional[float] = None,
        duration_s: float = 1.2,
        axis_json_path: Optional[Path | str] = None,
        make_backup: bool = True,
    ) -> Dict[str, Any]:
        """Guided multi-direction axis calibration wizard:
        zero (upright + height + gyro bias) -> front / back / right / left -> apply / reset.
        """
        d = (direction or "").strip().lower()
        if d not in ("zero", "front", "back", "right", "left", "apply", "reset"):
            raise ValueError(f"Hướng hiệu chuẩn không hợp lệ: {direction}")

        if d == "reset":
            with self._lock:
                self._cal_refs.clear()
                self._cal_gyro_ref = None
                self._cal_zero_samples = 0
                self._cal_step1_up = None
                self._cal_step1_gyro = None
                self._cal_signs = {"pitch": 1, "roll": 1}
                self._q_ref = None
                self._yaw = 0.0
                self._vz_mps = 0.0
                self._dz_m = 0.0
                self._a_lpf = None
                self._g_lpf = None
                if height_m is not None:
                    self._box_height_m = max(0.0, min(3.0, float(height_m)))
                self._q_disp = quat_from_euler_yxz(-self._pitch, 0.0, self._roll)
                self._disp_pitch = self._pitch
                self._disp_roll = self._roll
                self._disp_yaw = 0.0
                self._last_disp_pitch = self._pitch
                self._last_disp_roll = self._roll
                self._last_disp_yaw = 0.0
            return {
                "direction": "reset",
                "recorded_directions": [],
                "box_height_m": round(self._box_height_m, 2),
                "zero_active": False,
                "saved": False,
            }

        if d == "apply":
            with self._lock:
                if "zero" not in self._cal_refs:
                    raise ValueError("Chưa ghi tư thế đứng yên (Bước 0: Về 0 + Độ cao).")
                rot, full_ok, fwd_axis, signs = self._build_basis_from_refs()
                if rot is None:
                    raise ValueError("Không đủ dữ liệu trục để dựng ma trận xoay.")
                det = matrix_det_3x3(rot)
                if not is_orthonormal_3x3(rot, tol=1e-2):
                    raise ValueError(f"Ma trận xoay không trực chuẩn (det={det:.4f}).")
                up_vec = list(self._cal_refs["zero"])
                gyro_bias = list(self._cal_gyro_ref) if self._cal_gyro_ref is not None else list(self._gyro_bias)
                z_cnt = self._cal_zero_samples
                if height_m is not None:
                    self._box_height_m = max(0.0, min(3.0, float(height_m)))
                self._rot_matrix = rot
                self._cal_signs = signs
                self._gyro_bias = gyro_bias
                un = _vec_norm(up_vec)
                scale_err = (un - 1.0) / un if un > 1e-6 else 0.0
                self._accel_bias = [up_vec[i] * scale_err for i in range(3)]
                self._pitch = 0.0
                self._roll = 0.0
                self._yaw = 0.0
                self._q_ref = None
                self._q_raw = (1.0, 0.0, 0.0, 0.0)
                self._q_disp = (1.0, 0.0, 0.0, 0.0)
                self._disp_pitch = 0.0
                self._disp_roll = 0.0
                self._disp_yaw = 0.0
                self._last_disp_pitch = 0.0
                self._last_disp_roll = 0.0
                self._last_disp_yaw = 0.0
                self._vz_mps = 0.0
                self._dz_m = 0.0
                self._a_lpf = None
                self._g_lpf = None
                self.calibrated = True
                recorded = sorted(self._cal_refs.keys())
                h_val = self._box_height_m
            saved_data = None
            if axis_json_path:
                saved_data = save_mpu_axis_json(
                    axis_json_path,
                    up_vec=up_vec,
                    gyro_bias_dps=gyro_bias,
                    rot_matrix=rot,
                    full_3d_yaw=full_ok,
                    fwd_axis=fwd_axis,
                    samples=z_cnt,
                    bus=self.i2c_bus,
                    addr=self.address,
                    int_pin=self.int_pin,
                    rate_hz=self.sample_rate_hz,
                    box_height_m=h_val,
                    make_backup=make_backup,
                )
            up_axis, _, pct = dominant_axis_info(up_vec)
            return {
                "direction": "apply",
                "recorded_directions": recorded,
                "dominant_up_axis": up_axis,
                "alignment_pct": round(pct, 1),
                "fwd_axis": fwd_axis,
                "full_3d_yaw": full_ok,
                "det": round(det, 5),
                "axis_signs": dict(signs),
                "rot_to_pbl5_y": [[round(float(v), 6) for v in row] for row in rot],
                "avg_gyro_dps": [round(float(v), 3) for v in gyro_bias],
                "box_height_m": round(h_val, 2),
                "saved": saved_data is not None,
                "saved_path": str(axis_json_path) if axis_json_path else "",
                "simulated": self.simulated,
            }

        # Sampling step: zero / front / back / right / left
        avg_a, avg_g, count = self.sample_window(duration_s)
        acc_mag = _vec_norm(avg_a)
        if acc_mag < 0.3 or acc_mag > 2.2:
            raise ValueError(f"Gia tốc đo bất thường (|a|={acc_mag:.2f}g). Hãy giữ hộp đứng yên khi bấm Set.")

        tilt_deg = 0.0
        with self._lock:
            if d == "zero":
                self._cal_refs["zero"] = list(avg_a)
                self._cal_gyro_ref = list(avg_g)
                self._cal_zero_samples = count
                self._gyro_bias = list(avg_g)
                un = _vec_norm(avg_a)
                scale_err = (un - 1.0) / un if un > 1e-6 else 0.0
                self._accel_bias = [avg_a[i] * scale_err for i in range(3)]
                if height_m is not None:
                    self._box_height_m = max(0.0, min(3.0, float(height_m)))
                # Immediately zero drift & orientation using Rodrigues if no full basis yet
                if self._rot_matrix is None or len(self._cal_refs) == 1:
                    self._rot_matrix = rodrigues_rotation(avg_a, [0.0, 1.0, 0.0])
                self._pitch = 0.0
                self._roll = 0.0
                self._yaw = 0.0
                self._q_ref = None
                self._q_raw = (1.0, 0.0, 0.0, 0.0)
                self._q_disp = (1.0, 0.0, 0.0, 0.0)
                self._disp_pitch = 0.0
                self._disp_roll = 0.0
                self._disp_yaw = 0.0
                self._last_disp_pitch = 0.0
                self._last_disp_roll = 0.0
                self._last_disp_yaw = 0.0
                self._vz_mps = 0.0
                self._dz_m = 0.0
                self._a_lpf = list(avg_a)
                self._g_lpf = [0.0, 0.0, 0.0]
                self.calibrated = True
                # Also sync step1 reference for compatibility
                self._cal_step1_up = list(avg_a)
                self._cal_step1_gyro = list(avg_g)
                self._cal_step1_samples = count
            else:
                if "zero" not in self._cal_refs:
                    raise ValueError("Hãy thực hiện Bước 0 (Đứng yên về 0 & Set độ cao) trước khi set hướng.")
                up_vec = self._cal_refs["zero"]
                cos_t = max(-1.0, min(1.0, _vec_dot(up_vec, avg_a) / max(1e-6, _vec_norm(up_vec) * acc_mag)))
                tilt_deg = math.degrees(math.acos(cos_t))
                if tilt_deg < 20.0:
                    raise ValueError(
                        f"Góc nghiêng mới được {tilt_deg:.1f}° — hãy nghiêng hộp 45°–90° so với tư thế đứng yên rồi bấm Set OK."
                    )
                self._cal_refs[d] = list(avg_a)
                # Rebuild rotation matrix live so the 3D box immediately reflects the new direction!
                rot, full_ok, fwd_axis, signs = self._build_basis_from_refs()
                if rot is not None and is_orthonormal_3x3(rot, tol=1e-2):
                    self._rot_matrix = rot
                    self._cal_signs = signs
                    self._yaw = 0.0
                    self._q_ref = None
                    self._vz_mps = 0.0
                    self._dz_m = 0.0
                    self._a_lpf = None
            recorded = sorted(self._cal_refs.keys())
            rot_cur = self._rot_matrix
            h_val = self._box_height_m
            signs_cur = dict(self._cal_signs)

        up_axis, _, pct = dominant_axis_info(avg_a)
        return {
            "direction": d,
            "samples": count,
            "acc_mag_g": round(acc_mag, 3),
            "tilt_deg": round(tilt_deg, 1),
            "dominant_axis": up_axis,
            "alignment_pct": round(pct, 1),
            "recorded_directions": recorded,
            "box_height_m": round(h_val, 2),
            "axis_signs": signs_cur,
            "rot_det": round(matrix_det_3x3(rot_cur), 4) if rot_cur is not None else 1.0,
            "rot_matrix": [[round(float(v), 6) for v in row] for row in rot_cur] if rot_cur is not None else None,
            "avg_gyro_dps": [round(float(v), 3) for v in avg_g],
            "simulated": self.simulated,
        }

    def sample_window(self, duration_s: float = 1.5) -> Tuple[List[float], List[float], int]:
        """Collect averaged raw (ax, ay, az) [g] and (gx, gy, gz) [deg/s] over duration_s.
        On real hardware, reads safely under _bus_lock. In simulation, uses recent injected samples.
        """
        dur = max(0.05, float(duration_s))
        if self._bus is not None:
            deadline = time.monotonic() + dur
            sum_a = [0.0, 0.0, 0.0]
            sum_g = [0.0, 0.0, 0.0]
            count = 0
            while time.monotonic() < deadline:
                try:
                    ax, ay, az, gx, gy, gz = self._read_raw_imu()
                    sum_a[0] += ax; sum_a[1] += ay; sum_a[2] += az
                    sum_g[0] += gx; sum_g[1] += gy; sum_g[2] += gz
                    count += 1
                except Exception:
                    break
                time.sleep(min(0.02, self.sample_interval))
            if count > 0:
                return [s / count for s in sum_a], [s / count for s in sum_g], count
        # Simulation / fallback: use buffered samples or latest sample
        with self._lock:
            if self._raw_buf:
                recent = list(self._raw_buf)[-max(1, min(25, len(self._raw_buf))):]
                n = len(recent)
                avg_a = [sum(s[i] for s in recent) / n for i in range(3)]
                avg_g = [sum(s[i + 3] for s in recent) / n for i in range(3)]
                return avg_a, avg_g, n
            s = self._latest
            return [float(s.ax), float(s.ay), float(s.az)], [float(s.gx), float(s.gy), float(s.gz)], 1

    def set_zero(self, apply_to_ai: bool = False) -> Dict[str, Any]:
        """Set current pose as 0°/0°/0° for 3D display (via quaternion offset q_ref).
        By default, leaves AI fall-detection rotation matrix untouched unless apply_to_ai=True.
        """
        with self._lock:
            q_ref = self._q_raw
            self._q_ref = q_ref
            self._q_disp = (1.0, 0.0, 0.0, 0.0)
            self._disp_pitch = 0.0
            self._disp_roll = 0.0
            self._disp_yaw = 0.0
            cur_acc = [float(self._latest.ax), float(self._latest.ay), float(self._latest.az)]
            new_rot = None
            if apply_to_ai and _vec_norm(cur_acc) > 0.2:
                new_rot = rodrigues_rotation(cur_acc, [0.0, 1.0, 0.0])
                self._rot_matrix = new_rot
                self._pitch = 0.0
                self._roll = 0.0
                self._yaw = 0.0
                self._q_raw = (1.0, 0.0, 0.0, 0.0)
                self._q_ref = None
            return {
                "zero_active": self._q_ref is not None,
                "q_ref": [round(float(v), 5) for v in q_ref],
                "display_pitch_deg": 0.0,
                "display_roll_deg": 0.0,
                "display_yaw_deg": 0.0,
                "apply_to_ai": bool(apply_to_ai and new_rot is not None),
                "rot_matrix": new_rot,
            }

    def reset_zero(self) -> Dict[str, Any]:
        """Clear 3D display zero offset and return to mpu_axis.json reference frame."""
        with self._lock:
            self._q_ref = None
            self._yaw = 0.0
            self._q_raw = quat_from_euler_yxz(self._pitch, self._yaw, self._roll)
            self._q_disp = self._q_raw
            self._disp_pitch = self._pitch
            self._disp_roll = self._roll
            self._disp_yaw = self._yaw
            return {
                "zero_active": False,
                "display_pitch_deg": round(self._disp_pitch, 1),
                "display_roll_deg": round(self._disp_roll, 1),
                "display_yaw_deg": round(self._disp_yaw, 1),
            }

    def calibrate_axes_step1(self, duration_s: float = 1.5) -> Dict[str, Any]:
        """Step 1 of 2-step calibration: sample upright reference vector Up and gyro bias."""
        avg_a, avg_g, count = self.sample_window(duration_s)
        acc_mag = _vec_norm(avg_a)
        if acc_mag < 0.3 or acc_mag > 2.0:
            raise ValueError(f"Gia tốc đo được bất thường (|a|={acc_mag:.2f}g). Hãy giữ hộp đứng yên.")
        with self._lock:
            self._cal_step1_up = list(avg_a)
            self._cal_step1_gyro = list(avg_g)
            self._cal_step1_samples = count
        up_axis, _, pct = dominant_axis_info(avg_a)
        return {
            "step": 1,
            "samples": count,
            "avg_acc_g": [round(float(v), 4) for v in avg_a],
            "avg_gyro_dps": [round(float(v), 3) for v in avg_g],
            "acc_mag_g": round(acc_mag, 3),
            "dominant_up_axis": up_axis,
            "alignment_pct": round(pct, 1),
            "simulated": self.simulated,
        }

    def calibrate_axes_step2(
        self,
        duration_s: float = 1.5,
        *,
        axis_json_path: Optional[Path | str] = None,
        make_backup: bool = True,
    ) -> Dict[str, Any]:
        """Step 2 of 2-step calibration: tilt forward 30-45°, build orthonormal +Y=UP,+Z=FWD,+X=LEFT."""
        with self._lock:
            if self._cal_step1_up is None or self._cal_step1_gyro is None:
                raise ValueError("Chưa hoàn tất Bước 1 (giữ hộp đứng yên). Hãy thực hiện step=1 trước.")
            up_vec = list(self._cal_step1_up)
            gyro_bias = list(self._cal_step1_gyro)
            s1_count = self._cal_step1_samples

        fwd_a, _fwd_g, s2_count = self.sample_window(duration_s)
        rot, full_3d_ok, fwd_axis = build_orthonormal_basis(up_vec, fwd_a)
        if not full_3d_ok:
            raise ValueError(
                "Góc nghiêng về trước chưa đủ rõ (cần nghiêng trước 30–45° so với Bước 1). Vui lòng thử lại Bước 2."
            )
        det = matrix_det_3x3(rot)
        if not is_orthonormal_3x3(rot, tol=1e-2):
            raise ValueError(f"Ma trận xoay không trực chuẩn (det={det:.4f}).")

        with self._lock:
            self._rot_matrix = rot
            self._gyro_bias = gyro_bias
            # Align accel bias relative to Up axis magnitude (keep 1g gravity)
            un = _vec_norm(up_vec)
            scale_err = (un - 1.0) / un if un > 1e-6 else 0.0
            self._accel_bias = [up_vec[i] * scale_err for i in range(3)]
            self._pitch = 0.0
            self._roll = 0.0
            self._yaw = 0.0
            self._q_ref = None
            self._q_raw = (1.0, 0.0, 0.0, 0.0)
            self._q_disp = (1.0, 0.0, 0.0, 0.0)
            self._disp_pitch = 0.0
            self._disp_roll = 0.0
            self._disp_yaw = 0.0
            self.calibrated = True
            self._cal_step1_up = None
            self._cal_step1_gyro = None

        saved_data: Optional[Dict[str, Any]] = None
        if axis_json_path:
            saved_data = save_mpu_axis_json(
                axis_json_path,
                up_vec=up_vec,
                gyro_bias_dps=gyro_bias,
                rot_matrix=rot,
                full_3d_yaw=True,
                fwd_axis=fwd_axis,
                samples=s1_count,
                bus=self.i2c_bus,
                addr=self.address,
                int_pin=self.int_pin,
                rate_hz=self.sample_rate_hz,
                make_backup=make_backup,
            )

        up_axis, _, pct = dominant_axis_info(up_vec)
        return {
            "step": 2,
            "samples": s2_count,
            "dominant_up_axis": up_axis,
            "alignment_pct": round(pct, 1),
            "fwd_axis": fwd_axis,
            "full_3d_yaw": True,
            "det": round(det, 5),
            "rot_to_pbl5_y": [[round(float(v), 6) for v in row] for row in rot],
            "avg_gyro_dps": [round(float(v), 3) for v in gyro_bias],
            "saved_path": str(axis_json_path) if axis_json_path else "",
            "saved": saved_data is not None,
            "simulated": self.simulated,
        }

    def calibrate(self, duration_s: Optional[float] = None) -> bool:
        if self._bus is None:
            return False
        dur = self.calibrate_seconds if duration_s is None else float(duration_s)
        deadline = time.monotonic() + max(0.2, dur)
        sum_a = [0.0, 0.0, 0.0]
        sum_g = [0.0, 0.0, 0.0]
        count = 0
        while time.monotonic() < deadline:
            try:
                ax, ay, az, gx, gy, gz = self._read_raw_imu()
                sum_a[0] += ax; sum_a[1] += ay; sum_a[2] += az
                sum_g[0] += gx; sum_g[1] += gy; sum_g[2] += gz
                count += 1
            except Exception:
                break
            time.sleep(0.02)
        if count == 0:
            return False
        self._gyro_bias = [s / count for s in sum_g]
        mean_a = [s / count for s in sum_a]
        dom_idx = max(range(3), key=lambda i: abs(mean_a[i]))
        dom_sgn = 1.0 if mean_a[dom_idx] >= 0.0 else -1.0
        self._accel_bias = [
            mean_a[i] - (dom_sgn if i == dom_idx else 0.0)
            for i in range(3)
        ]
        self.calibrated = True
        return True

    def _update_filter(
        self,
        ax: float, ay: float, az: float,
        gx: float, gy: float, gz: float,
        *,
        simulated: bool = False,
        now_mono: Optional[float] = None,
    ) -> ImuSample:
        t_m = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            dt = max(0.001, min(0.2, t_m - self._last_ts))
            self._last_ts = t_m

            svm = math.sqrt(ax * ax + ay * ay + az * az)
            gyro_mag = math.sqrt(gx * gx + gy * gy + gz * gz)

            # Stationary detection (ZUPT): eliminates drift & micro-jitter on table
            is_still_now = abs(svm - 1.0) < 0.065 and gyro_mag < 3.2
            if is_still_now:
                if self._stationary_since is None:
                    self._stationary_since = t_m
                self._is_stationary = (t_m - self._stationary_since) >= 0.15
            else:
                self._stationary_since = None
                self._is_stationary = False

            # Low-pass filter for smooth 3D pose (raw values still returned in ImuSample for Fall AI!)
            if self._a_lpf is None:
                self._a_lpf = [ax, ay, az]
                self._g_lpf = [gx, gy, gz]
            else:
                ba = 0.22 if self._is_stationary else 0.42
                bg = 0.25 if self._is_stationary else 0.45
                self._a_lpf = [
                    self._a_lpf[0] + ba * (ax - self._a_lpf[0]),
                    self._a_lpf[1] + ba * (ay - self._a_lpf[1]),
                    self._a_lpf[2] + ba * (az - self._a_lpf[2]),
                ]
                self._g_lpf = [
                    self._g_lpf[0] + bg * (gx - self._g_lpf[0]),
                    self._g_lpf[1] + bg * (gy - self._g_lpf[1]),
                    self._g_lpf[2] + bg * (gz - self._g_lpf[2]),
                ]

            afx, afy, afz = self._a_lpf
            gfx, gfy, gfz = self._g_lpf
            if self._is_stationary:
                # Freeze gyro noise completely when stationary so yaw & angles stay rock-solid
                gfx = gfy = gfz = 0.0

            def _db(val: float, thr: float = 0.8) -> float:
                return 0.0 if abs(val) < thr else val

            r = self._rot_matrix
            if r is not None:
                rx = r[0][0] * afx + r[0][1] * afy + r[0][2] * afz
                ry = r[1][0] * afx + r[1][1] * afy + r[1][2] * afz
                rz = r[2][0] * afx + r[2][1] * afy + r[2][2] * afz
                rgx = _db(r[0][0] * gfx + r[0][1] * gfy + r[0][2] * gfz)
                rgy = _db(r[1][0] * gfx + r[1][1] * gfy + r[1][2] * gfz)
                rgz = _db(r[2][0] * gfx + r[2][1] * gfy + r[2][2] * gfz)
                acc_pitch = math.degrees(math.atan2(rz, max(1e-6, math.hypot(rx, ry))))
                acc_roll = math.degrees(math.atan2(rx, max(1e-6, math.hypot(rz, ry))))
                a = self.alpha
                if self._is_stationary:
                    # Gentle snap toward gravity when resting still (removes slow drift)
                    self._pitch = 0.88 * self._pitch + 0.12 * acc_pitch
                    self._roll = 0.88 * self._roll + 0.12 * acc_roll
                else:
                    self._pitch = a * (self._pitch - rgx * dt) + (1.0 - a) * acc_pitch
                    self._roll = a * (self._roll + rgz * dt) + (1.0 - a) * acc_roll
                    self._yaw = _wrap_deg(self._yaw + rgy * dt)
                # Raw vertical world-axis acceleration relative to gravity for up/down visual motion
                raw_rx = r[0][0] * ax + r[0][1] * ay + r[0][2] * az
                raw_ry = r[1][0] * ax + r[1][1] * ay + r[1][2] * az
                raw_rz = r[2][0] * ax + r[2][1] * ay + r[2][2] * az
                pr = math.radians(self._pitch)
                rr = math.radians(self._roll)
                up_x = math.sin(rr) * math.cos(pr)
                up_y = math.cos(rr) * math.cos(pr)
                up_z = math.sin(pr)
                a_vert_g = raw_rx * up_x + raw_ry * up_y + raw_rz * up_z
            else:
                acc_pitch = math.degrees(math.atan2(afx, max(1e-6, math.sqrt(afy * afy + afz * afz))))
                acc_roll = math.degrees(math.atan2(afy, max(1e-6, math.sqrt(afx * afx + afz * afz))))
                a = self.alpha
                if self._is_stationary:
                    self._pitch = 0.88 * self._pitch + 0.12 * acc_pitch
                    self._roll = 0.88 * self._roll + 0.12 * acc_roll
                else:
                    self._pitch = a * (self._pitch + _db(gfy) * dt) + (1.0 - a) * acc_pitch
                    self._roll = a * (self._roll + _db(gfx) * dt) + (1.0 - a) * acc_roll
                    self._yaw = _wrap_deg(self._yaw + _db(gfz) * dt)
                # Signed vertical projection against resting dominant axis instead of raw |a|
                a_vert_g = az if abs(az) >= max(abs(ax), abs(ay)) else svm

            # Relative vertical displacement + TRUE 3D free-fall (0.5*g*t^2) + anti-walking-drift leak
            self._last_sample_mono = t_m
            if svm > 1.75:
                if (t_m - self._recent_peak_ts) > 3.5 or svm > self._recent_peak_g:
                    self._recent_peak_g = svm
                self._recent_peak_ts = t_m
            elif (t_m - self._recent_peak_ts) > 3.5:
                self._recent_peak_g = 1.0

            a_vert_signed = 1.0 + self._vert_sign * (a_vert_g - 1.0)
            a_lin_ms2 = (a_vert_signed - 1.0) * 9.80665
            a_lin_ms2 = max(-12.0, min(12.0, a_lin_ms2))
            tilt_abs = math.hypot(self._pitch, self._roll)

            # Free-fall physics refinement: h = 0.5 * g * t_fall^2
            # Require TRUE 3D weightlessness (svm < 0.45g AND a_vert_signed < 0.45g) for >= 0.12s
            # so walking bounce (~0.50g) or box wobble/tilt (svm ~1.0g) NEVER falsely triggers free-fall!
            is_braking_lift = (self._stroke_dir > 0) or (self._vz_mps > 0.05) or (t_m < self._brake_lock_until)
            is_true_free_fall = (svm < 0.45) and (a_vert_signed < 0.45) and not is_braking_lift
            if is_true_free_fall:
                if self._drop_start_ts is None:
                    self._drop_start_ts = t_m
                t_drop = t_m - self._drop_start_ts
                if t_drop >= 0.12:
                    drop_ff = min(self._box_height_m, 0.5 * 9.80665 * t_drop * t_drop)
                    if -drop_ff < self._dz_m:
                        self._dz_m = -drop_ff
                    self._last_drop_m = max(self._last_drop_m, drop_ff)
                    self._last_free_fall_ts = t_m
                    self._drop_hold_until = max(self._drop_hold_until, t_m + 5.0)
                    self._height_source = "free_fall+imu"
            else:
                if self._drop_start_ts is not None:
                    if not is_braking_lift:
                        t_drop = t_m - self._drop_start_ts
                        if t_drop >= 0.12:
                            drop_ff = min(self._box_height_m, 0.5 * 9.80665 * t_drop * t_drop)
                            self._dz_m = min(self._dz_m, -drop_ff)
                            self._last_drop_m = max(self._last_drop_m, drop_ff)
                            self._last_free_fall_ts = t_m
                            self._drop_hold_until = max(self._drop_hold_until, t_m + 5.0)
                            self._height_source = "free_fall+imu"
                    self._drop_start_ts = None

            hold_low = (t_m < self._drop_hold_until) or (
                self._height_source == "free_fall+imu" and tilt_abs >= 35.0 and self._dz_m <= -0.25
            )
            hold_lift = t_m < self._lift_hold_until
            max_dz = 1.5
            min_dz = -self._box_height_m

            if self._is_stationary:
                self._vz_mps = 0.0
                self._stroke_dir = 0
                if not hold_low and not hold_lift:
                    # Only pull back to reference height once upright & after hold window expires
                    self._dz_m *= math.exp(-dt / 0.8)
                    if abs(self._dz_m) < 0.004:
                        self._dz_m = 0.0
                        self._height_source = "imu_rel"
                        self._last_drop_m = 0.0
                        self._min_height_m = self._box_height_m
            elif t_m < self._brake_lock_until and abs(a_lin_ms2) < 4.5:
                # Ignore trailing deceleration jerk right after stopping abruptly so box stays put!
                self._vz_mps = 0.0
            elif abs(a_lin_ms2) < 0.35:
                self._vz_mps *= math.exp(-dt / 0.45)
                next_dz = max(min_dz, min(max_dz, self._dz_m + self._vz_mps * dt))
                if not hold_low and not hold_lift:
                    next_dz *= math.exp(-dt / 0.8)
                self._dz_m = next_dz
                if abs(self._vz_mps) < 0.04:
                    self._vz_mps = 0.0
                    self._stroke_dir = 0
            else:
                # Track stroke direction (+1 lift, -1 drop) so braking doesn't reverse the box backwards
                if self._stroke_dir == 0 and abs(self._vz_mps) >= 0.12:
                    self._stroke_dir = 1 if self._vz_mps > 0 else -1
                if self._stroke_dir != 0 and (a_lin_ms2 * self._stroke_dir) < -0.5:
                    # Braking phase of current lift/drop stroke: clamp at 0 instead of overshooting backwards
                    braked_vz = self._vz_mps + a_lin_ms2 * dt
                    if braked_vz * self._stroke_dir <= 0.0 or abs(braked_vz) < 0.05:
                        prev_dir = self._stroke_dir
                        self._vz_mps = 0.0
                        self._stroke_dir = 0
                        # Only lock braking after a clear lift/free-fall stroke (avoid eating alternating walking steps!)
                        if prev_dir > 0 and self._dz_m >= 0.15:
                            self._brake_lock_until = t_m + 0.35
                            self._lift_hold_until = max(self._lift_hold_until, t_m + 6.0)
                        elif prev_dir < 0 and self._height_source == "free_fall+imu" and self._dz_m <= -0.20:
                            self._brake_lock_until = t_m + 0.25
                            self._drop_hold_until = max(self._drop_hold_until, t_m + 5.0)
                    else:
                        self._vz_mps = max(-2.5, min(2.5, braked_vz))
                else:
                    self._vz_mps = max(-2.5, min(2.5, (self._vz_mps + a_lin_ms2 * dt) * math.exp(-dt / 0.9)))
                    if abs(self._vz_mps) >= 0.12:
                        self._stroke_dir = 1 if self._vz_mps > 0 else -1

                next_dz = max(min_dz, min(max_dz, self._dz_m + self._vz_mps * dt))
                # High-pass centering during oscillatory walking (when NOT in a verified free-fall or lift hold)
                # Prevents gravity-projection lag & step bounce from ratcheting height to 0.00m!
                if not hold_low and not hold_lift and self._height_source != "free_fall+imu":
                    if self._stroke_dir <= 0:
                        next_dz *= math.exp(-dt / 0.45)
                        # Without verified 3D free-fall, cap downward IMU drift so normal walking stays realistic
                        next_dz = max(-0.25, next_dz)
                # Hold lifted height briefly when lifting significantly
                if next_dz >= 0.15 and self._vz_mps > 0.0:
                    self._lift_hold_until = max(self._lift_hold_until, t_m + 6.0)
                # Clear opposite hold on deliberate fresh stroke
                if a_lin_ms2 > 2.5 and self._vz_mps > 0.35 and tilt_abs < 25.0:
                    self._drop_hold_until = 0.0
                    self._height_source = "imu_rel"
                if a_lin_ms2 < -2.5 and self._vz_mps < -0.35:
                    self._lift_hold_until = 0.0
                self._dz_m = next_dz

            cur_h = max(0.0, self._box_height_m + self._dz_m)
            if self._dz_m <= -0.05:
                self._min_height_m = min(self._min_height_m, cur_h)
            elif self._is_stationary and not hold_low:
                self._min_height_m = self._box_height_m

            self._q_raw = quat_from_euler_yxz(self._pitch, self._yaw, self._roll)
            if self._q_ref is not None:
                self._q_disp = quat_normalize(quat_mul(quat_conj(self._q_ref), self._q_raw))
                raw_dp, raw_dy, raw_dr = euler_yxz_from_quat(self._q_disp)
            else:
                raw_dp = self._pitch
                raw_dy = self._yaw
                raw_dr = self._roll
                self._q_disp = self._q_raw

            # Apply small display deadband while stationary so box stays rock-solid on table
            if self._is_stationary:
                if abs(raw_dp - self._last_disp_pitch) < 0.45:
                    raw_dp = self._last_disp_pitch
                if abs(raw_dr - self._last_disp_roll) < 0.45:
                    raw_dr = self._last_disp_roll
                if abs(raw_dy - self._last_disp_yaw) < 0.45:
                    raw_dy = self._last_disp_yaw

            self._last_disp_pitch = raw_dp
            self._last_disp_roll = raw_dr
            self._last_disp_yaw = raw_dy
            self._disp_pitch = raw_dp
            self._disp_roll = raw_dr
            self._disp_yaw = raw_dy

            # Apply display-only axis sign if user calibrated a mirrored side, and map pitch/roll to Three.js (+Z front tips down)
            if self._q_ref is None:
                r_sign = self._cal_signs.get("roll", 1)
                self._q_disp = quat_from_euler_yxz(-raw_dp, raw_dy, raw_dr * r_sign)
            else:
                # Relative quaternion already tracks delta from q_ref
                self._q_disp = quat_normalize(quat_mul(quat_conj(self._q_ref), self._q_raw))

            sample = ImuSample(
                timestamp=time.time(),
                ax=ax, ay=ay, az=az,
                gx=gx, gy=gy, gz=gz,
                svm_g=svm,
                gyro_mag_dps=gyro_mag,
                pitch_deg=self._pitch,
                roll_deg=self._roll,
                simulated=simulated,
                yaw_deg=self._yaw,
                q=self._q_disp,
            )
            self._latest = sample
        if self._callback is not None:
            try:
                self._callback(sample)
            except Exception as exc:
                logger.warning("MPU6050 callback error: %s", exc)
        return sample

    def inject_sample(
        self,
        ax: float, ay: float, az: float,
        gx: float = 0.0, gy: float = 0.0, gz: float = 0.0,
        now_mono: Optional[float] = None,
    ) -> ImuSample:
        """Feed a synthetic sample (for unit tests / simulation)."""
        with self._lock:
            self._raw_buf.append((float(ax), float(ay), float(az), float(gx), float(gy), float(gz)))
        return self._update_filter(ax, ay, az, gx, gy, gz, simulated=True, now_mono=now_mono)

    def start(self) -> None:
        self.stop()
        ok = self._init_hardware()
        if ok:
            self.available = True
            self.simulated = False
            self.status = "ok"
            self.last_error = ""
            # Short non-blocking calibration on startup
            self.calibrate(min(self.calibrate_seconds, 1.5))
            self.message = f"MPU-6050 đang hoạt động (I2C-{self.i2c_bus} 0x{self.address:02x}, {self.sample_rate_hz} Hz, INT={self.int_pin})."
            self._running = True
            self._thread = threading.Thread(target=self._loop, name="MPU6050-Reader", daemon=True)
            self._thread.start()
        else:
            self.available = False
            self.simulated = True
            self.status = "warning"
            if not self.allow_simulation:
                self.status = "error"

    def _loop(self) -> None:
        fail_count = 0
        while self._running:
            t0 = time.perf_counter()
            if self._bus is None:
                break
            try:
                ax_r, ay_r, az_r, gx_r, gy_r, gz_r = self._read_raw_imu()
                with self._lock:
                    self._raw_buf.append((ax_r, ay_r, az_r, gx_r, gy_r, gz_r))
                    # Gentle online gyro bias tracking ONLY while resting truly still
                    if self._is_stationary:
                        self._gyro_bias[0] += 0.005 * (gx_r - self._gyro_bias[0])
                        self._gyro_bias[1] += 0.005 * (gy_r - self._gyro_bias[1])
                        self._gyro_bias[2] += 0.005 * (gz_r - self._gyro_bias[2])
                ax = ax_r - self._accel_bias[0]
                ay = ay_r - self._accel_bias[1]
                az = az_r - self._accel_bias[2]
                gx = gx_r - self._gyro_bias[0]
                gy = gy_r - self._gyro_bias[1]
                gz = gz_r - self._gyro_bias[2]
                self._update_filter(ax, ay, az, gx, gy, gz, simulated=False)
                fail_count = 0
            except Exception as exc:
                fail_count += 1
                self.last_error = str(exc)
                if fail_count >= 10:
                    self.available = False
                    self.simulated = True
                    self.status = "warning"
                    self.message = f"Mất kết nối I2C MPU-6050 ({exc}). Chuyển sang dự phòng."
                    break
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.002, self.sample_interval - elapsed))

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.6)
        if self._bus is not None:
            try:
                self._bus.close()
            except Exception:
                pass
            self._bus = None

    def get_latest(self) -> ImuSample:
        with self._lock:
            return self._latest

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            s = self._latest
            zero_active = self._q_ref is not None
            dp = self._disp_pitch
            dr = self._disp_roll
            dy = self._disp_yaw
            qd = self._q_disp
            has_rot = self._rot_matrix is not None
            rot_det = matrix_det_3x3(self._rot_matrix) if has_rot else 1.0
            cal_s1 = self._cal_step1_up is not None
            recorded_dirs = sorted(self._cal_refs.keys())
            stationary = self._is_stationary
            box_h = self._box_height_m
            vert_sign = self._vert_sign
            dz_m = self._dz_m
            min_h = self._min_height_m
            last_drop_m = self._last_drop_m
            ref_t = self._last_sample_mono if self._last_sample_mono > 0.0 else time.monotonic()
            drop_hold_active = (ref_t < self._drop_hold_until) or (
                self._height_source == "free_fall+imu" and math.hypot(self._pitch, self._roll) >= 35.0 and dz_m <= -0.25
            )
            free_fall_recent = (self._last_free_fall_ts > 0.0) and ((ref_t - self._last_free_fall_ts) <= 5.0)
            recent_peak_g = self._recent_peak_g if ((ref_t - self._recent_peak_ts) <= 3.5) else 1.0
            height_source = self._height_source
            axis_signs = dict(self._cal_signs)
        return {
            "name": "IMU MPU-6050 (GY-521)",
            "status": self.status,
            "available": self.available,
            "simulated": self.simulated,
            "has_smbus2": HAS_SMBUS,
            "i2c_bus": self.i2c_bus,
            "address": f"0x{self.address:02x}",
            "int_pin": self.int_pin,
            "sample_rate_hz": self.sample_rate_hz,
            "calibrated": self.calibrated,
            "ax": round(s.ax, 3),
            "ay": round(s.ay, 3),
            "az": round(s.az, 3),
            "gx": round(s.gx, 2),
            "gy": round(s.gy, 2),
            "gz": round(s.gz, 2),
            "pitch_deg": round(s.pitch_deg, 1),
            "roll_deg": round(s.roll_deg, 1),
            "yaw_deg": round(s.yaw_deg, 1),
            "display_pitch_deg": round(dp, 1),
            "display_roll_deg": round(dr, 1),
            "display_yaw_deg": round(dy, 1),
            "q": [round(float(v), 5) for v in qd],
            "zero_active": zero_active,
            "rot_active": has_rot,
            "rot_det": round(rot_det, 4),
            "cal_step1_ready": cal_s1,
            "recorded_directions": recorded_dirs,
            "stationary": stationary,
            "box_height_m": round(box_h, 2),
            "vert_sign": vert_sign,
            "dz_m": round(dz_m, 3),
            "est_height_m": round(max(0.0, box_h + dz_m), 2),
            "min_height_m": round(max(0.0, min_h), 2),
            "last_drop_m": round(max(0.0, last_drop_m), 2),
            "drop_hold_active": drop_hold_active,
            "free_fall_recent": free_fall_recent,
            "recent_peak_g": round(recent_peak_g, 2),
            "height_source": height_source,
            "axis_signs": axis_signs,
            "svm_g": round(s.svm_g, 2),
            "gyro_mag_dps": round(s.gyro_mag_dps, 1),
            "message": self.message,
            "last_error": self.last_error,
        }
