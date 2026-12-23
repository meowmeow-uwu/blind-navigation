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

import logging
import math
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional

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

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("ax", "ay", "az", "svm_g"):
            d[k] = round(float(d[k]), 3)
        for k in ("gx", "gy", "gz", "gyro_mag_dps", "pitch_deg", "roll_deg"):
            d[k] = round(float(d[k]), 2)
        return d


def _to_int16(msb: int, lsb: int) -> int:
    val = (msb << 8) | lsb
    return val - 65536 if val >= 0x8000 else val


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
        self._rot_matrix = rot_matrix

        self._bus = None
        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._callback: Optional[Callable[[ImuSample], None]] = None

        self._accel_scale = _ACCEL_SCALE_8G
        self._gyro_scale = _GYRO_SCALE_500
        self._gyro_bias = [0.0, 0.0, 0.0]
        self._accel_bias = [0.0, 0.0, 0.0]
        self._pitch = 0.0
        self._roll = 0.0
        self._last_ts = time.monotonic()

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
        buf = self._bus.read_i2c_block_data(self.address, _REG_ACCEL_XOUT_H, 14)
        ax = _to_int16(buf[0], buf[1]) / self._accel_scale
        ay = _to_int16(buf[2], buf[3]) / self._accel_scale
        az = _to_int16(buf[4], buf[5]) / self._accel_scale
        gx = _to_int16(buf[8], buf[9]) / self._gyro_scale
        gy = _to_int16(buf[10], buf[11]) / self._gyro_scale
        gz = _to_int16(buf[12], buf[13]) / self._gyro_scale
        return ax, ay, az, gx, gy, gz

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
            max(-0.15, min(0.15, mean_a[i] - (dom_sgn if i == dom_idx else 0.0)))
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
        dt = max(0.001, min(0.2, t_m - self._last_ts))
        self._last_ts = t_m

        if self._rot_matrix is not None:
            r = self._rot_matrix
            rx = r[0][0] * ax + r[0][1] * ay + r[0][2] * az
            ry = r[1][0] * ax + r[1][1] * ay + r[1][2] * az
            rz = r[2][0] * ax + r[2][1] * ay + r[2][2] * az
            rgx = r[0][0] * gx + r[0][1] * gy + r[0][2] * gz
            rgz = r[2][0] * gx + r[2][1] * gy + r[2][2] * gz
            acc_pitch = math.degrees(math.atan2(rz, max(1e-6, math.hypot(rx, ry))))
            acc_roll = math.degrees(math.atan2(rx, max(1e-6, math.hypot(rz, ry))))
            a = self.alpha
            self._pitch = a * (self._pitch - rgx * dt) + (1.0 - a) * acc_pitch
            self._roll = a * (self._roll + rgz * dt) + (1.0 - a) * acc_roll
        else:
            acc_pitch = math.degrees(math.atan2(ax, max(1e-6, math.sqrt(ay * ay + az * az))))
            acc_roll = math.degrees(math.atan2(ay, max(1e-6, math.sqrt(ax * ax + az * az))))
            a = self.alpha
            self._pitch = a * (self._pitch + gy * dt) + (1.0 - a) * acc_pitch
            self._roll = a * (self._roll + gx * dt) + (1.0 - a) * acc_roll

        svm = math.sqrt(ax * ax + ay * ay + az * az)
        gyro_mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        sample = ImuSample(
            timestamp=time.time(),
            ax=ax, ay=ay, az=az,
            gx=gx, gy=gy, gz=gz,
            svm_g=svm,
            gyro_mag_dps=gyro_mag,
            pitch_deg=self._pitch,
            roll_deg=self._roll,
            simulated=simulated,
        )
        with self._lock:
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
                ax, ay, az, gx, gy, gz = self._read_raw_imu()
                ax -= self._accel_bias[0]
                ay -= self._accel_bias[1]
                az -= self._accel_bias[2]
                gx -= self._gyro_bias[0]
                gy -= self._gyro_bias[1]
                gz -= self._gyro_bias[2]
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
        s = self.get_latest()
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
            "pitch_deg": round(s.pitch_deg, 1),
            "roll_deg": round(s.roll_deg, 1),
            "svm_g": round(s.svm_g, 2),
            "gyro_mag_dps": round(s.gyro_mag_dps, 1),
            "message": self.message,
            "last_error": self.last_error,
        }
