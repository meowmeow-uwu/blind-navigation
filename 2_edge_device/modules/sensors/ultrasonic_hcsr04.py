"""
ultrasonic_hcsr04.py - Driver cảm biến khoảng cách siêu âm / Laser (15 Hz)
=============================================================================
Yêu cầu 1: Kiến trúc xử lý bất đồng bộ đa luồng (Multi-threaded Asynchronous)
- Luồng cảm biến chạy độc lập ở tần số 15 Hz.
- Tích hợp Callback khẩn cấp được gọi ngay sau khi có số đo dưới ngưỡng,
  hoàn toàn không bị phụ thuộc hay nghẽn bởi tốc độ suy luận của mô hình AI!
- Bộ đệm dữ liệu an toàn luồng (Thread-safe) và cơ chế Non-blocking Queue.
- Hỗ trợ cả phần cứng thật (RPi.GPIO) lẫn chế độ mô phỏng (Simulation/Keyboard/Web).
"""

import time
import queue
import threading
import logging
from typing import Optional, Tuple, Callable
from collections import deque

logger = logging.getLogger(__name__)

try:
    import RPi.GPIO as GPIO
    HAS_RPI_GPIO = True
except (ImportError, RuntimeError):
    HAS_RPI_GPIO = False


class HCSR04Sensor:
    """
    Driver cảm biến khoảng cách chạy đa luồng độc lập (mặc định 15 Hz).
    Gọi callback khẩn cấp ngay sau số đo dưới ngưỡng, độc lập với luồng AI.
    """

    def __init__(self,
                 trig_pin: int = 27,
                 echo_pin: int = 17,
                 min_range_m: float = 0.03,
                 max_range_m: float = 4.0,
                 poll_rate_hz: int = 15,
                 emergency_distance_m: float = 1.0,
                 filter_window: int = 3,
                 allow_simulation: bool = True):
        self.trig_pin = trig_pin
        self.echo_pin = echo_pin
        self.min_range_m = min_range_m
        self.max_range_m = max_range_m
        # HC-SR04 datasheet requires >= 60ms between triggers (~15-16 Hz max)
        self.poll_interval = 1.0 / max(2, min(poll_rate_hz, 20))
        self.emergency_distance_m = emergency_distance_m
        self.filter_window = filter_window
        self.allow_simulation = allow_simulation

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Dữ liệu đo mới nhất
        use_sim = (not HAS_RPI_GPIO) and allow_simulation
        self._latest_distance_m: Optional[float] = 2.5 if use_sim else None
        self._latest_timestamp: float = 0.0 if not use_sim else time.time()
        self._history = deque(maxlen=filter_window)
        self._is_emergency: bool = False

        # Hàng đợi bất đồng bộ (Non-blocking Queue)
        self.reading_queue: queue.Queue = queue.Queue(maxsize=10)

        # Callback khẩn cấp gọi sau mỗi số đo dưới ngưỡng.
        self._emergency_callback: Optional[Callable[[float], None]] = None
        self._last_emergency_cb_time = 0.0

        # Mô phỏng (Simulation)
        self._simulated_distance: float = 2.5
        self._is_simulated = use_sim
        self._gpio_ok = False
        self._error_message = "" if (HAS_RPI_GPIO or allow_simulation) else "Chưa có RPi.GPIO / cảm biến siêu âm"
        self._last_err_reason = ""
        self._fail_count = 0
        self._has_valid_once = False
        self._last_success_log_ts = 0.0
        self.is_manually_overridden = False
        # Diagnostic counters to pinpoint real HC-SR04 timeout causes
        self._diag = {
            "ok_count": 0,
            "echo_stuck_low": 0,
            "echo_stuck_high": 0,
            "out_of_range": 0,
            "gpio_errors": 0,
            "last_reason": "",
        }

        if HAS_RPI_GPIO:
            self._setup_gpio()
        elif not allow_simulation:
            print(f"[ULTRASONIC] ❌ Không nạp được thư viện RPi.GPIO. Kiểm tra cài đặt rpi-lgpio / RPi.GPIO.")

    def set_emergency_callback(self, cb: Callable[[float], None]):
        """Đăng ký callback gọi sau khi cảm biến có số đo dưới ngưỡng khẩn cấp."""
        self._emergency_callback = cb

    def _setup_gpio(self):
        try:
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.trig_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(self.echo_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
            GPIO.output(self.trig_pin, GPIO.LOW)
            time.sleep(0.06)
            self._gpio_ok = True
            self._error_message = ""
            if not self._is_simulated:
                self.poll_interval = max(self.poll_interval, 0.06)
                idle_echo = int(GPIO.input(self.echo_pin))
                print(f"[ULTRASONIC] ✅ Đã khởi tạo HC-SR04 (TRIG=GPIO{self.trig_pin}, ECHO=GPIO{self.echo_pin}, chu kỳ={int(self.poll_interval*1000)}ms, ECHO nghỉ={idle_echo})")
        except Exception as e:
            self._gpio_ok = False
            if self.allow_simulation:
                logger.error(f"[DISTANCE SENSOR] Lỗi GPIO: {e}. Chuyển sang mô phỏng.")
                self._is_simulated = True
            else:
                logger.error(f"[DISTANCE SENSOR] Lỗi GPIO: {e}. Không chuyển sang mô phỏng.")
                self._is_simulated = False
                self._error_message = f"Lỗi GPIO cảm biến siêu âm: {e}"
                print(f"[ULTRASONIC] ❌ Lỗi khởi tạo GPIO (TRIG={self.trig_pin}, ECHO={self.echo_pin}): {e}")

    def _record_error(self, reason: str):
        self._last_err_reason = reason
        self._error_message = reason
        self._fail_count += 1

    def _raw_measure(self) -> Optional[float]:
        if self._is_simulated:
            return self._simulated_distance
        if not self._gpio_ok:
            return None

        try:
            if GPIO.input(self.echo_pin) == GPIO.HIGH:
                self._record_error(f"Chân ECHO GPIO{self.echo_pin} bị kẹt mức HIGH trước khi phát xung (kiểm tra GND chung và cầu phân áp 1k/2k)")
                return None

            GPIO.output(self.trig_pin, GPIO.LOW)
            time.sleep(0.000002)
            GPIO.output(self.trig_pin, GPIO.HIGH)
            time.sleep(0.000010)
            GPIO.output(self.trig_pin, GPIO.LOW)

            t_start = time.perf_counter()
            wait_high_end = t_start + 0.035

            pulse_start = t_start
            while GPIO.input(self.echo_pin) == GPIO.LOW:
                pulse_start = time.perf_counter()
                if pulse_start > wait_high_end:
                    self._record_error(f"Chân ECHO GPIO{self.echo_pin} không lên mức HIGH (kiểm tra nguồn VCC 5V, dây TRIG GPIO{self.trig_pin}, ECHO hoặc lỏng dây)")
                    return None
            pulse_start = time.perf_counter()

            pulse_end = pulse_start
            wait_low_end = pulse_start + 0.035
            while GPIO.input(self.echo_pin) == GPIO.HIGH:
                pulse_end = time.perf_counter()
                if pulse_end > wait_low_end:
                    self._record_error(f"Chân ECHO GPIO{self.echo_pin} không hạ về LOW (vật quá xa >4m hoặc lỗi cầu phân áp/GND)")
                    return None
            pulse_end = time.perf_counter()

            duration = pulse_end - pulse_start
            distance_m = (duration * 343.0) / 2.0
            if self.min_range_m <= distance_m <= self.max_range_m:
                now = time.monotonic()
                if not self._has_valid_once or now - self._last_success_log_ts >= 10.0:
                    print(f"[ULTRASONIC] ✅ Đo được khoảng cách: {distance_m:.2f} m ({distance_m*100:.1f} cm)")
                    self._last_success_log_ts = now
                self._has_valid_once = True
                self._fail_count = 0
                self._error_message = ""
                self._last_err_reason = ""
                return distance_m
            self._record_error(f"Ngoài phạm vi đo ({distance_m:.2f}m, hợp lệ {self.min_range_m:.2f}-{self.max_range_m:.2f}m)")
            return None
        except Exception as e:
            self._record_error(f"Lỗi đọc GPIO: {e}")
            return None

    def get_diagnostics(self) -> dict:
        return dict(self._diag)

    def _poll_loop(self):
        """Vòng lặp đọc cảm biến theo chu kỳ đã cấu hình."""
        while self._running:
            t0 = time.perf_counter()
            dist = self._raw_measure()

            if dist is not None:
                with self._lock:
                    self._history.append(dist)
                    sorted_vals = sorted(self._history)
                    median_val = sorted_vals[len(sorted_vals) // 2]
                    self._latest_distance_m = median_val
                    self._latest_timestamp = time.time()
                    is_emer = (median_val < self.emergency_distance_m)
                    self._is_emergency = is_emer

                # Đẩy vào Non-blocking Queue
                try:
                    self.reading_queue.put_nowait((median_val, self._latest_timestamp, is_emer))
                except queue.Full:
                    try:
                        self.reading_queue.get_nowait()
                        self.reading_queue.put_nowait((median_val, self._latest_timestamp, is_emer))
                    except Exception:
                        pass

                # Gọi callback ngay sau số đo khẩn cấp, không chờ luồng AI.
                if is_emer and self._emergency_callback:
                    now = time.time()
                    if now - self._last_emergency_cb_time >= 0.05:
                        self._last_emergency_cb_time = now
                        try:
                            self._emergency_callback(median_val)
                        except Exception as e:
                            logger.error(f"[DISTANCE SENSOR] Lỗi gọi emergency callback: {e}")

            elapsed = time.perf_counter() - t0
            sleep_time = max(0.001, self.poll_interval - elapsed)
            time.sleep(sleep_time)

    def start(self):
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._poll_loop, name="Sensor-Thread", daemon=True)
            self._thread.start()

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if HAS_RPI_GPIO and not self._is_simulated:
            try:
                GPIO.cleanup([self.trig_pin, self.echo_pin])
            except Exception:
                pass

    def get_latest_reading(self) -> Tuple[Optional[float], float, bool]:
        """Lấy giá trị đo mới nhất: (distance_m, timestamp, is_emergency)"""
        with self._lock:
            # Nếu cảm biến thật nhưng quá 1.0 giây không nhận được xung -> mất kết nối / out of range
            if not self._is_simulated and (time.time() - self._latest_timestamp > 1.0):
                return None, self._latest_timestamp, False
            return self._latest_distance_m, self._latest_timestamp, self._is_emergency

    @property
    def is_simulated(self) -> bool:
        return self._is_simulated

    def set_simulated_distance(self, distance_m: float, manual: bool = True):
        if manual:
            self.is_manually_overridden = True
        self._simulated_distance = distance_m
        is_emer = (distance_m < self.emergency_distance_m)
        with self._lock:
            self._history.clear()
            self._history.append(distance_m)
            self._latest_distance_m = distance_m
            self._latest_timestamp = time.time()
            self._is_emergency = is_emer

        if is_emer and self._emergency_callback:
            now = time.time()
            if now - self._last_emergency_cb_time >= 0.1:
                self._last_emergency_cb_time = now
                try:
                    self._emergency_callback(distance_m)
                except Exception:
                    pass
