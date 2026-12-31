"""
vlm_button.py - Nút bấm vật lý trên Raspberry Pi 4 (mặc định BCM GPIO12 / Pin 32)
=================================================================================
- Đấu dây: 1 chân nút bấm -> GPIO12 (Pin vật lý 32), chân còn lại -> GND (Pin 30/34).
- Sử dụng điện trở kéo lên nội (PUD_UP, nhấn = mức LOW / 0).
- Dùng vòng polling 40 Hz thay cho add_event_detect() để tránh lỗi
  "Failed to add edge detection" trên Raspberry Pi OS Bookworm / kernel mới.
- Có debounce (250 ms) + xác nhận 2 mẫu liên tiếp chống nhiễu tiếp điểm.
- Chống crash: nếu chạy trên laptop/thiếu RPi.GPIO -> cảnh báo nhẹ và tiếp tục chạy.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("blindnav.vlm_button")

try:
    import RPi.GPIO as GPIO
    HAS_RPI_GPIO = True
except (ImportError, RuntimeError):
    GPIO = None
    HAS_RPI_GPIO = False


class GpioButtonManager:
    """Thread-safe active-LOW push button listener (GPIO12 -> GND, internal PUD_UP)."""

    def __init__(
        self,
        pin: int = 12,
        *,
        on_press: Optional[Callable[[], Any]] = None,
        debounce_ms: int = 250,
        poll_rate_hz: int = 40,
        events=None,
    ) -> None:
        self.pin = int(pin)
        self.on_press = on_press
        self.debounce_s = max(0.08, float(debounce_ms) / 1000.0)
        self.poll_interval = 1.0 / max(10, min(100, int(poll_rate_hz)))
        self.events = events

        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._gpio_ready = False

        self.available = False
        self.simulated = False
        self.status = "error"
        self.message = f"Chưa khởi tạo nút bấm GPIO{self.pin}."
        self.last_error = ""
        self.press_count = 0
        self.last_press_ts: float = 0.0

        # Edge + debounce state
        self._prev_low = False
        self._low_streak = 0
        self._last_fire_mono = 0.0

    def _log(self, level: str, msg: str) -> None:
        if self.events is not None:
            try:
                self.events.log("GPIO_BTN", level, msg)
            except Exception:
                pass

    def _setup_gpio(self) -> bool:
        if not HAS_RPI_GPIO:
            self.last_error = "Thiếu thư viện RPi.GPIO"
            self.message = f"Không có RPi.GPIO cho nút bấm VLM (GPIO{self.pin}). Dùng nút trên Dashboard để test."
            return False
        if self.pin < 2 or self.pin > 27:
            self.last_error = f"Chân BCM không hợp lệ: {self.pin}"
            self.message = f"Chân nút bấm GPIO{self.pin} không hợp lệ (2–27)."
            return False
        try:
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            self._gpio_ready = True
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.message = f"Không khởi tạo được nút bấm GPIO{self.pin}: {exc}"
            return False

    def start(self) -> None:
        self.stop()
        if self._setup_gpio():
            self.available = True
            self.simulated = False
            self.status = "ok"
            self.last_error = ""
            self.message = f"Nút bấm VLM sẵn sàng (BCM GPIO{self.pin} / PUD_UP, nhấn nối GND)."
            self._prev_low = False
            self._low_streak = 0
            self._running = True
            self._thread = threading.Thread(target=self._loop, name=f"VlmBtn-GPIO{self.pin}", daemon=True)
            self._thread.start()
            self._log("INFO", self.message)
        else:
            self.available = False
            self.simulated = False
            self.status = "error"
            if self.events is not None:
                try:
                    self.events.set_warning(
                        "hw.vlm_button",
                        "GPIO_BTN",
                        "BUTTON_ERROR",
                        self.message,
                        severity="ERR",
                        degraded_mode="",
                    )
                except Exception:
                    pass

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._gpio_ready and HAS_RPI_GPIO:
            try:
                GPIO.cleanup(self.pin)
            except Exception:
                pass
            self._gpio_ready = False

    def reconnect(self) -> Dict[str, Any]:
        self.start()
        return self.get_status()

    def set_pin(self, pin: int) -> Dict[str, Any]:
        new_pin = int(pin)
        if new_pin != self.pin:
            self.stop()
            self.pin = new_pin
            self.start()
        return self.get_status()

    def _fire_press(self, now_mono: float, *, source: str = "gpio") -> bool:
        with self._lock:
            if (now_mono - self._last_fire_mono) < self.debounce_s:
                return False
            self._last_fire_mono = now_mono
            self.press_count += 1
            self.last_press_ts = time.time()
        self._log("INFO", f"Nhấn nút GPIO{self.pin} ({source}).")
        if self.on_press is not None:
            try:
                self.on_press()
            except Exception as exc:
                logger.warning("GPIO button callback error: %s", exc)
        return True

    def process_raw_level(self, is_pressed_low: bool, now_mono: Optional[float] = None) -> bool:
        """Process one sampled level (exposed for deterministic unit testing)."""
        t = time.monotonic() if now_mono is None else float(now_mono)
        fired = False
        if is_pressed_low:
            self._low_streak += 1
            if self._low_streak >= 2 and not self._prev_low:
                self._prev_low = True
                fired = self._fire_press(t, source="gpio")
        else:
            self._low_streak = 0
            self._prev_low = False
        return fired

    def simulate_press(self) -> bool:
        return self._fire_press(time.monotonic(), source="simulated")

    def _loop(self) -> None:
        while self._running:
            try:
                val = GPIO.input(self.pin)
                self.process_raw_level(val == GPIO.LOW)
            except Exception as exc:
                self.last_error = str(exc)
                logger.debug("GPIO%d read error: %s", self.pin, exc)
                time.sleep(0.1)
                continue
            time.sleep(self.poll_interval)

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": f"Nút bấm VLM (GPIO{self.pin})",
            "pin_bcm": self.pin,
            "physical_pin": 32 if self.pin == 12 else None,
            "mode": "PUD_UP (nhấn nối GND)",
            "available": self.available,
            "simulated": self.simulated,
            "status": self.status,
            "message": self.message,
            "press_count": self.press_count,
            "last_press_ts": self.last_press_ts,
            "last_error": self.last_error,
        }
