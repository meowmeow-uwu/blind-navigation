"""
system_monitor.py - Thu thập thông số CPU, RAM, Nhiệt độ Pi 4, Uptime an toàn
"""

from __future__ import annotations

import os
import platform
import threading
import time
from typing import Any, Dict, Optional

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    psutil = None
    HAS_PSUTIL = False


class SystemMonitor:
    def __init__(self, cache_ttl_s: float = 2.0) -> None:
        self.start_time = time.time()
        self.cache_ttl_s = max(0.2, float(cache_ttl_s))
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._cached_metrics: Optional[Dict[str, Any]] = None
        self._platform = platform.machine()
        self._is_pi = False
        try:
            model_path = "/proc/device-tree/model"
            if os.path.exists(model_path):
                with open(model_path, "r", encoding="utf-8", errors="ignore") as f:
                    self._is_pi = "raspberry pi" in f.read().lower()
        except Exception:
            pass
        self._thermal_path: Optional[str] = None
        for p in (
            "/sys/class/thermal/thermal_zone0/temp",
            "/sys/devices/virtual/thermal/thermal_zone0/temp",
        ):
            if os.path.exists(p):
                self._thermal_path = p
                break

    def _read_cpu_temp(self) -> Optional[float]:
        if self._thermal_path:
            try:
                with open(self._thermal_path, "r", encoding="utf-8") as f:
                    val = float(f.read().strip())
                return round(val / 1000.0 if val > 200 else val, 1)
            except Exception:
                pass
        if HAS_PSUTIL and hasattr(psutil, "sensors_temperatures"):
            try:
                temps = psutil.sensors_temperatures() or {}
                for arr in temps.values():
                    if arr:
                        return round(float(arr[0].current), 1)
            except Exception:
                pass
        return None

    def _read_battery_pct(self) -> Optional[int]:
        if HAS_PSUTIL and hasattr(psutil, "sensors_battery"):
            try:
                bat = psutil.sensors_battery()
                if bat is not None:
                    return int(round(bat.percent))
            except Exception:
                pass
        return None

    def get_metrics(self, force: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force and self._cached_metrics is not None and (now - self._cached_at) < self.cache_ttl_s:
                out = dict(self._cached_metrics)
                out["uptime_s"] = int(time.time() - self.start_time)
                return out

        cpu_pct = None
        ram_pct = None
        disk_pct = None
        if HAS_PSUTIL:
            try:
                cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
            except Exception:
                pass
            try:
                ram_pct = round(float(psutil.virtual_memory().percent), 1)
            except Exception:
                pass
            try:
                disk_pct = round(float(psutil.disk_usage("/").percent), 1)
            except Exception:
                pass

        metrics = {
            "cpu_percent": cpu_pct,
            "ram_percent": ram_pct,
            "disk_percent": disk_pct,
            "cpu_temp_c": self._read_cpu_temp(),
            "battery_percent": self._read_battery_pct(),
            "uptime_s": int(time.time() - self.start_time),
            "platform": self._platform,
            "is_raspberry_pi": self._is_pi,
        }
        with self._lock:
            self._cached_at = now
            self._cached_metrics = metrics
        return dict(metrics)
