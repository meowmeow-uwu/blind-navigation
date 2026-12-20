"""
system_monitor.py - Thu thập thông số CPU, RAM, Nhiệt độ Pi 4, Uptime an toàn
"""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Dict, Optional

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    psutil = None
    HAS_PSUTIL = False


class SystemMonitor:
    def __init__(self) -> None:
        self.start_time = time.time()

    def _read_cpu_temp(self) -> Optional[float]:
        # Raspberry Pi / Linux thermal zone
        paths = (
            "/sys/class/thermal/thermal_zone0/temp",
            "/sys/devices/virtual/thermal/thermal_zone0/temp",
        )
        for p in paths:
            if os.path.exists(p):
                try:
                    raw = open(p, "r", encoding="utf-8").read().strip()
                    val = float(raw)
                    return round(val / 1000.0 if val > 200 else val, 1)
                except Exception:
                    continue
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

    def get_metrics(self) -> Dict[str, Any]:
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

        is_pi = False
        try:
            model_path = "/proc/device-tree/model"
            if os.path.exists(model_path):
                txt = open(model_path, "r", encoding="utf-8", errors="ignore").read().lower()
                is_pi = "raspberry pi" in txt
        except Exception:
            pass

        return {
            "cpu_percent": cpu_pct,
            "ram_percent": ram_pct,
            "disk_percent": disk_pct,
            "cpu_temp_c": self._read_cpu_temp(),
            "battery_percent": self._read_battery_pct(),
            "uptime_s": int(time.time() - self.start_time),
            "platform": platform.machine(),
            "is_raspberry_pi": is_pi,
        }
