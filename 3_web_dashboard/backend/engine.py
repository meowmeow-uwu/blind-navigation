"""
engine.py - Lõi điều phối AI Pipeline + Hardware + Telemetry trên Raspberry Pi 4
================================================================================
- Chạy vòng lặp nền (Inference Thread): Grab Frame -> Detect -> Track -> Fuse Ultrasonic
  -> Risk Scoring -> Annotate & JPEG Encode -> Update Telemetry.
- Hỗ trợ đổi nóng (hot-swap) Model YOLO và Thuật toán Tracking ngay khi đang chạy.
- Mọi exception đều bị chặn cục bộ, chuyển thành warning rõ ràng, KHÔNG crash.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .audio_arbitrator import AudioArbitrator, AudioClass, emergency_beep_interval
from .audio_output import playback_wav
from .config import (
    BLIND_NAV_ROOT,
    DEFAULT_CLASS_DANGER_WEIGHTS,
    EDGE_DEVICE_DIR,
    MODEL_DEV_DIR,
    RuntimeConfigStore,
)
from .detectors import BaseEdgeDetector, FallbackNoopDetector, build_detector
from .exceptions import (
    EdgeAppError,
    EventLogger,
    InferenceError,
    ModelLoadError,
    TrackerError,
)
from .hardware.camera import CameraManager
from .hardware.gps import GpsManager
from .hardware.system_monitor import SystemMonitor
from .hardware.ultrasonic import UltrasonicManager
from .hardware.vlm_button import GpioButtonManager
from .model_registry import ModelRegistry, ModelSpec
from .tracker_manager import TrackerManager
from .tts_cache import LazyNeuralTTSCache
from .onnx_fall_adapter import OnnxFallAdapter

logger = logging.getLogger("blindnav.engine")

if str(EDGE_DEVICE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DEVICE_DIR))

try:
    from core.fusion_engine import SensorFusionEngine
    from core.kalman_fusion import (
        CameraDistanceEstimator,
        OnlineScaleCalibrator,
        TrackDistanceKalmanFilter,
    )
    from core.free_path_advisor import FreePathAdvisor, compute_ttc, map_corridor_zone
    from modules.decision.track_state_manager import TrackStateManager
    from modules.tracking.byte_tracker import TrackedItem
    from modules.sensors.mpu6050_driver import MPU6050Driver
    from modules.safety.fall_detector import FallDetector, STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED
    from modules.safety.ensemble_fall_detector import EnsembleFallDetector, load_rot
    from modules.audio.vi_labels import (
        AUDIO_CACHE_DIR,
        normalize_label_vi,
        normalize_lane_vi,
        resolve_audio_cache_path,
    )
    from modules.vision_cloud.vision_cloud_runner import describe_scene as vlm_describe_scene, is_vlm_busy
    HAS_EDGE_DECISION = True
except Exception as exc:
    SensorFusionEngine = None
    CameraDistanceEstimator = None
    OnlineScaleCalibrator = None
    TrackDistanceKalmanFilter = None
    FreePathAdvisor = None
    compute_ttc = None
    map_corridor_zone = None
    TrackStateManager = None
    TrackedItem = None
    MPU6050Driver = None
    FallDetector = None
    EnsembleFallDetector = None
    load_rot = None
    AUDIO_CACHE_DIR = BLIND_NAV_ROOT / "audio_cache" / "vi"
    normalize_label_vi = None
    normalize_lane_vi = None
    resolve_audio_cache_path = None
    vlm_describe_scene = None
    is_vlm_busy = lambda: False
    STATE_COUNTDOWN_SOS = "COUNTDOWN_SOS"
    STATE_SOS_TRIGGERED = "SOS_TRIGGERED"
    HAS_EDGE_DECISION = False
    logger.warning("Could not import edge_device decision modules (%s); using built-in fallback.", exc)

SOS_EVENTS_DIR: Path = BLIND_NAV_ROOT / "logs" / "sos_events"

# Crisp proximity beep: 880 Hz sine, 70 ms, 10 ms fade-in/out so rapid 0.14s beeps stay sharply separated
BEEP_WAV_PATH = "/tmp/blind_nav_beep_fast.wav"
_OLD_BEEP_WAV_PATHS = ("/tmp/blindnav_short_beep.wav", "/tmp/blind_nav_beep_v2.wav", "/tmp/blind_nav_beep_soft.wav")


def _soft_beep_interval(dist_m: Optional[float], max_dist_m: float = 1.0) -> float:
    """Emergency beep cadence: 0.14s (very close) .. 1.15s (edge of warning zone)."""
    return emergency_beep_interval(dist_m, max_dist_m=max_dist_m)


def _ensure_beep_wav() -> None:
    for old in _OLD_BEEP_WAV_PATHS:
        try:
            if os.path.exists(old):
                os.remove(old)
        except Exception:
            pass
    if os.path.exists(BEEP_WAV_PATH):
        return
    try:
        sr = 16000
        dur = 0.070
        n = int(sr * dur)
        fade = max(1, int(sr * 0.010))
        amp = 10000.0
        freq = 880.0
        with wave.open(BEEP_WAV_PATH, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            for i in range(n):
                env = 1.0
                if i < fade:
                    env = i / float(fade)
                elif i >= n - fade:
                    env = (n - 1 - i) / float(fade)
                val = int(amp * env * math.sin(2.0 * math.pi * freq * (i / sr)))
                f.writeframes(struct.pack("<h", val))
    except Exception:
        pass


class LastKnownCenterMemory:
    """
    Nhớ nhãn đối tượng hợp lệ gần nhất ở làn CENTER (Task 2 - Mục 3.2):
    - Lưu lại nhãn khi YOLO thấy vật ở làn CENTER trong vùng 0.8m..2.5m (hoặc không có khoảng cách).
    - Khi vật tiến sát camera (<1.5m) làm YOLO mất bbox -> kế thừa nhãn nếu còn trong 4.0s.
    - Tự xóa nếu siêu âm đo trống (> 2.2m) liên tục > 1.5s.
    """

    def __init__(self, max_age_s: float = 4.0, clear_dist_m: float = 2.2, clear_hold_s: float = 1.5) -> None:
        self.max_age_s = float(max_age_s)
        self.clear_dist_m = float(clear_dist_m)
        self.clear_hold_s = float(clear_hold_s)
        self._item: Optional[Dict[str, Any]] = None
        self._clear_since: Optional[float] = None

    def update_from_center(self, class_name: str, dist_m: Optional[float], now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else float(now)
        if dist_m is not None and not (0.8 <= float(dist_m) <= 2.5):
            return
        lbl_vi = _vi_label_whitelist(class_name)
        if lbl_vi is None or lbl_vi.lower() == "vật cản":
            return
        self._item = {
            "class_name": str(class_name),
            "label_vi": lbl_vi,
            "label_ascii": _ascii_display_label(class_name),
            "timestamp": t,
            "dist_m": dist_m,
        }
        self._clear_since = None

    def observe_ultrasonic(self, us_dist_m: Optional[float], now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else float(now)
        if us_dist_m is not None and float(us_dist_m) > self.clear_dist_m:
            if self._clear_since is None:
                self._clear_since = t
            elif (t - self._clear_since) > self.clear_hold_s:
                self._item = None
                self._clear_since = None
        else:
            self._clear_since = None

    def recall(self, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if self._item is None:
            return None
        t = time.monotonic() if now is None else float(now)
        if (t - self._item["timestamp"]) <= self.max_age_s:
            return self._item
        self._item = None
        return None

    def reset(self) -> None:
        self._item = None
        self._clear_since = None


import unicodedata


def _ascii_display_label(name: str) -> str:
    """Convert label to pure ASCII for OpenCV putText so 'vật cản' never renders as 'v?t c?n'."""
    s = (name or "VAT CAN").strip()
    low = s.lower()
    if "vật cản" in low or "vat can" in low or "obstacle" in low:
        return "VAT CAN"
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    ascii_only = "".join(ch if 32 <= ord(ch) < 127 else "" for ch in s).strip()
    return ascii_only or "VAT CAN"


class MotionChangeGate:
    """
    Bộ lọc chống nói lặp theo Δd/Δt (fix_audio.md Mục 2.2) — áp dụng cho MỌI tracker & siêu âm (track_id=-1):
    - Khóa ngữ nghĩa: (class_vi, lane)
    - Xuất hiện mới (<= 3.0m) và ổn định >= 3 frame -> đọc 1 lần, lưu (d_spoken, t_spoken).
    - Tiến lại gần sau min_dt >= 1.0s: chỉ đọc cập nhật khi
      Δd = d_spoken - d_now >= 0.40m VÀ v = Δd / min(Δt, 3.0) >= 0.25 m/s.
    - Đứng yên hoặc đi xa -> IM LẶNG HOÀN TOÀN. Chỉ reset khi biến mất liên tục > 5.0s.
    - Chống bíp lặp trên bàn / sát tường (< 1.0m): nếu |Δd| < 0.10m kéo dài > 3.0s -> tạm dừng bíp.
    """

    def __init__(
        self,
        *,
        min_stable_frames: int = 1,
        max_warn_dist_m: float = 3.0,
        min_dt_s: float = 1.0,
        min_delta_d_m: float = 0.40,
        min_speed_mps: float = 0.25,
        absent_reset_s: float = 2.5,
        beep_static_tol_m: float = 0.10,
        beep_static_timeout_s: float = 3.0,
    ) -> None:
        self.min_stable_frames = int(min_stable_frames)
        self.max_warn_dist_m = float(max_warn_dist_m)
        self.min_dt_s = float(min_dt_s)
        self.min_delta_d_m = float(min_delta_d_m)
        self.min_speed_mps = float(min_speed_mps)
        self.absent_reset_s = float(absent_reset_s)
        self.beep_static_tol_m = float(beep_static_tol_m)
        self.beep_static_timeout_s = float(beep_static_timeout_s)

        # (class_vi, lane) -> state dict
        self._entries: Dict[Tuple[str, str], Dict[str, Any]] = {}
        # Static emergency beep suppression state
        self._beep_ref_d: Optional[float] = None
        self._beep_static_since: Optional[float] = None
        self._beep_paused: bool = False

    def reset(self) -> None:
        self._entries.clear()
        self._beep_ref_d = None
        self._beep_static_since = None
        self._beep_paused = False

    def prune_absent(self, now: float) -> None:
        stale = [k for k, v in self._entries.items() if (now - v["last_seen_t"]) > self.absent_reset_s]
        for k in stale:
            del self._entries[k]

    def should_speak(self, class_vi: str, lane: str, dist_m: Optional[float], now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        self.prune_absent(t)
        d_now = float(dist_m) if (dist_m is not None and math.isfinite(float(dist_m))) else 2.0
        if d_now > self.max_warn_dist_m:
            return False

        key = (class_vi, lane)
        rec = self._entries.get(key)
        if rec is None:
            self._entries[key] = {
                "frames": 1,
                "spoken": self.min_stable_frames <= 1,
                "d_spoken": d_now,
                "t_spoken": t,
                "last_seen_t": t,
            }
            return self.min_stable_frames <= 1

        rec["last_seen_t"] = t
        if not rec["spoken"]:
            rec["frames"] += 1
            if rec["frames"] >= self.min_stable_frames:
                rec["spoken"] = True
                rec["d_spoken"] = d_now
                rec["t_spoken"] = t
                return True
            return False

        # Already spoken: only re-speak on genuine approach (Δd >= 0.40m & v >= 0.25 m/s after min_dt >= 1.0s)
        dt = t - rec["t_spoken"]
        if dt < self.min_dt_s:
            return False
        delta_d = rec["d_spoken"] - d_now
        if delta_d < self.min_delta_d_m:
            return False
        speed = delta_d / min(dt, 3.0)
        if speed >= self.min_speed_mps:
            rec["d_spoken"] = d_now
            rec["t_spoken"] = t
            return True
        return False

    def mark_spoken(self, class_vi: str, lane: str, dist_m: Optional[float], now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else float(now)
        d_now = float(dist_m) if (dist_m is not None and math.isfinite(float(dist_m))) else 2.0
        self._entries[(class_vi, lane)] = {
            "frames": self.min_stable_frames,
            "spoken": True,
            "d_spoken": d_now,
            "t_spoken": t,
            "last_seen_t": t,
        }

    def should_beep(self, in_emergency: bool, dist_m: Optional[float], now: Optional[float] = None) -> bool:
        """Pause continuous beep if emergency distance stays static (|Δd| < 0.10m) for > 3.0s."""
        t = time.monotonic() if now is None else float(now)
        if not in_emergency:
            self._beep_ref_d = None
            self._beep_static_since = None
            self._beep_paused = False
            return False

        d_now = float(dist_m) if (dist_m is not None and math.isfinite(float(dist_m))) else 0.7
        if self._beep_ref_d is None:
            self._beep_ref_d = d_now
            self._beep_static_since = t
            self._beep_paused = False
            return True

        if abs(d_now - self._beep_ref_d) >= self.beep_static_tol_m:
            # Resume beep only when distance decreases >= 0.15m from paused ref
            delta_closer = self._beep_ref_d - d_now
            if delta_closer >= 0.15:
                self._beep_ref_d = d_now
                self._beep_static_since = t
                self._beep_paused = False
            elif not self._beep_paused:
                self._beep_ref_d = d_now
                self._beep_static_since = t
            return not self._beep_paused

        # Distance static within ±0.10m
        if self._beep_static_since is not None and (t - self._beep_static_since) > self.beep_static_timeout_s:
            self._beep_paused = True
        return not self._beep_paused


def _load_edge_fusion_config() -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    edge_cfg = EDGE_DEVICE_DIR / "configs" / "config.yaml"
    if edge_cfg.exists():
        try:
            cfg = yaml.safe_load(edge_cfg.read_text(encoding="utf-8")) or {}
        except Exception:
            cfg = {}
    # Merge ROD danger weights from 1_model_development/configs/danger_classes.yaml
    weights = dict(DEFAULT_CLASS_DANGER_WEIGHTS)
    if isinstance(cfg.get("class_danger_weights"), dict):
        for k, v in cfg["class_danger_weights"].items():
            weights[str(k).lower()] = float(v)
    danger_yaml = MODEL_DEV_DIR / "configs" / "danger_classes.yaml"
    if danger_yaml.exists():
        try:
            dy = yaml.safe_load(danger_yaml.read_text(encoding="utf-8")) or {}
            groups = dy.get("groups", {})
            for cname in groups.get("critical", {}).get("classes", []):
                weights[str(cname).lower()] = max(weights.get(str(cname).lower(), 0.5), 0.90)
            for cname in groups.get("surface_hazard", {}).get("classes", []):
                if str(cname).lower() not in ("road", "pedestrian crosswalk"):
                    weights[str(cname).lower()] = max(weights.get(str(cname).lower(), 0.5), 0.88)
        except Exception:
            pass
    cfg["class_danger_weights"] = weights
    return cfg


# Short 1-2 word Vietnamese keywords (matches 2_edge_device/modules/audio/audio_manager.py)
CLASS_VI_MAP: Dict[str, str] = {
    "person": "Người",
    "bike": "Xe đạp",
    "bicycle": "Xe đạp",
    "car": "Ô tô",
    "motorcycle": "Xe máy",
    "bus": "Xe buýt",
    "truck": "Xe tải",
    "train": "Tàu",
    "stairs": "Cầu thang",
    "manhole": "Hố ga",
    "electrical pole": "Cột",
    "pole": "Cột",
    "electrical box": "Tủ điện",
    "guard rail": "Lan can",
    "traffic cone": "Cọc chắn",
    "traffic sign": "Biển báo",
    "teraffic barrel": "Thùng chắn",
    "fire hydrant": "Trụ nước",
    "dustbin": "Thùng rác",
    "bench": "Băng ghế",
    "chair": "Ghế",
    "couch": "Ghế dài",
    "dining table": "Bàn",
    "table": "Bàn",
    "door": "Cửa",
    "bed": "Giường",
    "plant pot": "Chậu cây",
    "potted plant": "Chậu cây",
    "bicycle rack": "Giá xe",
    "dog": "Chó",
    "cat": "Mèo",
    "backpack": "Ba lô",
    "suitcase": "Vali",
    "vật cản": "Vật cản",
    "vật cản (siêu âm)": "Vật cản",
}

# Background/non-actionable classes that should NEVER spam voice guidance
NON_OBSTACLE_CLASSES = {"road", "building", "pedestrian crosswalk", "tree", "traffic light"}


def _vi_label(name: str) -> str:
    """Strictly normalized Vietnamese label; fallback is ALWAYS 'Vật cản' (never English)."""
    if normalize_label_vi is not None:
        res = normalize_label_vi(name)
        return res if res is not None else "Vật cản"
    key = (name or "").strip().lower()
    return CLASS_VI_MAP.get(key, "Vật cản")


def _vi_label_whitelist(name: str) -> Optional[str]:
    """Returns Vietnamese label if in obstacle whitelist, else None (ignore non-obstacle)."""
    if normalize_label_vi is not None:
        return normalize_label_vi(name)
    key = (name or "").strip().lower()
    return CLASS_VI_MAP.get(key)


def _lane_vi(lane: str) -> str:
    if normalize_lane_vi is not None:
        return normalize_lane_vi(lane)
    return {"left": "bên trái", "center": "trước mặt", "right": "bên phải"}.get(lane, "trước mặt")


def _classify_lane_hysteresis(cx_norm: float, prev_lane: Optional[str] = None) -> str:
    """Lane classifier with 0.05 hysteresis band around 0.33 / 0.67 to stop jitter."""
    if prev_lane == "left":
        return "center" if cx_norm > 0.38 else "left"
    if prev_lane == "right":
        return "center" if cx_norm < 0.62 else "right"
    if prev_lane == "center":
        if cx_norm < 0.28:
            return "left"
        if cx_norm > 0.72:
            return "right"
        return "center"
    if cx_norm < 1.0 / 3.0:
        return "left"
    if cx_norm > 2.0 / 3.0:
        return "right"
    return "center"


def _classify_lane(bbox: Tuple[int, int, int, int], width: int) -> str:
    cx = (bbox[0] + bbox[2]) / 2.0
    if cx < width / 3.0:
        return "left"
    if cx > (2.0 * width) / 3.0:
        return "right"
    return "center"


def _estimate_distance_pinhole(bbox: Tuple[int, int, int, int], frame_w: int, frame_h: int) -> float:
    """Rough camera-only fallback distance heuristic when ultrasonic echo is outside beam."""
    box_h = max(12.0, float(bbox[3] - bbox[1]))
    ratio = box_h / max(1.0, float(frame_h))
    est = 1.05 / max(0.18, ratio)
    return round(max(0.35, min(6.0, est)), 2)


def _compute_risk_score(
    distance_m: float,
    class_name: str,
    bbox: Tuple[int, int, int, int],
    frame_w: int,
) -> float:
    s_dist = math.exp(-1.1 * max(0.05, distance_m))
    s_class = DEFAULT_CLASS_DANGER_WEIGHTS.get(
        class_name.lower(),
        DEFAULT_CLASS_DANGER_WEIGHTS.get("default", 0.50),
    )
    cx = (bbox[0] + bbox[2]) / 2.0
    norm_offset = abs(cx - frame_w / 2.0) / max(1.0, frame_w / 2.0)
    s_heading = max(0.2, 1.0 - norm_offset * 0.7)
    score = 0.45 * s_dist + 0.35 * s_class + 0.20 * s_heading
    return round(min(1.0, max(0.0, score)), 3)


def _color_for_track(track_id: int, is_emergency: bool) -> Tuple[int, int, int]:
    if is_emergency:
        return (48, 48, 239)  # Red BGR
    palette = [
        (238, 211, 34),
        (129, 185, 16),
        (11, 158, 245),
        (248, 140, 129),
        (153, 72, 236),
        (166, 184, 20),
    ]
    return palette[abs(int(track_id)) % len(palette)]


class EdgePipelineEngine:
    def __init__(self) -> None:
        self.config_store = RuntimeConfigStore()
        self.events = EventLogger(max_logs=400)
        self.registry = ModelRegistry()
        self.sys_mon = SystemMonitor()

        cfg = self.config_store.get_all()
        self.camera = CameraManager(
            events=self.events,
            device_id=cfg["camera_device_id"],
            width=cfg["camera_width"],
            height=cfg["camera_height"],
            fps=cfg["camera_fps"],
            allow_video_fallback=cfg["camera_fallback_video"],
        )
        self.ultrasonic = UltrasonicManager(
            events=self.events,
            trig_pin=cfg["ultrasonic_trig_pin"],
            echo_pin=cfg["ultrasonic_echo_pin"],
            poll_rate_hz=cfg["ultrasonic_poll_rate_hz"],
            emergency_distance_m=cfg["emergency_distance_m"],
            beam_angle_deg=cfg["ultrasonic_beam_angle_deg"],
        )
        self.gps = GpsManager(
            events=self.events,
            port=cfg["gps_port"],
            baudrate=cfg["gps_baudrate"],
        )

        self._model_lock = threading.RLock()
        self._tracker_lock = threading.RLock()
        self._frame_lock = threading.RLock()
        self._state_lock = threading.RLock()

        self._detector: BaseEdgeDetector = FallbackNoopDetector(
            ModelSpec(
                id="none",
                name="No Model Loaded",
                family="None",
                runtime="none",
                precision="fp32",
                dataset="-",
                imgsz=320,
                num_classes=0,
                classes=[],
                path="",
                available=False,
            )
        )
        self._active_model_spec: Optional[ModelSpec] = None
        self.tracker = TrackerManager(
            tracker_id=cfg["tracker_id"],
            max_age=cfg["tracker_max_age"],
            min_hits=cfg["tracker_min_hits"],
            iou_threshold=cfg["tracker_iou_threshold"],
        )

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_jpeg: bytes = b""
        self._last_jpeg_id: int = 0
        self._fps_ema: float = 0.0
        self._last_loop_ts: float = time.perf_counter()
        self._consecutive_inf_errors: int = 0

        self._obstacles: List[Dict[str, Any]] = []
        self._active_scenario: str = "normal"
        self._emergency: bool = False
        self._emergency_reason: str = ""
        self._ultrasonic_emergency_active: bool = False
        self._alerts: Deque[Dict[str, Any]] = deque(maxlen=40)
        self._unacked_alerts: int = 0
        self._last_alert_ts: float = 0.0
        self._alert_seq: int = 0
        self._last_tts_text: str = ""
        self._last_tts_ts: float = 0.0
        self._last_tts_id: int = 0
        self._last_tts_priority: str = "normal"
        self._last_tts_hw_played: bool = False
        self._audio_mode: str = "safe"  # "safe" | "guidance" | "emergency"
        self._beep_interval_s: float = 0.0
        self._last_beep_ts: float = 0.0
        self._last_emg_dist_m: Optional[float] = None
        self._beep_thread: Optional[threading.Thread] = None
        self._last_auto_tts_ts: float = 0.0
        # 3-layer track-independent anti-spam state (fix_audio.md + task_2.md)
        self._motion_gate = MotionChangeGate()
        self._last_center_mem = LastKnownCenterMemory(max_age_s=4.0, clear_dist_m=2.2, clear_hold_s=1.5)
        self._spoken_phrases: Dict[Tuple[str, str], Tuple[float, float]] = {}  # (label_vi, lane_vi) -> (ts, dist_m)
        self._last_phrase_time: Dict[str, float] = {}                          # phrase -> ts
        self._track_lane_mem: Dict[int, str] = {}                              # track_id -> prev_lane for hysteresis
        self._tts_thread: Optional[threading.Thread] = None
        self._tts_job_lock = threading.Lock()
        self._tts_state_lock = threading.Lock()
        self._tts_current_rank: int = 0
        self._tts_generation: int = 0
        self._tts_pending: Optional[Tuple[str, str, str, int, bool, float, int]] = None
        self._ptt_wavs: Dict[str, Path] = {}
        self._tts_proc: Optional[subprocess.Popen] = None
        self._tts_proc_lock = threading.Lock()
        self._audio_arbiter = AudioArbitrator(on_preempt=self._preempt_speech)
        self._last_followup_ts: float = 0.0
        self._sos_acked: bool = False
        self._sos_acked_by: str = ""
        self._sos_acked_ts: float = 0.0
        self._last_caregiver_msg: Optional[Dict[str, Any]] = None
        self._speaker_bin: Optional[str] = shutil.which("espeak-ng") or shutil.which("espeak")
        self._aplay_bin: Optional[str] = shutil.which("aplay") or shutil.which("afplay")
        self._last_tts_backend: str = "browser"
        self._last_tts_hw_played: bool = False
        self._lazy_tts = LazyNeuralTTSCache(
            BLIND_NAV_ROOT / "audio_cache",
            backend=str(cfg.get("tts_backend", "auto")),
            piper_model_path=str(cfg.get("tts_piper_model", "") or ""),
            edge_voice=str(cfg.get("tts_edge_voice", "vi-VN-HoaiMyNeural") or "vi-VN-HoaiMyNeural"),
            edge_pitch=str(cfg.get("tts_edge_pitch", "+0Hz") or "+0Hz"),
            edge_rate=str(cfg.get("tts_edge_rate", "+5%") or "+5%"),
            espeak_voice=str(cfg.get("tts_voice", "vi+f3") or "vi+f3"),
            espeak_pitch=int(cfg.get("tts_pitch", 55)),
            enabled=bool(cfg.get("tts_lazy_cache_enabled", True)),
        )
        _ensure_beep_wav()

        # Reuse real 2_edge_device decision & fusion engines
        self._edge_fusion_cfg = _load_edge_fusion_config()
        self._edge_fusion_cfg.setdefault("ultrasonic", {})["emergency_distance_m"] = float(cfg["emergency_distance_m"])
        self._edge_fusion_cfg.setdefault("free_path", {})["p0_us_dist_m"] = float(cfg["emergency_distance_m"])
        self._fusion_engine = SensorFusionEngine(self._edge_fusion_cfg) if HAS_EDGE_DECISION else None
        self._track_state_mgr = (
            TrackStateManager(
                cooldown_seconds=max(3.0, float(cfg.get("tts_cooldown_s", 3.0))),
                re_alert_delta=0.25,
                max_ttl=30.0,
            )
            if HAS_EDGE_DECISION
            else None
        )
        self._frame_counter: int = 0
        # 3-mode distance source control: "ultrasonic_only" | "camera_only" | "auto_fusion"
        init_dmode = str(cfg.get("distance_mode", "ultrasonic_only"))
        if init_dmode not in ("ultrasonic_only", "camera_only", "auto_fusion"):
            init_dmode = "ultrasonic_only"
        self._distance_mode: str = init_dmode
        self._track_dist_ema: Dict[int, float] = {}
        self._cam_dist_est = (
            CameraDistanceEstimator(
                f_x=float(cfg.get("camera_fx", 480.0)),
                f_y=float(cfg.get("camera_fy", 480.0)),
                c_x=float(cfg.get("camera_width", 640)) / 2.0,
                c_y=float(cfg.get("camera_height", 480)) / 2.0,
                camera_height_m=float(cfg.get("camera_height_m", 1.45)),
                tilt_angle_deg=float(cfg.get("camera_tilt_deg", 5.0)),
                frame_height=int(cfg.get("camera_height", 480)),
                frame_width=int(cfg.get("camera_width", 640)),
            )
            if CameraDistanceEstimator is not None
            else None
        )
        self._track_kalman: Dict[int, Any] = {}
        self._track_kalman_ts: Dict[int, float] = {}
        self._scale_calib = OnlineScaleCalibrator() if OnlineScaleCalibrator is not None else None
        self._last_valid_us_dist: Optional[float] = None
        self._last_valid_us_ts: float = 0.0
        self._cam_emg_streak: int = 0
        # Track previous smoothed distance to estimate closing speed (v_close = -d_dot) for TTC
        self._track_dist_hist: Dict[int, Tuple[float, float]] = {}

        # Task 1: FreePathAdvisor (LEFT < 0.35W, CENTER, RIGHT > 0.65W) & TTC priority
        fp_cfg = self._edge_fusion_cfg.get("free_path", {})
        self._free_path_advisor = FreePathAdvisor(fp_cfg) if FreePathAdvisor is not None else None
        self._last_cue: Dict[str, Any] = {
            "priority": "NONE",
            "text": "",
            "beep_pattern": "none",
            "free_direction": "CENTER",
            "should_speak": False,
            "zone_distances": {"LEFT": 5.0, "CENTER": 5.0, "RIGHT": 5.0},
            "zone_clear": {"LEFT": True, "CENTER": True, "RIGHT": True},
            "top_ttc_sec": None,
        }

        # Task 1: MPU-6050 (I2C1 0x68, INT GPIO4) & 4-stage Fall Detection FSM + SOS
        mpu_cfg = dict(self._edge_fusion_cfg.get("mpu6050", {}))
        fall_overrides = {
            "free_fall_g": cfg.get("fall_free_fall_g"),
            "free_fall_ms": cfg.get("fall_free_fall_ms"),
            "impact_g": cfg.get("fall_impact_g"),
            "strong_impact_g": cfg.get("fall_strong_impact_g"),
            "tilt_change_deg": cfg.get("fall_tilt_change_deg"),
            "still_acc_tol_g": cfg.get("fall_still_acc_tol_g"),
            "still_gyro_dps": cfg.get("fall_still_gyro_dps"),
            "still_confirm_s": cfg.get("fall_still_confirm_s"),
            "sos_countdown_sec": cfg.get("fall_sos_countdown_s"),
        }
        for fk, fv in fall_overrides.items():
            if fv is not None:
                mpu_cfg[fk] = fv
        fall_ml_cfg = dict(self._edge_fusion_cfg.get("fall_ml", {}))
        self._fall_mode = str(cfg.get("fall_detect_mode") or fall_ml_cfg.get("mode", "hybrid")).lower()
        if self._fall_mode not in ("hybrid", "ml", "fsm"):
            self._fall_mode = "hybrid"
        axs_cfg = str(cfg.get("fall_ml_axis_path") or "").strip()
        if not axs_cfg and fall_ml_cfg.get("axis_path"):
            axs_cfg = str(EDGE_DEVICE_DIR / str(fall_ml_cfg["axis_path"]))
        if not axs_cfg:
            axs_cfg = str(EDGE_DEVICE_DIR / "modules" / "safety" / "models" / "mpu_axis.json")
        self._mpu_axis_path = axs_cfg
        mdl_cfg = str(cfg.get("fall_ml_model_path") or "").strip()
        if not mdl_cfg and fall_ml_cfg.get("model_path"):
            mdl_cfg = str(EDGE_DEVICE_DIR / str(fall_ml_cfg["model_path"]))
        scl_cfg = str(cfg.get("fall_ml_scaler_path") or "").strip()
        if not scl_cfg and fall_ml_cfg.get("scaler_path"):
            scl_cfg = str(EDGE_DEVICE_DIR / str(fall_ml_cfg["scaler_path"]))
        self._mpu_rot = None
        if load_rot is not None:
            r_mat, r_ok = load_rot(axs_cfg)
            if r_ok:
                self._mpu_rot = r_mat.tolist()
        self._mpu = (
            MPU6050Driver(
                i2c_bus=int(mpu_cfg.get("i2c_bus", 1)),
                address=int(mpu_cfg.get("address", 0x68)),
                int_pin=int(mpu_cfg.get("int_pin", 4)),
                sample_rate_hz=int(mpu_cfg.get("sample_rate_hz", 50)),
                alpha=float(mpu_cfg.get("alpha", 0.96)),
                calibrate_seconds=float(mpu_cfg.get("calibrate_seconds", 2.0)),
                allow_simulation=False,
                rot_matrix=self._mpu_rot,
            )
            if MPU6050Driver is not None
            else None
        )
        if self._mpu is not None:
            init_h = cfg.get("imu_box_height_m")
            if init_h is None:
                try:
                    ap = Path(self._mpu_axis_path)
                    if ap.exists():
                        init_h = json.loads(ap.read_text(encoding="utf-8")).get("box_height_m", 1.0)
                except Exception:
                    init_h = 1.0
            self._mpu.set_box_height(float(init_h if init_h is not None else 1.0))
            init_vs = cfg.get("imu_vert_sign")
            if init_vs is None:
                try:
                    ap = Path(self._mpu_axis_path)
                    if ap.exists():
                        init_vs = json.loads(ap.read_text(encoding="utf-8")).get("vert_sign", 1)
                except Exception:
                    init_vs = 1
            self._mpu.set_vert_sign(int(init_vs if init_vs is not None else 1))
        self._fall_detector = (
            FallDetector(
                mpu_cfg,
                on_state_change=self._on_fall_state_change,
                on_sos_triggered=self._on_sos_triggered,
                on_sos_cancelled=self._on_sos_cancelled,
            )
            if FallDetector is not None
            else None
        )
        # self._ens_fall = (
        #     EnsembleFallDetector(
        #         mdl_p=mdl_cfg,
        #         scl_p=scl_cfg,
        #         axs_p=axs_cfg,
        #         thr=float(cfg.get("fall_ml_threshold", fall_ml_cfg.get("threshold", 0.60))),
        #         hit_n=int(cfg.get("fall_ml_consec_hits", fall_ml_cfg.get("consec_hits", 2))),
        #         str_s=float(cfg.get("fall_ml_stride_s", fall_ml_cfg.get("stride_s", 0.50))),
        #         cld_s=float(fall_ml_cfg.get("cooldown_s", 10.0)),
        #         win_n=int(fall_ml_cfg.get("window_size", 128)),
        #         fs=float(mpu_cfg.get("sample_rate_hz", 50)),
        #         on_fl=self._on_ml_fall,
        #     )
        #     if EnsembleFallDetector is not None
        #     else None
        # )
        fall_onnx_dir = Path(cfg.get("fall_onnx_dir") or (Path(__file__).resolve().parents[1] / "fall_onnx"))
        self._ens_fall = OnnxFallAdapter(
            fall_onnx_dir,
            model_key="primary_model",
            thr=float(cfg.get("fall_ml_threshold", fall_ml_cfg.get("threshold", 0.50))),
            tilt_trigger_deg=float(cfg.get("fall_onnx_tilt_deg", 25.0)),
            cooldown_s=min(float(fall_ml_cfg.get("cooldown_s", 5.0)), 5.0),
            num_threads=1,
            on_fl=self._on_ml_fall,
        )

        self._sos_event: Optional[Dict[str, Any]] = None
        self._sos_latest_image_path: Optional[Path] = None
        self._last_sos_alarm_ts: float = 0.0
        self._last_sos_repeat_tts_ts: float = 0.0
        self._sos_silenced: bool = False
        self._sos_silence_seq: int = 0
        self._beep_proc: Optional[subprocess.Popen] = None
        self._last_countdown_spoken_s: int = -1
        self._low_height_since: Optional[float] = None
        # On-demand VLM Scene Description (Ollama qwen2.5vl:3b — OFF until toggled by user)
        self._vlm_lock = threading.RLock()
        self._vlm_active: bool = False
        self._vlm_running: bool = False
        self._vlm_cancel_event: threading.Event = threading.Event()
        self._vlm_thread: Optional[threading.Thread] = None
        self._vlm_last_text: str = ""
        self._vlm_last_error: str = ""
        self._vlm_last_latency_s: float = 0.0
        self._vlm_last_ts: float = 0.0
        self._vlm_last_fallback: bool = False
        self.vlm_button = GpioButtonManager(
            pin=int(cfg.get("vlm_button_pin", 12)),
            on_press=self._on_hw_button_press,
            debounce_ms=250,
            poll_rate_hz=40,
            events=self.events,
        )
        self._last_known_gps: Dict[str, Any] = {
            "lat": None,
            "lon": None,
            "fix": False,
        }
        if self._mpu is not None and self._fall_detector is not None:
            self._mpu.set_callback(self._on_imu_sample)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self.events.log("SYSTEM", "SYS", "Khởi động BlindNav Edge Backend (Raspberry Pi 4 / PC)...")

        cfg = self.config_store.get_all()
        # Load initial model safely
        self._load_initial_model(cfg)

        # Register ultrasonic emergency callback (<30ms)
        self.ultrasonic.set_emergency_callback(self._on_ultrasonic_emergency)

        # Start hardware modules safely (each degrades gracefully with warnings)
        self.camera.start()
        self.ultrasonic.start()
        self.gps.start()
        self._start_mpu()
        self.vlm_button.start()

        self._running = True
        self._thread = threading.Thread(target=self._loop, name="InferenceEngine", daemon=True)
        self._thread.start()
        self._beep_thread = threading.Thread(target=self._beep_loop, name="BeepTicker", daemon=True)
        self._beep_thread.start()
        self.events.log("SYSTEM", "INFO", "Pipeline AI & phần cứng đã sẵn sàng.")

    def _start_mpu(self) -> None:
        if self._mpu is None:
            self.events.set_warning(
                "hw.mpu6050",
                "IMU",
                "MPU6050_DRIVER_MISSING",
                "Lỗi: Thiếu driver MPU-6050.",
                severity="ERR",
                degraded_mode="",
            )
            return
        try:
            self._mpu.start()
            if self._mpu.available and not self._mpu.simulated:
                self.events.clear_warning("hw.mpu6050", resolved_msg=self._mpu.message)
            else:
                self.events.set_warning(
                    "hw.mpu6050",
                    "IMU",
                    "MPU6050_ERROR",
                    self._mpu.message or "Lỗi: Không kết nối được MPU-6050.",
                    severity="ERR",
                    degraded_mode="",
                )
        except Exception as exc:
            self.events.set_warning(
                "hw.mpu6050",
                "IMU",
                "MPU6050_ERROR",
                f"Lỗi khởi tạo MPU-6050: {exc}",
                severity="ERR",
                degraded_mode="",
            )

        if self._ens_fall is not None and self._fall_mode in ("hybrid", "ml"):
            if self._ens_fall.ok:
                self._ens_fall.start()
                self.events.clear_warning("ai.fall_ml", resolved_msg=self._ens_fall.msg)
            else:
                self.events.set_warning(
                    "ai.fall_ml",
                    "IMU",
                    "FALL_ML_UNAVAILABLE",
                    self._ens_fall.msg,
                    degraded_mode="fsm_fallback",
                )

    def _on_ml_fall(self, prob: float, info: Dict[str, Any]) -> None:
        if self._fall_detector is None:
            return
        if self._fall_mode not in ("hybrid", "ml"):
            return
        tilt_deg = float(info.get("delta_theta_deg", 0.0))
        impact_g = float(info.get("impact_g", 0.0))
        if self._fall_detector.trigger_ml_fall(prob, impact_g=impact_g, tilt_deg=tilt_deg):
            self.events.log(
                "IMU",
                "WARN",
                f"AI Fall ONNX phát hiện té ngã (p={prob:.3f}, impact={impact_g:.2f}g, tilt={tilt_deg:.1f}°)",
            )
    def _on_imu_sample(self, sample) -> None:
        use_ml = self._ens_fall is not None and self._ens_fall.ok and self._fall_mode in ("hybrid", "ml")
        if self._ens_fall is not None and self._fall_mode in ("hybrid", "ml"):
            self._ens_fall.push(sample.ax, sample.ay, sample.az, sample.gx, sample.gy, sample.gz)
        if self._fall_detector is None:
            return
        if self._fall_mode in ("fsm", "hybrid") or not use_ml:
            self._fall_detector.update(
                svm_g=sample.svm_g,
                gyro_mag_dps=sample.gyro_mag_dps,
                pitch_deg=sample.pitch_deg,
                roll_deg=sample.roll_deg,
                gz_dps=sample.gz,
            )
        elif self._fall_detector.state in (STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED):
            self._fall_detector.tick()

        # Low-height fall detection: ONLY trigger after a VERIFIED 3D free-fall drop + post-drop stillness!
        # Prevents false positives when walking/shaking the body-worn box (no barometer/absolute altitude sensor).
        if (
            self._mpu is not None
            and bool(self.config_store.get("fall_low_height_enabled", True))
            and self._fall_detector.state not in (STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED)
        ):
            low_thr = float(self.config_store.get("fall_low_height_m", 0.65))
            confirm_s = max(0.3, float(self.config_store.get("fall_low_height_confirm_s", 0.6)))
            st = self._mpu.get_status()
            est_h = float(st.get("est_height_m", st.get("box_height_m", 1.0)))
            dz_m = float(st.get("dz_m", 0.0))
            last_drop = float(st.get("last_drop_m", max(0.0, -dz_m)))
            height_src = str(st.get("height_source", "imu_rel"))
            free_fall_recent = bool(st.get("free_fall_recent", False))
            recent_peak_g = float(st.get("recent_peak_g", 1.0))
            tilt_abs = math.hypot(float(sample.pitch_deg), float(sample.roll_deg))

            # Must have genuine free-fall drop (>= 0.25m) AND post-fall stillness (NOT actively walking!)
            # plus either impact peak (>= 1.65g) or clear fallen orientation (>= 32 deg) or deep drop (>= 0.40m).
            is_still_now = (abs(float(sample.svm_g) - 1.0) < 0.32) and (float(sample.gyro_mag_dps) < 35.0)
            has_real_drop = (height_src == "free_fall+imu") and free_fall_recent and (last_drop >= 0.25)
            has_fall_evidence = (recent_peak_g >= 1.65) or (tilt_abs >= 32.0) or (last_drop >= 0.40)

            now_m = time.monotonic()
            if est_h < low_thr and has_real_drop and has_fall_evidence and is_still_now:
                if self._low_height_since is None:
                    self._low_height_since = now_m
                elif (now_m - self._low_height_since) >= confirm_s:
                    self._low_height_since = None
                    if self._fall_detector.trigger_low_height_fall(
                        est_h,
                        drop_m=last_drop,
                        impact_g=max(float(sample.svm_g), recent_peak_g),
                        tilt_deg=tilt_abs,
                        now=now_m,
                    ):
                        self.events.log(
                            "IMU",
                            "WARN",
                            f"Phát hiện té ngã do rơi xuống thấp: {est_h:.2f}m < {low_thr:.2f}m (Δh=-{last_drop:.2f}m, va chạm={recent_peak_g:.1f}g, nghiêng={tilt_abs:.0f}°).",
                        )
            else:
                self._low_height_since = None
        else:
            self._low_height_since = None

    def _on_hw_button_press(self) -> None:
        if self._fall_detector is not None and self._fall_detector.state in (STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED):
            if not self._sos_silenced:
                self.silence_fall_alarm(reason="gpio_button")
                return
        self.trigger_vlm_describe("toggle")

    def silence_fall_alarm(self, reason: str = "gpio_button") -> bool:
        """Stop fall warning speech/beep, clear active SOS popup, resume detection, and keep alert in history."""
        now = time.time()
        with self._state_lock:
            self._sos_event = None
            self._sos_silenced = True
            self._sos_silence_seq += 1
            self._last_sos_alarm_ts = now
            self._last_sos_repeat_tts_ts = now
        self._stop_all_speech()
        if self._fall_detector is not None:
            self._fall_detector.reset_for_resume(reason=reason)
        self.events.log("IMU", "INFO", f"Đã tắt cảnh báo té ngã trên hộp (reason={reason}), tiếp tục nhận diện vật cản và giữ nguyên lịch sử.")
        if reason == "gpio_button":
            self.speak_tts(
                "Đã tắt cảnh báo",
                priority="priority",
                auto=True,
                source="sos_resumed",
                interrupt_same=True,
            )
        return True

    def imu_set_zero(self, apply_to_ai: bool = False) -> Dict[str, Any]:
        if self._mpu is None:
            raise ValueError("Driver MPU-6050 chưa sẵn sàng.")
        res = self._mpu.set_zero(apply_to_ai=apply_to_ai)
        if apply_to_ai and res.get("rot_matrix") is not None:
            self._mpu_rot = res["rot_matrix"]
            if self._ens_fall is not None:
                self._ens_fall.set_rot(self._mpu_rot)
            self.events.log("IMU", "INFO", "Đã đặt Zero 3D và cập nhật nóng ma trận xoay 1 bước (Rodrigues) cho AI.")
        else:
            self.events.log("IMU", "INFO", "Đã đặt tư thế hiện tại làm Zero 3D (không ảnh hưởng trục AI té ngã).")
        return {"ok": True, **res, "imu": self._mpu.get_status()}

    def imu_reset_zero(self) -> Dict[str, Any]:
        if self._mpu is None:
            raise ValueError("Driver MPU-6050 chưa sẵn sàng.")
        res = self._mpu.reset_zero()
        self.events.log("IMU", "INFO", "Đã đặt lại góc gốc 3D về mặc định theo mpu_axis.json.")
        return {"ok": True, **res, "imu": self._mpu.get_status()}

    def imu_calibrate_axes(self, step: int, duration_s: float = 1.5) -> Dict[str, Any]:
        if self._mpu is None:
            raise ValueError("Driver MPU-6050 chưa sẵn sàng.")
        st = int(step)
        if st == 1:
            res = self._mpu.calibrate_axes_step1(duration_s=duration_s)
            self.events.log(
                "IMU",
                "INFO",
                f"Hiệu chuẩn trục Bước 1 OK: Up={res['dominant_up_axis']} ({res['alignment_pct']}%), |a|={res['acc_mag_g']}g, samples={res['samples']}",
            )
            return {"ok": True, **res, "imu": self._mpu.get_status()}
        if st == 2:
            res = self._mpu.calibrate_axes_step2(
                duration_s=duration_s,
                axis_json_path=self._mpu_axis_path,
                make_backup=True,
            )
            self._mpu_rot = res["rot_to_pbl5_y"]
            if self._ens_fall is not None:
                self._ens_fall.set_rot(self._mpu_rot)
            self.events.log(
                "IMU",
                "INFO",
                f"Hiệu chuẩn trục Bước 2 OK: Up={res['dominant_up_axis']}, Fwd={res['fwd_axis']}, det={res['det']} (đã cập nhật nóng AI & lưu mpu_axis.json).",
            )
            return {"ok": True, **res, "imu": self._mpu.get_status()}
        raise ValueError("Tham số step phải là 1 hoặc 2.")

    def imu_calibrate_direction(
        self,
        direction: str,
        height_m: Optional[float] = None,
        duration_s: float = 1.2,
    ) -> Dict[str, Any]:
        if self._mpu is None:
            raise ValueError("Driver MPU-6050 chưa sẵn sàng.")
        res = self._mpu.calibrate_direction(
            direction,
            height_m=height_m,
            duration_s=duration_s,
            axis_json_path=self._mpu_axis_path,
            make_backup=True,
        )
        d = res.get("direction")
        if height_m is not None and d in ("zero", "apply", "reset"):
            self.config_store.update({"imu_box_height_m": round(float(res.get("box_height_m", height_m)), 2)})
        if d == "reset":
            if load_rot is not None:
                r_mat, r_ok = load_rot(self._mpu_axis_path)
                if r_ok:
                    self._mpu_rot = r_mat.tolist()
                    self._mpu.set_rot_matrix(self._mpu_rot, reset_filter=True)
                    if self._ens_fall is not None:
                        self._ens_fall.set_rot(self._mpu_rot)
            self.events.log("IMU", "INFO", "Đã reset hướng trục & bộ lọc về cấu hình mpu_axis.json.")
        elif d == "apply":
            self._mpu_rot = res["rot_to_pbl5_y"]
            if self._ens_fall is not None:
                self._ens_fall.set_rot(self._mpu_rot)
            self.events.log(
                "IMU",
                "INFO",
                f"Đã lưu Set trục ({','.join(res.get('recorded_directions', []))}): Up={res.get('dominant_up_axis')}, Fwd={res.get('fwd_axis')}, det={res.get('det')}, h={res.get('box_height_m')}m.",
            )
        elif d == "zero":
            if res.get("rot_matrix") is not None:
                self._mpu_rot = res["rot_matrix"]
            self.events.log(
                "IMU",
                "INFO",
                f"Đã đặt Về 0 & khử nhiễu gyro (h={res.get('box_height_m')}m, samples={res.get('samples')}).",
            )
        else:
            if res.get("rot_matrix") is not None:
                self._mpu_rot = res["rot_matrix"]
            self.events.log(
                "IMU",
                "INFO",
                f"Đã ghi hướng '{d.upper()}' (nghiêng {res.get('tilt_deg', 0):.1f}° so với đứng yên, trục={res.get('dominant_axis')}).",
            )
        return {"ok": True, **res, "imu": self._mpu.get_status()}

    def imu_set_height(self, height_m: float) -> Dict[str, Any]:
        if self._mpu is None:
            raise ValueError("Driver MPU-6050 chưa sẵn sàng.")
        h = self._mpu.set_box_height(height_m)
        self.config_store.update({"imu_box_height_m": round(h, 2)})
        self.events.log("IMU", "INFO", f"Đã cập nhật chiều cao hộp gốc so với mặt đất: {h:.2f} m.")
        return {"ok": True, "box_height_m": round(h, 2), "imu": self._mpu.get_status()}

    def imu_flip_vertical(self, flip_ai_axis: bool = False) -> Dict[str, Any]:
        if self._mpu is None:
            raise ValueError("Driver MPU-6050 chưa sẵn sàng.")
        res = self._mpu.flip_vertical(
            flip_ai_axis=flip_ai_axis,
            axis_json_path=self._mpu_axis_path,
            make_backup=True,
        )
        self.config_store.update({"imu_vert_sign": int(res["vert_sign"])})
        if res.get("flip_ai_axis") and res.get("rot_matrix") is not None:
            self._mpu_rot = res["rot_matrix"]
            if self._ens_fall is not None:
                self._ens_fall.set_rot(self._mpu_rot)
            self.events.log(
                "IMU",
                "INFO",
                f"Đã đổi trục lên/xuống (vert_sign={res['vert_sign']:+d}) và lật 180° trục +Y cho AI té ngã (det={res['rot_det']}).",
            )
        else:
            self.events.log("IMU", "INFO", f"Đã đổi chiều lên/xuống 3D (vert_sign={res['vert_sign']:+d}).")
        return {"ok": True, **res, "imu": self._mpu.get_status()}

    def _on_fall_state_change(self, old_state: str, new_state: str, info: Dict[str, Any]) -> None:
        self.events.log("IMU", "WARN" if new_state != "NORMAL" else "INFO", f"Fall FSM: {old_state} -> {new_state}")
        if new_state == STATE_COUNTDOWN_SOS:
            secs = int(round(self._fall_detector.sos_countdown_s)) if self._fall_detector else 10
            self._last_countdown_spoken_s = secs
            src = info.get("trigger_source", "fsm")
            if src == "ml":
                self.speak_tts(f"Phát hiện té ngã! Bấm nút để hủy trong {secs} giây.", priority="emergency", auto=True)
            elif src == "low_height":
                low_cm = int(round(float(self.config_store.get("fall_low_height_m", 0.50)) * 100))
                self.speak_tts(
                    f"Phát hiện té ngã! Hộp rơi thấp dưới {low_cm} xăng ti mét. Bấm nút để hủy trong {secs} giây.",
                    priority="emergency",
                    auto=True,
                )
            else:
                self.speak_tts(f"Phát hiện té ngã! Bấm nút để hủy trong {secs} giây.", priority="emergency", auto=True)

    def _on_sos_cancelled(self, reason: str) -> None:
        with self._state_lock:
            self._sos_event = None
            self._sos_silenced = True
            self._sos_silence_seq += 1
            self._last_countdown_spoken_s = -1
        self._stop_all_speech()
        msg = "Đã hủy cảnh báo"
        self.events.log("IMU", "INFO", f"Đã hủy SOS té ngã (reason={reason}).")
        self.speak_tts(msg, priority="priority", auto=True)

    def _on_sos_triggered(self, info: Dict[str, Any]) -> None:
        # 1. Capture latest frame & save locally to logs/sos_events/sos_<timestamp>.jpg
        snapshot_path_str = ""
        try:
            SOS_EVENTS_DIR.mkdir(parents=True, exist_ok=True)
            ts_slug = time.strftime("%Y%m%d_%H%M%S")
            out_file = SOS_EVENTS_DIR / f"sos_{ts_slug}.jpg"
            raw_frame, _fid, _fts = self.camera.read_latest()
            if raw_frame is not None:
                h, w = raw_frame.shape[:2]
                if w > 640 or h > 480:
                    scale = min(640.0 / w, 480.0 / h)
                    raw_frame = cv2.resize(raw_frame, (max(1, int(w * scale)), max(1, int(h * scale))))
                ok, buf = cv2.imencode(".jpg", raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    out_file.write_bytes(buf.tobytes())
                    self._sos_latest_image_path = out_file
                    snapshot_path_str = "/api/sos/latest_image"
            else:
                jpg, _jid = self.get_latest_jpeg()
                if jpg:
                    out_file.write_bytes(jpg)
                    self._sos_latest_image_path = out_file
                    snapshot_path_str = "/api/sos/latest_image"
        except Exception as exc:
            self.events.log("IMU", "ERR", f"Không lưu được ảnh SOS: {exc}")

        # 2. Gather GPS (real fix or last known real fix; None if unavailable)
        gps_data = self.gps.get_data()
        if gps_data.get("has_fix") and gps_data.get("lat") is not None and gps_data.get("lng") is not None:
            lat: Optional[float] = float(gps_data["lat"])
            lon: Optional[float] = float(gps_data["lng"])
            fix = True
            self._last_known_gps = {"lat": lat, "lon": lon, "fix": True}
        else:
            lat = float(self._last_known_gps["lat"]) if self._last_known_gps.get("lat") is not None else None
            lon = float(self._last_known_gps["lon"]) if self._last_known_gps.get("lon") is not None else None
            fix = False

        # 3. Package exact Task 1 FALL_SOS JSON payload (always Vietnam UTC+7)
        vn_now = datetime.now(timezone(timedelta(hours=7)))
        iso_ts = vn_now.isoformat(timespec="seconds")
        alert_ts = vn_now.strftime("%H:%M:%S %d/%m/%Y")
        maps_url = f"https://maps.google.com/?q={lat:.6f},{lon:.6f}" if (lat is not None and lon is not None) else ""
        gps_log_txt = f"({lat:.5f},{lon:.5f})" if (lat is not None and lon is not None) else "(không có GPS)"
        sos_payload: Dict[str, Any] = {
            "event": "FALL_SOS",
            "timestamp": iso_ts,
            "gps": {
                "lat": round(lat, 6) if lat is not None else None,
                "lon": round(lon, 6) if lon is not None else None,
                "fix": fix,
                "maps_url": maps_url,
            },
            "imu": {
                "impact_g": float(info.get("impact_g", 0.0)),
                "tilt_change_deg": float(info.get("tilt_change_deg", 0.0)),
            },
            "snapshot_path": snapshot_path_str or "/api/sos/latest_image",
        }
        now_ts = time.time()
        with self._state_lock:
            self._sos_event = sos_payload
            self._sos_acked = False
            self._sos_acked_by = ""
            self._sos_acked_ts = 0.0
            self._sos_silenced = False
            self._last_sos_alarm_ts = now_ts
            self._last_sos_repeat_tts_ts = now_ts
        try:
            SOS_EVENTS_DIR.mkdir(parents=True, exist_ok=True)
            fall_prob = float(info.get("ml_prob", info.get("probability", 1.0 if info.get("source") == "manual" else 0.0)))
            hist_rec = {
                "id": f"fall_{int(now_ts * 1000)}",
                "at": iso_ts,
                "place_name": "",
                "lat": round(lat, 6) if lat is not None else None,
                "lng": round(lon, 6) if lon is not None else None,
                "probability": round(fall_prob, 3),
                "acked": False,
                "snapshot_path": snapshot_path_str or "/api/sos/latest_image",
            }
            with (SOS_EVENTS_DIR / "fall_history.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(hist_rec, ensure_ascii=False) + "\n")
        except Exception as exc:
            self.events.log("IMU", "WARN", f"Không ghi được lịch sử té ngã: {exc}")

        with self._state_lock:
            self._alert_seq += 1
            self._alerts.appendleft({
                "id": self._alert_seq,
                "ts": alert_ts,
                "class_name": "FALL_SOS",
                "confidence": 1.0,
                "distance_m": None,
                "lane": "system",
                "risk_score": 1.0,
                "source": "mpu6050",
                "level": "dng",
                "message": f"Phát hiện té ngã (SOS)! GPS={gps_log_txt} impact={sos_payload['imu']['impact_g']}g",
                "snapshot": snapshot_path_str,
                "acked": False,
            })
            self._unacked_alerts += 1

        self.events.log(
            "IMU",
            "ERR",
            f"FALL_SOS KÍCH HOẠT! GPS={gps_log_txt} fix={fix} impact={sos_payload['imu']['impact_g']}g tilt={sos_payload['imu']['tilt_change_deg']}°",
            code="FALL_SOS",
        )
        if not self._sos_silenced:
            self.speak_tts("Phát hiện té ngã! Đã gửi cảnh báo cho người thân.", priority="emergency", auto=True)
            self._play_local_beep()

    def get_sos_status(self) -> Dict[str, Any]:
        fall_st = self._fall_detector.get_status() if self._fall_detector is not None else {"state": "NORMAL", "sos_active": False, "is_countdown": False, "countdown_remaining_s": 0.0}
        with self._state_lock:
            ev = dict(self._sos_event) if self._sos_event is not None else None
            acked = self._sos_acked
            acked_by = self._sos_acked_by
            acked_ts = self._sos_acked_ts
            silenced = self._sos_silenced
            silence_seq = self._sos_silence_seq
        return {
            **fall_st,
            "sos_active": bool(fall_st.get("sos_active") or ev is not None),
            "mode": self._fall_mode,
            "ml_fall": self._ens_fall.get_status() if self._ens_fall is not None else {"available": False, "running": False, "last_prob": 0.0},
            "sos_event": ev,
            "acked": acked,
            "acked_by": acked_by,
            "acked_ts": acked_ts,
            "silenced": silenced,
            "silence_seq": silence_seq,
            "has_snapshot": self._sos_latest_image_path is not None and self._sos_latest_image_path.exists(),
        }

    def acknowledge_sos(self, caregiver_name: str = "Người thân") -> Dict[str, Any]:
        """Priority 1 flow: caregiver confirms SOS receipt -> stop repeat alarm and speak Class B confirmation."""
        now = time.time()
        name = (caregiver_name or "Người thân").strip()[:60]
        with self._state_lock:
            self._sos_acked = True
            self._sos_acked_by = name
            self._sos_acked_ts = now
            self._sos_silenced = True
            self._sos_silence_seq += 1
            if self._sos_event is not None:
                self._sos_event["acked"] = True
                self._sos_event["acked_by"] = name
                self._sos_event["acked_ts"] = now
        self._stop_all_speech()
        self.events.log("IMU", "INFO", f"Người thân ({name}) đã nhận tín hiệu SOS.")
        tts_res = self.speak_tts(
            "Người thân đã nhận được tín hiệu",
            priority="sos_ack",
            auto=False,
            source="caregiver_sos_ack",
        )
        return {"ok": True, "tts": tts_res, **self.get_sos_status()}

    def send_caregiver_message(self, text: str, sender: str = "Người thân", mode: str = "text") -> Dict[str, Any]:
        """Priority 3 flow: caregiver text/mic message -> Class B (preempts guidance/VLM)."""
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "error": "Nội dung tin nhắn trống."}
        sender_clean = (sender or "Người thân").strip()[:60]
        mode_clean = "voice" if str(mode).lower() == "voice" else "text"
        payload = {
            "text": clean,
            "sender": sender_clean,
            "mode": mode_clean,
            "ts": time.time(),
        }
        with self._state_lock:
            self._last_caregiver_msg = payload
        self.events.log("CAREGIVER", "INFO", f"[{mode_clean.upper()}] {sender_clean}: \"{clean}\"")
        tts_res = self.speak_tts(
            clean,
            priority="caregiver",
            auto=False,
            source=f"caregiver_{mode_clean}",
            interrupt_same=True,
        )
        return {"ok": True, "message": payload, "tts": tts_res}

    def play_caregiver_audio(
        self,
        audio_bytes: bytes,
        sender: str = "Người thân",
        content_type: str = "audio/wav",
    ) -> Dict[str, Any]:
        """Play live Push-to-Talk caregiver audio directly on Pi speaker at Class B priority."""
        if not audio_bytes:
            return {"ok": False, "error": "Dữ liệu âm thanh trống."}
        if len(audio_bytes) > 5 * 1024 * 1024:
            return {"ok": False, "error": "Đoạn ghi âm vượt quá giới hạn 5 MB."}
        if not self._aplay_bin:
            return {"ok": False, "error": "Thiếu trình phát loa aplay/afplay trên thiết bị."}

        ptt_dir = Path(tempfile.gettempdir()) / "blindnav_ptt"
        ptt_dir.mkdir(parents=True, exist_ok=True)
        raw_path: Optional[Path] = None
        wav_path: Optional[Path] = None
        try:
            is_wav = len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"
            if is_wav:
                wav_path = ptt_dir / f"ptt_{uuid.uuid4().hex}.wav"
                wav_path.write_bytes(audio_bytes)
                with wave.open(str(wav_path), "rb") as reader:
                    params = reader.getparams()
                    if params.sampwidth != 2 or params.comptype != "NONE":
                        raise ValueError("Định dạng WAV cần là PCM 16-bit.")
                    dur_s = params.nframes / float(params.framerate or 16000)
            else:
                ffmpeg_bin = shutil.which("ffmpeg")
                if not ffmpeg_bin:
                    return {"ok": False, "error": "Định dạng âm thanh không phải WAV và thiếu ffmpeg trên Pi."}
                ext = ".webm" if "webm" in (content_type or "").lower() else (".ogg" if "ogg" in (content_type or "").lower() else ".bin")
                raw_path = ptt_dir / f"raw_{uuid.uuid4().hex}{ext}"
                raw_path.write_bytes(audio_bytes)
                wav_path = ptt_dir / f"ptt_{uuid.uuid4().hex}.wav"
                proc = subprocess.run(
                    [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_path), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(wav_path)],
                    timeout=15,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                if proc.returncode != 0 or not wav_path.is_file():
                    return {"ok": False, "error": "Không giải mã được âm thanh gửi lên."}
                with wave.open(str(wav_path), "rb") as reader:
                    params = reader.getparams()
                    dur_s = params.nframes / float(params.framerate or 16000)
        except Exception as exc:
            if wav_path is not None:
                wav_path.unlink(missing_ok=True)
            return {"ok": False, "error": f"Âm thanh không hợp lệ: {exc}"}
        finally:
            if raw_path is not None:
                raw_path.unlink(missing_ok=True)

        if dur_s < 0.15:
            wav_path.unlink(missing_ok=True)
            return {"ok": False, "error": "Đoạn ghi âm quá ngắn."}
        if dur_s > 60.0:
            wav_path.unlink(missing_ok=True)
            return {"ok": False, "error": "Đoạn ghi âm tối đa 60 giây."}

        sender_clean = (sender or "Người thân").strip()[:60]
        label = f"Tin nhắn thoại ({dur_s:.1f}s)"
        decision, _arb_req, _arb_gen = self._audio_arbiter.submit(
            label,
            "caregiver",
            source="caregiver_ptt",
            tag="caregiver_ptt",
            auto=False,
            interrupt_same=True,
        )
        if not decision.accepted:
            wav_path.unlink(missing_ok=True)
            self.events.log("CAREGIVER", "INFO", f"Bỏ qua PTT ({decision.reason}).")
            return {"ok": False, "error": "Đang có cảnh báo khẩn cấp, không thể phát thoại lúc này."}

        payload = {"text": label, "sender": sender_clean, "mode": "voice", "ts": time.time()}
        with self._state_lock:
            self._last_caregiver_msg = payload
            self._last_tts_id += 1
            self._last_tts_text = f"{label} từ {sender_clean}"
            self._last_tts_ts = payload["ts"]
            self._last_tts_priority = "caregiver"

        token = f"__PTT_WAV__:{uuid.uuid4().hex}"
        rank = self._speech_priority_rank("caregiver")
        should_preempt = False
        stale_paths: List[Path] = []
        with self._tts_state_lock:
            self._ptt_wavs[token] = wav_path
            if self._tts_job_lock.acquire(blocking=False):
                self._tts_generation += 1
                gen = self._tts_generation
                self._tts_current_rank = rank
                self._tts_pending = None
                self._tts_thread = threading.Thread(
                    target=self._tts_worker,
                    args=(token, "vi", "caregiver", rank, False, time.monotonic(), gen),
                    name="TtsPtt",
                    daemon=True,
                )
                self._tts_thread.start()
            else:
                if self._tts_pending is not None and self._tts_pending[0].startswith("__PTT_WAV__:"):
                    old = self._ptt_wavs.pop(self._tts_pending[0], None)
                    if old is not None:
                        stale_paths.append(old)
                self._tts_generation += 1
                gen = self._tts_generation
                self._tts_pending = (token, "vi", "caregiver", rank, False, time.monotonic(), gen)
                if rank >= self._tts_current_rank:
                    should_preempt = True
        for p in stale_paths:
            p.unlink(missing_ok=True)
        if should_preempt:
            self._preempt_speech()
        self._last_tts_hw_played = True
        self.events.log("CAREGIVER", "INFO", f"[PTT] {sender_clean}: {dur_s:.1f}s")
        return {"ok": True, "message": payload, "duration_s": round(dur_s, 2), "hardware_played": True}

    def cancel_sos(self, reason: str = "manual_dashboard") -> Dict[str, Any]:
        cancelled = self._fall_detector.cancel(reason=reason) if self._fall_detector is not None else False
        if not cancelled:
            with self._state_lock:
                had_ev = self._sos_event is not None
                self._sos_event = None
                self._sos_silenced = True
                self._sos_silence_seq += 1
            if had_ev:
                self._stop_all_speech()
                cancelled = True
        return {"ok": True, "cancelled": cancelled, **self.get_sos_status()}

    def simulate_sos(self, action: str) -> Dict[str, Any]:
        if self._fall_detector is None:
            return {"ok": False, "error": "FallDetector chưa sẵn sàng."}
        act = (action or "fall").lower()
        if act == "fall":
            self._fall_detector.trigger_simulated_fall()
        else:
            raise ValueError(f"Hành động mô phỏng SOS không hợp lệ: {action}")
        return {"ok": True, "action": act, **self.get_sos_status()}

    def get_vlm_status(self) -> Dict[str, Any]:
        with self._vlm_lock:
            return {
                "active": self._vlm_active,
                "running": self._vlm_running,
                "busy": bool(is_vlm_busy()) or self._vlm_running,
                "model": str(self.config_store.get("vlm_model", "qwen2.5vl:3b")),
                "url": str(self.config_store.get("vlm_url", "http://127.0.0.1:11434")),
                "max_size": int(self.config_store.get("vlm_max_size", 416)),
                "last_text": self._vlm_last_text,
                "last_error": self._vlm_last_error,
                "last_latency_s": self._vlm_last_latency_s,
                "last_ts": self._vlm_last_ts,
                "last_fallback": self._vlm_last_fallback,
                "button_pin": self.vlm_button.pin,
                "button_available": self.vlm_button.available,
                "provider": str(self.config_store.get("vlm_provider", "openrouter")),
                "openrouter_key_set": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
            }

    def _build_vlm_offline_fallback(self) -> str:
        with self._state_lock:
            obs = list(self._obstacles)
        if obs:
            top = obs[0]
            lbl = _vi_label(top.get("class_name", "vật cản"))
            l_vi = _lane_vi(top.get("lane", "center"))
            return f"Mất kết nối mô tả. Có {lbl.lower()} {l_vi}."
        return "Không kết nối được server mô tả."

    def trigger_vlm_describe(self, action: str = "describe") -> Dict[str, Any]:
        """
        Điều khiển VLM bất đồng bộ (không bao giờ chặn vòng lặp YOLO / HC-SR04):
        - action="toggle": đang tắt -> bật & mô tả ngay; đang chạy -> hủy & tắt ngay.
        - action="stop": hủy yêu cầu hiện tại & tắt VLM.
        - action="start"/"describe": bật & mô tả 1 lượt bằng qwen2.5vl:3b.
        """
        act = (action or "describe").strip().lower()
        with self._vlm_lock:
            if act == "stop" or (act == "toggle" and (self._vlm_active or self._vlm_running)):
                self._vlm_active = False
                self._vlm_running = False
                self._vlm_cancel_event.set()
                self.events.log("VLM", "INFO", "Đã tắt VLM mô tả cảnh.")
                return {"ok": True, "action": "stopped", "message": "Đã tắt VLM.", "vlm": self.get_vlm_status()}

            if self._vlm_running:
                return {
                    "ok": True,
                    "action": "busy",
                    "message": "VLM đang phân tích ảnh trước đó.",
                    "vlm": self.get_vlm_status(),
                }

            if vlm_describe_scene is None:
                self._vlm_last_error = "Chưa nạp được module vision_cloud_runner."
                return {"ok": False, "action": "error", "message": self._vlm_last_error, "vlm": self.get_vlm_status()}

            if self.camera.active_mode == "error":
                self._vlm_last_error = f"Camera đang lỗi ({self.camera.last_error or 'chưa kết nối'})."
                return {"ok": False, "action": "camera_error", "message": self._vlm_last_error, "vlm": self.get_vlm_status()}

            frame, _fid, _fts = self.camera.read_latest()
            if frame is None or getattr(frame, "size", 0) == 0:
                self._vlm_last_error = "Chưa có khung hình camera để mô tả."
                return {"ok": False, "action": "no_frame", "message": self._vlm_last_error, "vlm": self.get_vlm_status()}

            frame_copy = frame.copy()
            cancel_ev = threading.Event()
            self._vlm_cancel_event = cancel_ev
            self._vlm_active = True
            self._vlm_running = True
            self._vlm_last_error = ""
            self._vlm_last_fallback = False

            cfg_vlm_url = str(self.config_store.get("vlm_url", "http://127.0.0.1:11434"))
            cfg_vlm_model = str(self.config_store.get("vlm_model", "qwen2.5vl:3b"))
            cfg_vlm_size = max(384, min(448, int(self.config_store.get("vlm_max_size", 416))))
            cfg_vlm_timeout = float(self.config_store.get("vlm_timeout_s", 12.0))
            cfg_vlm_keep = str(self.config_store.get("vlm_keep_alive", "30m"))
            cfg_vlm_provider = str(self.config_store.get("vlm_provider", "openrouter"))

        def _worker() -> None:
            try:
                res = vlm_describe_scene(
                    frame_copy,
                    provider=cfg_vlm_provider,
                    base_url=cfg_vlm_url,
                    model=cfg_vlm_model,
                    max_size=cfg_vlm_size,
                    timeout_s=cfg_vlm_timeout,
                    keep_alive=cfg_vlm_keep,
                    cancel_event=cancel_ev,
                )
                with self._vlm_lock:
                    if cancel_ev.is_set() or not self._vlm_active:
                        return
                    self._vlm_last_latency_s = float(res.get("latency_s", 0.0))
                    self._vlm_last_ts = time.time()
                    if res.get("ok") and res.get("text"):
                        desc = str(res["text"])
                        self._vlm_last_text = desc
                        self._vlm_last_error = ""
                        self._vlm_last_fallback = False
                        speak_txt = desc
                    elif res.get("busy") or res.get("cancelled"):
                        return
                    else:
                        err = str(res.get("error") or "Lỗi VLM")
                        self._vlm_last_error = err
                        self._vlm_last_fallback = True
                        speak_txt = self._build_vlm_offline_fallback()
                        self._vlm_last_text = speak_txt

                if res.get("ok"):
                    self.events.log("VLM", "INFO", f"Mô tả ({self._vlm_last_latency_s:.2f}s): \"{speak_txt}\"")
                else:
                    self.events.log("VLM", "WARN", f"VLM fallback ({self._vlm_last_error}): \"{speak_txt}\"")
                if bool(self.config_store.get("tts_enabled", True)) and not cancel_ev.is_set():
                    self.speak_tts(speak_txt, priority="vlm", auto=True, source="vlm_result", ttl_s=12.0)
            finally:
                with self._vlm_lock:
                    if self._vlm_cancel_event is cancel_ev:
                        self._vlm_running = False
                        self._vlm_active = False

        t = threading.Thread(target=_worker, name="VlmWorker", daemon=True)
        with self._vlm_lock:
            self._vlm_thread = t
        t.start()
        # Instant tactile/audio confirmation so the user hears feedback immediately on press
        if bool(self.config_store.get("tts_enabled", True)):
            self.speak_tts("Đang quan sát xung quanh", priority="vlm", auto=False, source="vlm_ack")
        self.events.log("VLM", "INFO", f"Đã bật VLM ({cfg_vlm_model} @ {cfg_vlm_url}) — đang phân tích...")
        return {"ok": True, "action": "started", "message": "Đang mô tả cảnh bằng VLM...", "vlm": self.get_vlm_status()}

    def get_sos_latest_image_path(self) -> Optional[Path]:
        if self._sos_latest_image_path and self._sos_latest_image_path.exists():
            return self._sos_latest_image_path
        return None

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._preempt_speech()
        if self._tts_thread and self._tts_thread.is_alive():
            self._tts_thread.join(timeout=0.8)
        self.camera.stop()
        self.ultrasonic.stop()
        self.gps.stop()
        if self._mpu is not None:
            self._mpu.stop()
        if self._ens_fall is not None:
            self._ens_fall.stop()
        self.vlm_button.stop()
        self.events.log("SYSTEM", "SYS", "Đã dừng BlindNav Edge Backend an toàn.")

    def _load_initial_model(self, cfg: Dict[str, Any]) -> None:
        spec = self.registry.pick_default(cfg.get("model_id", ""))
        if spec is None:
            self.events.set_warning(
                "ai.model",
                "AI_YOLO",
                "NO_MODEL_AVAILABLE",
                "Không có runtime/model khả dụng (cài onnxruntime hoặc ncnn). Backend vẫn chạy ở chế độ không nhận diện.",
                severity="ERR",
                degraded_mode="no_detector",
            )
            return
        try:
            self._switch_model_internal(spec, cfg["conf_threshold"], cfg["nms_threshold"], cfg["num_threads"])
            self.config_store.update({"model_id": spec.id})
        except Exception as exc:
            self.events.set_warning(
                "ai.model",
                "AI_YOLO",
                "MODEL_INIT_ERROR",
                f"Không nạp được model mặc định '{spec.name}': {exc}. Vẫn tiếp tục chạy.",
                severity="ERR",
                degraded_mode="no_detector",
            )

    def set_distance_mode(self, mode: str) -> Dict[str, Any]:
        if mode not in ("ultrasonic_only", "camera_only", "auto_fusion"):
            raise ValueError(f"Chế độ đo khoảng cách không hợp lệ: {mode}")
        with self._state_lock:
            self._distance_mode = mode
            self._cam_emg_streak = 0
            self._track_dist_ema.clear()
        self.config_store.update({"distance_mode": mode})
        labels = {
            "ultrasonic_only": "Chỉ Siêu âm HC-SR04 (ổn định, chống cảnh báo giả)",
            "camera_only": "Chỉ Camera AI (ước lượng có lọc EMA)",
            "auto_fusion": "Kết hợp tự động (ưu tiên Siêu âm + giữ mẫu 0.8s + chống nhiễu)",
        }
        self.events.log("SYSTEM", "INFO", f"Đã đổi chế độ đo khoảng cách: {labels[mode]}")
        return {"distance_mode": mode, "label": labels[mode]}

    def _on_ultrasonic_emergency(self, distance_m: float) -> None:
        # Ignore ultrasonic interrupts when user explicitly chose camera_only mode
        if self._distance_mode == "camera_only":
            return
        with self._state_lock:
            self._emergency = True
            self._ultrasonic_emergency_active = True
            self._last_emg_dist_m = float(distance_m)
            self._emergency_reason = f"Cảnh báo siêu âm tức thời: vật cản {distance_m:.2f} m"
        self._interrupt_non_emergency_speech()

    # ------------------------------------------------------------------
    # Hot-swap Model & Tracker
    # ------------------------------------------------------------------
    def _switch_model_internal(
        self,
        spec: ModelSpec,
        conf_thresh: float,
        nms_thresh: float,
        num_threads: int,
    ) -> Dict[str, Any]:
        cfg_now = self.config_store.get_all()
        pcc = cfg_now.get("per_class_conf") if bool(cfg_now.get("per_class_conf_enabled", True)) else None
        new_det = build_detector(
            spec,
            conf_thresh=conf_thresh,
            nms_thresh=nms_thresh,
            num_threads=num_threads,
            per_class_conf=pcc,
        )
        # Warm-up dummy frame to verify shapes/runtime BEFORE swapping live detector
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        new_det.detect(dummy)

        with self._model_lock:
            old = self._detector
            self._detector = new_det
            self._active_model_spec = spec
            self._consecutive_inf_errors = 0
        try:
            old.close()
        except Exception:
            pass

        with self._tracker_lock:
            self.tracker.reset()

        self.events.clear_warning("ai.model")
        self.events.log("AI_YOLO", "INFO", f"Đã nạp model: {spec.name} (runtime={spec.runtime}, imgsz={spec.imgsz})")
        return self.get_active_model_info()

    def select_model(
        self,
        model_id: str,
        *,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        self.registry.refresh()
        spec = self.registry.get(model_id)
        if spec is None:
            raise ModelLoadError(f"Không tìm thấy model_id='{model_id}' trong registry.", code="MODEL_NOT_FOUND")
        if not spec.available:
            raise ModelLoadError(
                f"Model '{spec.name}' yêu cầu runtime '{spec.runtime}' nhưng chưa được cài đặt trên máy này.",
                code="RUNTIME_MISSING",
            )

        cfg = self.config_store.get_all()
        conf = float(conf_threshold) if conf_threshold is not None else float(cfg["conf_threshold"])
        nms = float(nms_threshold) if nms_threshold is not None else float(cfg["nms_threshold"])
        conf = max(0.05, min(0.95, conf))
        nms = max(0.10, min(0.95, nms))

        try:
            info = self._switch_model_internal(spec, conf, nms, int(cfg["num_threads"]))
        except EdgeAppError:
            self.events.log("AI_YOLO", "ERR", f"Đổi sang model '{spec.name}' thất bại — giữ nguyên model cũ.")
            raise
        except Exception as exc:
            self.events.log("AI_YOLO", "ERR", f"Lỗi nạp model '{spec.name}': {exc} — giữ nguyên model cũ.")
            raise ModelLoadError(f"Không thể nạp model '{spec.name}'", detail=str(exc)) from exc

        self.config_store.update({
            "model_id": spec.id,
            "conf_threshold": conf,
            "nms_threshold": nms,
        })
        return info

    def select_tracker(
        self,
        tracker_id: str,
        *,
        max_age: Optional[int] = None,
        min_hits: Optional[int] = None,
        iou_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._tracker_lock:
            try:
                info = self.tracker.switch(
                    tracker_id,
                    max_age=max_age,
                    min_hits=min_hits,
                    iou_threshold=iou_threshold,
                )
            except Exception as exc:
                self.events.log("TRACKER", "ERR", f"Đổi sang tracker '{tracker_id}' thất bại: {exc}")
                raise TrackerError(str(exc)) from exc

        self.config_store.update({
            "tracker_id": info["id"],
            "tracker_max_age": info["max_age"],
            "tracker_min_hits": info["min_hits"],
            "tracker_iou_threshold": info["iou_threshold"],
        })
        self.events.log("TRACKER", "INFO", f"Đã chuyển thuật toán tracking: {info['name']}")
        return info

    def get_active_model_info(self) -> Dict[str, Any]:
        with self._model_lock:
            det = self._detector
            spec = self._active_model_spec
            if spec is None:
                return {
                    "id": "none",
                    "name": "Chưa nạp model",
                    "runtime": "none",
                    "precision": "-",
                    "dataset": "-",
                    "imgsz": 0,
                    "conf_threshold": self.config_store.get("conf_threshold", 0.30),
                    "nms_threshold": self.config_store.get("nms_threshold", 0.45),
                    "last_inference_ms": 0.0,
                    "loaded": False,
                }
            data = spec.to_public_dict()
            data.update({
                "conf_threshold": det.conf_thresh,
                "nms_threshold": det.nms_thresh,
                "last_inference_ms": det.last_inference_ms,
                "loaded": True,
            })
            return data

    # ------------------------------------------------------------------
    # Hardware Actions / Simulation / TTS
    # ------------------------------------------------------------------
    def reconnect_hardware(self) -> Dict[str, Any]:
        self.events.log("SYSTEM", "INFO", "Đang thử kết nối lại toàn bộ phần cứng (Camera, HC-SR04, GPS, MPU-6050)...")
        cam = self.camera.reconnect()
        us = self.ultrasonic.reconnect()
        gps = self.gps.reconnect()
        self._start_mpu()
        btn_st = self.vlm_button.reconnect()
        mpu_st = self._mpu.get_status() if self._mpu is not None else {"name": "IMU MPU-6050", "status": "error", "available": False, "simulated": False, "message": "Chưa có driver MPU-6050."}
        return {"camera": cam, "ultrasonic": us, "gps": gps, "mpu6050": mpu_st, "vlm_button": btn_st, "warnings": self.events.get_warnings()}

    def set_scenario(self, scenario: str, distance_m: Optional[float] = None) -> Dict[str, Any]:
        scn = (scenario or "normal").lower()
        self._active_scenario = scn
        if distance_m is not None:
            self.ultrasonic.set_simulated_distance(distance_m)
            self._active_scenario = "custom"
            self.events.log("HC-SR04", "INFO", f"Đặt khoảng cách siêu âm mô phỏng: {distance_m:.2f} m")
            return {"scenario": self._active_scenario, "distance_m": distance_m}

        if scn == "real":
            self.ultrasonic.clear_simulation()
            self.gps.clear_simulated_override()
            if self.camera.requested_mode == "video":
                self.camera.set_source("camera")
            self.events.log("SYSTEM", "INFO", "Đã thoát mô phỏng, quay về dữ liệu phần cứng thật.")
        elif scn == "normal":
            self.ultrasonic.set_simulated_distance(2.35)
            self.gps.clear_simulated_override()
            self.events.log("SYSTEM", "INFO", "Mô phỏng kịch bản: Bình thường (2.35 m)")
        elif scn == "emergency":
            self.ultrasonic.set_simulated_distance(0.62)
            self.events.log("HC-SR04", "WARN", "Mô phỏng kịch bản: Vật cản nguy hiểm 0.62 m")
        elif scn == "invisible":
            self.ultrasonic.set_simulated_distance(0.78)
            self.events.log("HC-SR04", "WARN", "Mô phỏng kịch bản: Vật cản vô hình/kính 0.78 m")
        else:
            raise ValueError(f"Kịch bản không hợp lệ: {scenario}")
        return {"scenario": scn}

    @staticmethod
    def _speech_priority_rank(priority: str) -> int:
        key = str(priority or "").strip().lower()
        if key in ("emergency", "sos", "stop", "class_a"):
            return int(AudioClass.A_EMERGENCY)
        if key in ("priority", "caregiver", "sos_ack", "class_b"):
            return int(AudioClass.B_IMPORTANT)
        return int(AudioClass.C_SUPPORT)

    def _interrupt_non_emergency_speech(self) -> None:
        should_preempt = False
        with self._tts_state_lock:
            if self._tts_pending is not None and self._tts_pending[3] < 3:
                self._tts_pending = None
            if self._tts_current_rank < 3:
                self._tts_generation += 1
                should_preempt = self._tts_current_rank > 0
        if should_preempt:
            self._preempt_speech()

    def _stop_all_speech(self) -> None:
        with self._tts_state_lock:
            self._tts_pending = None
            self._tts_generation += 1
        self._preempt_speech()
        bp = self._beep_proc
        if bp is not None and bp.poll() is None:
            try:
                bp.terminate()
            except Exception:
                pass
        self._beep_proc = None

    def _preempt_speech(self) -> None:
        with self._tts_proc_lock:
            if self._tts_proc is not None and self._tts_proc.poll() is None:
                try:
                    self._tts_proc.terminate()
                except Exception:
                    pass
                self._tts_proc = None

    def _beep_loop(self) -> None:
        while self._running:
            if not self._ultrasonic_emergency_active or self._distance_mode == "camera_only":
                time.sleep(0.08)
                continue
            fall_state_now = self._fall_detector.state if self._fall_detector is not None else "NORMAL"
            if (fall_state_now in (STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED)) and not self._sos_silenced:
                time.sleep(0.08)
                continue
            if not bool(self.config_store.get("tts_enabled", True)):
                time.sleep(0.10)
                continue
            emg_max = float(self.config_store.get("emergency_distance_m", 1.0))
            d_now = self._last_emg_dist_m
            emg_act = self._audio_arbiter.update_emergency_zone(True, d_now, max_dist_m=emg_max)
            self._audio_mode = "emergency"
            self._beep_interval_s = emg_act["beep_interval_s"]
            if emg_act["speak_stop"]:
                self._interrupt_non_emergency_speech()
                self.speak_tts("Dừng lại", priority="stop", auto=True, source="emergency_stop")
            elif emg_act["play_beep"]:
                self._last_beep_ts = time.time()
                self._play_local_beep()
            time.sleep(0.03)

    def _play_local_beep(self) -> None:
        # Mutual exclusion via AudioArbitrator: never overlap beep with active TTS speech.
        if not self._audio_arbiter.can_play_beep():
            return
        if self._beep_proc is not None and self._beep_proc.poll() is None:
            return
        if not os.path.exists(BEEP_WAV_PATH):
            return
        player = shutil.which("aplay") or shutil.which("afplay")
        if not player:
            return
        volume = int(self.config_store.get("speaker_volume", 100))
        if volume <= 0:
            return
        try:
            path = str(playback_wav(Path(BEEP_WAV_PATH), volume, normalize=False))
        except (OSError, ValueError, wave.Error):
            return
        cmd = [player, "-q", path] if player.endswith("aplay") else [player, "-q", "1", path]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._beep_proc = proc
            threading.Thread(target=proc.wait, daemon=True).start()
        except Exception:
            self._beep_proc = None

    def _resolve_cache_wav(self, text: str) -> Optional[Path]:
        if not bool(self.config_store.get("tts_use_wav_cache", True)):
            return None
        if resolve_audio_cache_path is not None:
            return resolve_audio_cache_path(text)
        return None

    def _tts_worker(
        self,
        text: str,
        lang: str,
        priority: str,
        rank: int,
        is_auto: bool,
        started_at: float,
        generation: int,
    ) -> None:
        """
        Speak one accepted request immediately in a background thread (single-slot preemption, no queue):
        1. Pre-generated natural WAV cache (`audio_cache/vi/*.wav`, HoaiMyNeural)
        2. Lazy MD5 neural cache (Piper offline / Google gTTS / edge-tts)
        3. Emergency fallback to `urgent_stop.wav` if a P0 phrase misses cache offline (avoids robotic voice)
        4. Last resort: `espeak-ng -v vi+f3`
        """
        job: Optional[Tuple[str, str, str, int, bool, float, int]] = (
            text, lang, priority, rank, is_auto, started_at, generation
        )
        try:
            while job is not None:
                cur_text, cur_lang, cur_priority, cur_rank, cur_auto, cur_started, cur_gen = job
                is_priority = cur_rank >= 2 or cur_priority == "vlm"
                try:
                    volume = max(0, min(100, int(self.config_store.get("speaker_volume", 100))))
                    if volume == 0:
                        continue
                    if self._ultrasonic_emergency_active and cur_rank < 3:
                        continue
                    with self._tts_state_lock:
                        if cur_gen != self._tts_generation:
                            continue
                    # Drop stale routine guidance cues (> 3.0s) so camera alerts stay in sync.
                    # Do NOT apply this 3.0s cutoff to priority (VLM) or emergency speech, because
                    # synthesizing a brand-new Vietnamese VLM sentence over gTTS takes ~3–4s.
                    if cur_auto and cur_rank < 2 and cur_priority != "vlm" and time.monotonic() - cur_started > 3.0:
                        continue

                    is_ptt = cur_text.startswith("__PTT_WAV__:")
                    ptt_raw: Optional[Path] = None
                    if is_ptt:
                        with self._tts_state_lock:
                            ptt_raw = self._ptt_wavs.pop(cur_text, None)
                        wav_path = ptt_raw
                        lazy_backend = "ptt_mic"
                    else:
                        wav_path = self._resolve_cache_wav(cur_text)
                        lazy_backend = "none"
                        if wav_path is None and self._aplay_bin:
                            wav_path, lazy_backend = self._lazy_tts.lookup_cached(cur_text)
                            if wav_path is None:
                                wav_path, lazy_backend = self._lazy_tts.get_or_synthesize(cur_text)
                            if (
                                wav_path is None
                                and cur_priority != "vlm"
                                and is_priority
                                and ("dừng lại" in cur_text.lower() or "cẩn thận" in cur_text.lower())
                            ):
                                wav_path = self._resolve_cache_wav("Dừng lại!")
                                lazy_backend = "wav_cache_fallback"
                    proc = None
                    if wav_path is not None and self._aplay_bin:
                        try:
                            wav_path = playback_wav(wav_path, volume)
                        except (OSError, ValueError, wave.Error):
                            wav_path = None
                    with self._tts_proc_lock:
                        try:
                            # Synthesis may have blocked on the network: re-check emergency preemption,
                            # generation cancellation, and routine guidance staleness right before playback.
                            if self._ultrasonic_emergency_active and cur_rank < 3:
                                continue
                            with self._tts_state_lock:
                                if cur_gen != self._tts_generation:
                                    continue
                            if cur_auto and cur_rank < 2 and cur_priority != "vlm" and time.monotonic() - cur_started > 3.0:
                                continue
                            if wav_path is not None and self._aplay_bin:
                                cmd = [self._aplay_bin, "-q", str(wav_path)] if self._aplay_bin.endswith("aplay") else [self._aplay_bin, str(wav_path)]
                                self._tts_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                                self._last_tts_backend = lazy_backend if lazy_backend != "none" else "wav_cache"
                                proc = self._tts_proc
                            elif not is_ptt:
                                if not self._speaker_bin:
                                    self._speaker_bin = shutil.which("espeak-ng") or shutil.which("espeak")
                                if self._speaker_bin:
                                    cfg_voice = str(self.config_store.get("tts_voice", "vi+f3") or "vi+f3")
                                    cfg_pitch = str(max(0, min(99, int(self.config_store.get("tts_pitch", 55)))))
                                    voice_arg = cfg_voice if (cur_lang.lower().startswith("vi")) else cur_lang
                                    self._tts_proc = subprocess.Popen(
                                        [self._speaker_bin, "-v", voice_arg, "-a", str(round(200 * volume / 100)), "-s", "180", "-p", cfg_pitch, cur_text],
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                    )
                                    self._last_tts_backend = "espeak"
                                    proc = self._tts_proc
                        except Exception as exc:
                            self._tts_proc = None
                            self.events.log("AUDIO_TTS", "WARN", f"Lỗi phát loa ({exc}).")
                    if proc is not None:
                        try:
                            proc.wait(timeout=65.0 if is_ptt else (15.0 if is_priority else 6.0))
                        except Exception:
                            self._preempt_speech()
                        with self._tts_proc_lock:
                            if self._tts_proc is proc:
                                self._tts_proc = None
                    if ptt_raw is not None:
                        ptt_raw.unlink(missing_ok=True)
                finally:
                    with self._tts_state_lock:
                        next_job = self._tts_pending
                        self._tts_pending = None
                        if next_job is not None:
                            self._tts_current_rank = next_job[3]
                        else:
                            self._tts_current_rank = 0
                    job = next_job
        finally:
            with self._tts_state_lock:
                self._tts_current_rank = 0
            while True:
                active = self._audio_arbiter.get_snapshot().get("active")
                if not active or not active.get("id"):
                    break
                self._audio_arbiter.finish(int(active["id"]))
            self._tts_job_lock.release()

    def _allow_semantic_speech(self, label_vi: str, lane_vi: str, phrase: str, curr_dist: float, *, force_emergency: bool = False) -> bool:
        """
        Global Track-ID-independent anti-spam (applies to ALL trackers):
        - Semantic Cooldown (10.0s) on (label_vi, lane_vi), broken only by Δd >= 1.0m or < 1.0m emergency.
        - Phrase Cooldown (8.0s) on exact spoken phrase string.
        """
        now = time.monotonic()
        if force_emergency:
            self._spoken_phrases[(label_vi, lane_vi)] = (now, curr_dist)
            self._last_phrase_time[phrase] = now
            return True

        sem_cd = float(self.config_store.get("semantic_cooldown_s", 10.0))
        phr_cd = float(self.config_store.get("phrase_cooldown_s", 8.0))

        # Prune stale keys (>60s)
        if len(self._spoken_phrases) > 100:
            self._spoken_phrases = {k: v for k, v in self._spoken_phrases.items() if now - v[0] < 60.0}
        if len(self._last_phrase_time) > 100:
            self._last_phrase_time = {k: v for k, v in self._last_phrase_time.items() if now - v < 60.0}

        last_phr_ts = self._last_phrase_time.get(phrase)
        if last_phr_ts is not None and (now - last_phr_ts < phr_cd):
            return False

        prev = self._spoken_phrases.get((label_vi, lane_vi))
        if prev is not None:
            last_ts, last_dist = prev
            emg_thresh = float(self.config_store.get("emergency_distance_m", 1.0))
            if (now - last_ts < sem_cd) and (last_dist - curr_dist < 1.0) and curr_dist >= emg_thresh:
                return False

        self._spoken_phrases[(label_vi, lane_vi)] = (now, curr_dist)
        self._last_phrase_time[phrase] = now
        return True

    def speak_tts(
        self,
        text: str,
        *,
        priority: str = "normal",
        auto: bool = False,
        source: str = "system",
        ttl_s: Optional[float] = None,
        interrupt_same: bool = False,
    ) -> Dict[str, Any]:
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "message": "Nội dung TTS trống."}
        now = time.time()
        rank = self._speech_priority_rank(priority)
        decision, _arb_req, _arb_gen = self._audio_arbiter.submit(
            clean,
            priority,
            source=source,
            ttl_s=ttl_s,
            tag="vlm" if str(priority).lower() == "vlm" else source,
            auto=auto,
            interrupt_same=interrupt_same,
        )
        if not decision.accepted:
            self.events.log("AUDIO_TTS", "INFO", f"AudioArbitrator bỏ qua ({decision.reason}): \"{clean}\"")
            return {
                "ok": False,
                "reason": decision.reason,
                "decision": decision.action,
                "audio_class": decision.audio_class.name if decision.audio_class else None,
                "text": clean,
                "priority": priority,
                "hardware_played": False,
            }
        # Only update last_tts_* when AudioArbitrator accepts the request (prevents stale browser replay).
        with self._state_lock:
            self._last_tts_id += 1
            self._last_tts_text = clean
            self._last_tts_ts = now
            self._last_tts_priority = priority
            tts_id = self._last_tts_id

        lang = str(self.config_store.get("language", "vi") or "vi")
        has_wav = self._resolve_cache_wav(clean) is not None and bool(self._aplay_bin)
        has_lazy_neural = bool(
            self._aplay_bin
            and self._lazy_tts.enabled
            and (
                self._lazy_tts.has_piper()
                or self._lazy_tts.has_google_tts()
                or self._lazy_tts.has_edge_tts()
            )
        )
        spoken = False
        if has_wav or has_lazy_neural or self._speaker_bin:
            should_preempt = False
            with self._tts_state_lock:
                if self._tts_job_lock.acquire(blocking=False):
                    self._tts_generation += 1
                    gen = self._tts_generation
                    self._tts_current_rank = rank
                    self._tts_pending = None
                    self._tts_thread = threading.Thread(
                        target=self._tts_worker,
                        args=(clean, lang, priority, rank, auto, time.monotonic(), gen),
                        name="TtsImmediate",
                        daemon=True,
                    )
                    self._tts_thread.start()
                    spoken = True
                elif rank > self._tts_current_rank:
                    if self._tts_pending is None or rank >= self._tts_pending[3]:
                        self._tts_generation += 1
                        gen = self._tts_generation
                        self._tts_pending = (clean, lang, priority, rank, auto, time.monotonic(), gen)
                        should_preempt = True
                        spoken = True
                elif self._tts_pending is None or (
                    rank > self._tts_pending[3]
                    or (priority == "vlm" and self._tts_pending[2] != "vlm")
                ):
                    # Keep VLM and routine speech queued behind the current utterance;
                    # only a genuinely higher-priority alert may preempt it.
                    self._tts_pending = (
                        clean, lang, priority, rank, auto, time.monotonic(), self._tts_generation
                    )
                    spoken = True
            if should_preempt:
                self._preempt_speech()
        self._last_tts_hw_played = spoken

        if not auto:
            if has_wav:
                self.events.log("AUDIO_TTS", "INFO", f"Phát WAV cache offline: \"{clean}\"")
            elif spoken:
                self.events.log("AUDIO_TTS", "INFO", f"Phát loa ({self._speaker_bin} -a 200): \"{clean}\"")
            else:
                self.events.log("AUDIO_TTS", "INFO", f"Gửi TTS lên trình duyệt: \"{clean}\"")
        return {"ok": True, "id": tts_id, "text": clean, "priority": priority, "hardware_played": spoken, "cache_hit": has_wav}

    def _run_edge_audio_policy(
        self,
        obstacles: List[Dict[str, Any]],
        tracked_items: list,
        any_emg: bool,
        us_dist: Optional[float],
        emg_thresh: float,
    ) -> None:
        """
        Chính sách phản hồi thích ứng 3 tầng đúng chuẩn `2_edge_device/main.py` & `audio_manager.py`:
        - Tầng 1 (< emergency_distance_m): KHẨN CẤP -> ngắt câu nói, CHỈ phát tiếng BÍP theo cự ly (không nói loạn).
        - Tầng 2 (1.0m - 3.0m): DẪN HƯỚNG -> chọn đúng 1 vật cản ưu tiên cao nhất, đọc 1-2 từ khoá
          ("[Vật] [hướng]") ĐÚNG 1 LẦN cho mỗi Track ID, sau đó im lặng theo dõi ngầm (Silent Tracking).
        - Tầng 3 (> 3.0m hoặc không có vật cản): AN TOÀN -> hoàn toàn im lặng.
        """
        if not bool(self.config_store.get("tts_enabled", True)):
            self._audio_mode = "safe"
            self._beep_interval_s = 0.0
            return

        now = time.time()
        sonar_emergency_distance = (
            float(us_dist) if us_dist is not None and 0 < float(us_dist) < emg_thresh else None
        )
        if any_emg and sonar_emergency_distance is not None:
            d = sonar_emergency_distance
            interval = _soft_beep_interval(d, max_dist_m=emg_thresh)
            self._last_emg_dist_m = d
            self._audio_mode = "emergency"
            self._beep_interval_s = interval
            if self._motion_gate.should_beep(True, d):
                self._interrupt_non_emergency_speech()
                if now - self._last_beep_ts >= interval:
                    self._last_beep_ts = now
                    self._play_local_beep()
            return

        self._last_emg_dist_m = None
        self._beep_interval_s = 0.0
        # Global guidance cooldown (>= 2.5s) & never overlap ongoing speech
        guidance_cd = max(2.5, float(self.config_store.get("tts_cooldown_s", 2.8)))
        if now - self._last_auto_tts_ts < guidance_cd:
            self._audio_mode = "guidance" if (now - self._last_auto_tts_ts < 3.5) else "safe"
            return
        with self._tts_proc_lock:
            if self._tts_proc is not None and self._tts_proc.poll() is None:
                return

        # Filter to real obstacles (ignore background classes & raw unlabelled when none)
        track_by_id = {getattr(t, "track_id", -999): t for t in tracked_items}
        actionable = []
        for o in obstacles:
            if o.get("class_name", "").lower() in NON_OBSTACLE_CLASSES:
                continue
            if int(o.get("track_id", -1)) < 0:
                continue
            dm = o.get("distance_m")
            if dm is not None and not (emg_thresh <= float(dm) <= 3.0):
                continue
            actionable.append(o)
        if not actionable:
            self._audio_mode = "safe"
            return

        # Touch non-top tracks in TrackStateManager
        if self._track_state_mgr is not None:
            self._frame_counter += 1
            if self._frame_counter % 100 == 0:
                self._track_state_mgr.evict_stale()
            for o in actionable[1:]:
                self._track_state_mgr.touch(int(o["track_id"]), float(o.get("risk_score", 0.0)))

        # Track-independent MotionChangeGate (Δd/Δt) — applies to ALL trackers & ultrasonic box (-1)
        seen_keys: set[Tuple[str, str]] = set()
        for obs in actionable:
            cls_vi = _vi_label_whitelist(obs["class_name"])
            if cls_vi is None:
                continue
            lane_key = str(obs.get("lane", "center")).lower()
            lane_vi = _lane_vi(lane_key)
            key = (cls_vi, lane_key)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            dist_val = obs.get("distance_m")
            dist_for_mem = float(dist_val) if dist_val is not None else 2.0
            if not self._motion_gate.should_speak(cls_vi, lane_key, dist_for_mem):
                continue

            us_measured = str(obs.get("source", "")).lower() in {
                "ultrasonic_only", "ultrasonic_recalled", "fused_us+cam", "us_hold"
            }
            if us_measured and dist_val is not None and math.isfinite(dist_for_mem) and dist_for_mem > 0:
                distance_text = f"cách {dist_for_mem:.1f}".replace(".", ",") + " mét"
            else:
                distance_text = ""
            phrase = f"Có {cls_vi.lower()} {lane_vi}"
            if distance_text:
                phrase += f", {distance_text}"
            phrase += "."
            self._last_auto_tts_ts = now
            self._audio_mode = "guidance"
            self.speak_tts(phrase, priority="guidance", auto=True)
            break

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        clean = {k: v for k, v in patch.items() if v is not None}
        updated = self.config_store.update(clean)

        # Apply live updates safely
        with self._model_lock:
            if "conf_threshold" in clean:
                self._detector.conf_thresh = max(0.05, min(0.95, float(clean["conf_threshold"])))
            if "nms_threshold" in clean:
                self._detector.nms_thresh = max(0.10, min(0.95, float(clean["nms_threshold"])))
            if any(k in clean for k in ("per_class_conf", "per_class_conf_enabled")):
                pcc = updated.get("per_class_conf") if bool(updated.get("per_class_conf_enabled", True)) else None
                self._detector.per_class_conf = (
                    {str(k).strip().lower(): float(v) for k, v in pcc.items()} if isinstance(pcc, dict) and pcc else None
                )
        if self._cam_dist_est is not None and any(k in clean for k in ("camera_fx", "camera_fy", "camera_height_m", "camera_tilt_deg")):
            self._cam_dist_est.f_x = float(updated.get("camera_fx", self._cam_dist_est.f_x))
            self._cam_dist_est.f_y = float(updated.get("camera_fy", self._cam_dist_est.f_y))
            self._cam_dist_est.camera_height_m = float(updated.get("camera_height_m", self._cam_dist_est.camera_height_m))
            self._cam_dist_est.tilt_angle_rad = math.radians(float(updated.get("camera_tilt_deg", 5.0)))
        if any(k in clean for k in ("tts_backend", "tts_voice", "tts_pitch", "tts_edge_voice", "tts_edge_pitch", "tts_edge_rate", "tts_lazy_cache_enabled")):
            self._lazy_tts.backend_pref = str(updated.get("tts_backend", "auto")).lower()
            self._lazy_tts.espeak_voice = str(updated.get("tts_voice", "vi+f3"))
            self._lazy_tts.espeak_pitch = max(0, min(99, int(updated.get("tts_pitch", 55))))
            self._lazy_tts.edge_voice = str(updated.get("tts_edge_voice", "vi-VN-HoaiMyNeural"))
            self._lazy_tts.edge_pitch = str(updated.get("tts_edge_pitch", "+0Hz"))
            self._lazy_tts.edge_rate = str(updated.get("tts_edge_rate", "+5%"))
            self._lazy_tts.enabled = bool(updated.get("tts_lazy_cache_enabled", True))
        if "emergency_distance_m" in clean:
            emg_val = float(clean["emergency_distance_m"])
            self.ultrasonic.set_emergency_distance(emg_val)
            self._edge_fusion_cfg.setdefault("ultrasonic", {})["emergency_distance_m"] = emg_val
            self._edge_fusion_cfg.setdefault("free_path", {})["p0_us_dist_m"] = emg_val
            if self._fusion_engine is not None:
                self._fusion_engine.emergency_distance_m = emg_val
                if getattr(self._fusion_engine, "free_path_advisor", None) is not None:
                    self._fusion_engine.free_path_advisor.p0_us_dist_m = emg_val
            self.events.log("CONFIG", "INFO", f"Đã cập nhật khoảng cách cảnh báo: {emg_val:.2f} m")
        if "distance_mode" in clean:
            self.set_distance_mode(str(clean["distance_mode"]))
        if any(k in clean for k in ("ultrasonic_trig_pin", "ultrasonic_echo_pin", "ultrasonic_poll_rate_hz")):
            self.ultrasonic.set_pins(
                trig_pin=int(updated.get("ultrasonic_trig_pin", 27)),
                echo_pin=int(updated.get("ultrasonic_echo_pin", 17)),
                poll_rate_hz=int(updated.get("ultrasonic_poll_rate_hz", 15)),
            )
        if any(k in clean for k in ("gps_port", "gps_baudrate")):
            self.gps.set_config(
                port=updated.get("gps_port", "auto"),
                baudrate=int(updated.get("gps_baudrate", 9600)),
            )
        if "vlm_button_pin" in clean:
            self.vlm_button.set_pin(int(clean["vlm_button_pin"]))
        if "tts_cooldown_s" in clean and self._track_state_mgr is not None:
            self._track_state_mgr.cooldown_seconds = max(2.5, float(clean["tts_cooldown_s"]))
        if self._fall_detector is not None and any(k.startswith("fall_") for k in clean):
            fd = self._fall_detector
            if "fall_free_fall_g" in clean:
                fd.free_fall_g = float(clean["fall_free_fall_g"])
            if "fall_free_fall_ms" in clean:
                fd.free_fall_s = float(clean["fall_free_fall_ms"]) / 1000.0
            if "fall_impact_g" in clean:
                fd.impact_g = float(clean["fall_impact_g"])
            if "fall_strong_impact_g" in clean:
                fd.strong_impact_g = float(clean["fall_strong_impact_g"])
            if "fall_tilt_change_deg" in clean:
                fd.tilt_change_deg = float(clean["fall_tilt_change_deg"])
            if "fall_still_acc_tol_g" in clean:
                fd.still_acc_tol_g = float(clean["fall_still_acc_tol_g"])
            if "fall_still_gyro_dps" in clean:
                fd.still_gyro_dps = float(clean["fall_still_gyro_dps"])
            if "fall_still_confirm_s" in clean:
                fd.still_confirm_s = float(clean["fall_still_confirm_s"])
            if "fall_sos_countdown_s" in clean:
                fd.sos_countdown_s = float(clean["fall_sos_countdown_s"])
            self.events.log(
                "IMU",
                "INFO",
                f"Đã cập nhật ngưỡng té ngã: ff<{fd.free_fall_g:.2f}g ({fd.free_fall_s*1000:.0f}ms), impact>{fd.impact_g:.2f}g/{fd.strong_impact_g:.2f}g, tilt>{fd.tilt_change_deg:.0f}°, still>={fd.still_confirm_s:.1f}s, SOS={fd.sos_countdown_s:.0f}s",
            )
        if any(k in clean for k in ("fall_detect_mode", "fall_ml_threshold", "fall_ml_consec_hits", "fall_ml_stride_s")):
            if "fall_detect_mode" in clean:
                nm = str(clean["fall_detect_mode"]).lower()
                if nm in ("hybrid", "ml", "fsm"):
                    self._fall_mode = nm
            if self._ens_fall is not None:
                if "fall_ml_threshold" in clean:
                    self._ens_fall.thr = float(clean["fall_ml_threshold"])
                if "fall_ml_consec_hits" in clean:
                    self._ens_fall.hit_n = max(1, int(clean["fall_ml_consec_hits"]))
                if "fall_ml_stride_s" in clean:
                    self._ens_fall.str_s = max(0.20, float(clean["fall_ml_stride_s"]))
                if self._fall_mode in ("hybrid", "ml") and self._ens_fall.ok:
                    self._ens_fall.start()
                    self.events.clear_warning("ai.fall_ml", resolved_msg=self._ens_fall.msg)
                else:
                    self._ens_fall.stop()
            self.events.log("IMU", "INFO", f"Đã cập nhật Fall ML: mode={self._fall_mode}, thr={updated.get('fall_ml_threshold', 0.60)}")
        self.events.log("SYSTEM", "INFO", f"Đã lưu & áp dụng cài đặt ({', '.join(clean.keys())}).")
        return updated

    def acknowledge_alerts(self) -> int:
        with self._state_lock:
            self._unacked_alerts = 0
            for a in self._alerts:
                a["acked"] = True
        return 0

    def get_alerts(self) -> Dict[str, Any]:
        with self._state_lock:
            return {"unacked": self._unacked_alerts, "items": list(self._alerts)}

    def get_latest_jpeg(self) -> Tuple[bytes, int]:
        with self._frame_lock:
            return self._last_jpeg, self._last_jpeg_id

    # ------------------------------------------------------------------
    # Main Inference Loop
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        last_err_fid = -1
        while self._running:
            t_start = time.perf_counter()
            cfg = self.config_store.get_all()
            target_fps = max(2, min(25, int(cfg.get("target_stream_fps", 12))))
            min_interval = 1.0 / float(target_fps)

            try:
                frame, fid, _ts = self.camera.read_latest()
                if frame is None:
                    time.sleep(0.05)
                    continue

                if self.camera.active_mode == "error":
                    if fid != last_err_fid:
                        ok_e, buf_e = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                        if ok_e:
                            with self._frame_lock:
                                self._last_jpeg = buf_e.tobytes()
                                self._last_jpeg_id += 1
                        last_err_fid = fid
                    with self._state_lock:
                        self._obstacles = []
                        self._fps_ema = 0.0
                    # Still evaluate real ultrasonic if connected
                    us_only = self.ultrasonic.get_reading()
                    us_d_err = us_only.get("distance_m")
                    us_emg_err = bool(us_d_err is not None and us_d_err < float(us_only.get("emergency_distance_m", 1.0)))
                    with self._state_lock:
                        self._emergency = us_emg_err
                        self._emergency_reason = f"Cảnh báo siêu âm: {us_d_err:.2f} m" if us_emg_err else ""
                    time.sleep(0.25)
                    continue
                last_err_fid = -1

                img_h, img_w = frame.shape[:2]

                # 1. Detect
                with self._model_lock:
                    det = self._detector
                    spec = self._active_model_spec
                try:
                    detections = det.detect(frame)
                    self._consecutive_inf_errors = 0
                except InferenceError as exc:
                    detections = []
                    self._consecutive_inf_errors += 1
                    self.events.set_warning(
                        "ai.inference",
                        "AI_YOLO",
                        "INFERENCE_ERROR",
                        f"Lỗi suy luận ({exc.message}) — bỏ qua frame và tiếp tục chạy.",
                        degraded_mode="skip_frame",
                    )
                    if self._consecutive_inf_errors >= 5:
                        self.events.log("AI_YOLO", "ERR", "Nhiều lỗi suy luận liên tiếp; kiểm tra lại model đang chọn.")
                        self._consecutive_inf_errors = 0

                # 2. Track
                with self._tracker_lock:
                    tracked_items = self.tracker.update(detections, frame=frame)

                # 3. Distance estimation according to selected 3-way mode:
                #    - ultrasonic_only: NO camera distance mixing, NO false camera emergency alerts
                #    - camera_only:     EMA-smoothed camera distance + 2-frame emergency debounce
                #    - auto_fusion:     prefer HC-SR04 (with 0.8s brief-dropout hold) + debounced camera fallback
                dmode = self._distance_mode
                us_data = self.ultrasonic.get_reading()
                raw_us_dist = us_data.get("distance_m")
                emg_thresh = float(us_data.get("emergency_distance_m", 1.0))
                now_s = time.time()

                # Hold last valid ultrasonic reading briefly (0.8s) to ride over isolated echo timeouts
                if raw_us_dist is not None:
                    self._last_valid_us_dist = float(raw_us_dist)
                    self._last_valid_us_ts = now_s
                held_us_dist: Optional[float] = (
                    self._last_valid_us_dist
                    if (self._last_valid_us_dist is not None and (now_s - self._last_valid_us_ts) <= 0.8)
                    else None
                )
                ultrasonic_emergency = (
                    dmode != "camera_only"
                    and held_us_dist is not None
                    and 0 < held_us_dist < emg_thresh
                )
                with self._state_lock:
                    self._ultrasonic_emergency_active = ultrasonic_emergency

                # Prune stale EMA / Kalman caches
                if len(self._track_dist_ema) > 80:
                    active_ids = {int(t.track_id) for t in tracked_items}
                    self._track_dist_ema = {k: v for k, v in self._track_dist_ema.items() if k in active_ids}
                    self._track_kalman = {k: v for k, v in self._track_kalman.items() if k in active_ids}
                    self._track_kalman_ts = {k: v for k, v in self._track_kalman_ts.items() if k in active_ids}

                live_pitch_deg = float(self._mpu.get_status().get("pitch_deg", 0.0)) if self._mpu is not None else 0.0
                if self._cam_dist_est is not None:
                    self._cam_dist_est.frame_width = img_w
                    self._cam_dist_est.frame_height = img_h
                    self._cam_dist_est.c_x = img_w / 2.0
                    self._cam_dist_est.c_y = img_h / 2.0

                def smooth_cam_dist(
                    tid: int,
                    bbox: Tuple[int, int, int, int],
                    class_name: str = "",
                    us_dist_m: Optional[float] = None,
                    track_hits: int = 1,
                ) -> float:
                    if self._cam_dist_est is not None:
                        scale = self._scale_calib.get_scale(class_name) if self._scale_calib is not None else 1.0
                        raw, _method = self._cam_dist_est.estimate_distance(
                            bbox,
                            class_name or "default",
                            scale_factor=scale,
                            pitch_deg=live_pitch_deg,
                        )
                    else:
                        raw = _estimate_distance_pinhole(bbox, img_w, img_h)

                    # Online per-class scale calibration strictly in reliable HC-SR04 zone (0.8..1.8m)
                    if (
                        self._scale_calib is not None
                        and us_dist_m is not None
                        and (0.8 <= us_dist_m <= 1.8)
                        and class_name
                    ):
                        self._scale_calib.update_for_class(class_name, us_dist_m, raw, track_age=track_hits)

                    # Smooth with 1D Kalman Filter [d, d_dot] (fallback to EMA if unavailable)
                    if TrackDistanceKalmanFilter is not None and tid >= 0:
                        t_now_k = time.monotonic()
                        kf = self._track_kalman.get(tid)
                        if kf is None:
                            kf = TrackDistanceKalmanFilter(initial_distance=raw)
                            self._track_kalman[tid] = kf
                            self._track_kalman_ts[tid] = t_now_k
                        else:
                            dt_k = max(0.01, min(1.0, t_now_k - self._track_kalman_ts.get(tid, t_now_k)))
                            kf.predict(dt_k)
                            kf.update_camera(raw)
                            self._track_kalman_ts[tid] = t_now_k
                        if us_dist_m is not None and us_dist_m < 1.8:
                            kf.update_ultrasonic(us_dist_m)
                        val = kf.distance
                    else:
                        prev = self._track_dist_ema.get(tid)
                        val = raw if prev is None else (0.72 * prev + 0.28 * raw)
                    self._track_dist_ema[tid] = val
                    return round(val, 2)

                def classify_track_lane(tid: int, bbox: Tuple[int, int, int, int]) -> str:
                    cx_norm = ((bbox[0] + bbox[2]) / 2.0) / max(1.0, float(img_w))
                    prev_l = self._track_lane_mem.get(tid) if tid >= 0 else None
                    new_l = _classify_lane_hysteresis(cx_norm, prev_l)
                    if tid >= 0:
                        self._track_lane_mem[tid] = new_l
                    return new_l

                if len(self._track_lane_mem) > 100:
                    alive = {int(t.track_id) for t in tracked_items}
                    self._track_lane_mem = {k: v for k, v in self._track_lane_mem.items() if k in alive}

                obstacles: List[Dict[str, Any]] = []
                any_emg = False
                emg_reason = ""

                if dmode == "ultrasonic_only":
                    self._cam_emg_streak = 0
                    eff_us = held_us_dist if raw_us_dist is None else float(raw_us_dist)
                    if eff_us is not None and eff_us < emg_thresh:
                        any_emg = True
                        emg_reason = f"Vật cản siêu âm ở {eff_us:.2f} m"

                    center_candidates = []
                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        lane = classify_track_lane(int(trk.track_id), bbox)
                        area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                        if lane == "center":
                            center_candidates.append((area, int(trk.track_id)))
                    center_candidates.sort(key=lambda x: x[0], reverse=True)
                    us_target_tid = center_candidates[0][1] if (center_candidates and eff_us is not None) else None

                    self._last_center_mem.observe_ultrasonic(eff_us)
                    if eff_us is not None and eff_us < 1.5 and not center_candidates:
                        recalled = self._last_center_mem.recall()
                        us_lbl = recalled["label_vi"] if recalled else "vật cản"
                        us_cls = recalled["class_name"] if recalled else "vật cản"
                        obstacles.append({
                            "track_id": -1,
                            "class_name": us_cls,
                            "label_vi": us_lbl,
                            "confidence": 1.0,
                            "bbox": [int(img_w * 0.30), int(img_h * 0.25), int(img_w * 0.70), int(img_h * 0.85)],
                            "lane": "center",
                            "distance_m": round(eff_us, 2),
                            "risk_score": 0.95 if eff_us < emg_thresh else 0.75,
                            "is_emergency": eff_us < emg_thresh,
                            "source": "ultrasonic_recalled" if recalled else "ultrasonic_only",
                        })

                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        tid = int(trk.track_id)
                        lane = classify_track_lane(tid, bbox)
                        if lane == "center":
                            d_for_mem = round(eff_us, 2) if (tid == us_target_tid and eff_us is not None) else None
                            self._last_center_mem.update_from_center(trk.class_name, d_for_mem)
                        if tid == us_target_tid and eff_us is not None:
                            dist: Optional[float] = round(eff_us, 2)
                            src = "ultrasonic_only"
                            is_emg = (eff_us < emg_thresh)
                            risk = _compute_risk_score(dist, trk.class_name, bbox, img_w)
                        else:
                            dist = None
                            src = "no_distance"
                            is_emg = False
                            # Rank purely by class danger + center heading (never noisy camera distance!)
                            risk = _compute_risk_score(2.2, trk.class_name, bbox, img_w)
                        obstacles.append({
                            "track_id": tid,
                            "class_name": str(trk.class_name),
                            "confidence": round(float(trk.confidence), 2),
                            "bbox": list(bbox),
                            "lane": lane,
                            "distance_m": dist,
                            "risk_score": risk,
                            "is_emergency": is_emg,
                            "source": src,
                        })
                    obstacles.sort(key=lambda o: o["risk_score"], reverse=True)

                elif dmode == "camera_only":
                    frame_cam_emg = False
                    cam_emg_msg = ""
                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        tid = int(trk.track_id)
                        lane = classify_track_lane(tid, bbox)
                        dist = smooth_cam_dist(tid, bbox, class_name=str(trk.class_name), track_hits=int(getattr(trk, "hits", 1)))
                        risk = _compute_risk_score(dist, trk.class_name, bbox, img_w)
                        is_emg = (dist < emg_thresh and lane == "center")
                        if is_emg and not frame_cam_emg:
                            frame_cam_emg = True
                            cam_emg_msg = f"{_vi_label(trk.class_name)} {_lane_vi(lane)} (~{dist:.2f} m, camera)"
                        obstacles.append({
                            "track_id": tid,
                            "class_name": str(trk.class_name),
                            "confidence": round(float(trk.confidence), 2),
                            "bbox": list(bbox),
                            "lane": lane,
                            "distance_m": dist,
                            "risk_score": risk,
                            "is_emergency": is_emg,
                            "source": "camera_only",
                        })
                    obstacles.sort(key=lambda o: o["risk_score"], reverse=True)
                    # Require 2 consecutive frames to suppress single-frame false alarms from camera
                    self._cam_emg_streak = (self._cam_emg_streak + 1) if frame_cam_emg else 0
                    if self._cam_emg_streak >= 2:
                        any_emg = True
                        emg_reason = cam_emg_msg
                    else:
                        for o in obstacles:
                            o["is_emergency"] = False

                else:  # auto_fusion (HC-SR04 < 1.8m zone + pitch-compensated Camera & Kalman 1D for 1.8..5.0m)
                    raw_eff_us = held_us_dist if raw_us_dist is None else float(raw_us_dist)
                    # Task 3 Section 4.2: HC-SR04 is trusted primarily in near zone (< 1.8m)
                    eff_us = raw_eff_us if (raw_eff_us is not None and raw_eff_us < 1.8) else None
                    if eff_us is not None and eff_us < emg_thresh:
                        any_emg = True
                        emg_reason = f"Vật cản siêu âm ở {eff_us:.2f} m"
                        self._cam_emg_streak = 0

                    self._last_center_mem.observe_ultrasonic(raw_eff_us)
                    center_candidates = []
                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        lane = classify_track_lane(int(trk.track_id), bbox)
                        est_d = smooth_cam_dist(
                            int(trk.track_id),
                            bbox,
                            class_name=str(trk.class_name),
                            us_dist_m=eff_us if lane == "center" else None,
                            track_hits=int(getattr(trk, "hits", 1)),
                        )
                        if lane == "center":
                            center_candidates.append((est_d, int(trk.track_id)))
                            self._last_center_mem.update_from_center(trk.class_name, est_d)
                    center_candidates.sort(key=lambda x: x[0])
                    us_target_tid = center_candidates[0][1] if (center_candidates and eff_us is not None) else None

                    if eff_us is not None and eff_us < 1.5 and not center_candidates:
                        recalled = self._last_center_mem.recall()
                        us_lbl = recalled["label_vi"] if recalled else "vật cản"
                        us_cls = recalled["class_name"] if recalled else "vật cản"
                        obstacles.append({
                            "track_id": -1,
                            "class_name": us_cls,
                            "label_vi": us_lbl,
                            "confidence": 1.0,
                            "bbox": [int(img_w * 0.30), int(img_h * 0.25), int(img_w * 0.70), int(img_h * 0.85)],
                            "lane": "center",
                            "distance_m": round(eff_us, 2),
                            "risk_score": 0.94 if eff_us < emg_thresh else 0.74,
                            "is_emergency": eff_us < emg_thresh,
                            "source": "ultrasonic_recalled" if recalled else "ultrasonic_only",
                        })

                    cam_emg_cand = False
                    cam_emg_msg = ""
                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        tid = int(trk.track_id)
                        lane = classify_track_lane(tid, bbox)
                        est_d = self._track_dist_ema.get(tid) or smooth_cam_dist(
                            tid,
                            bbox,
                            class_name=str(trk.class_name),
                            track_hits=int(getattr(trk, "hits", 1)),
                        )
                        cam_d = round(float(est_d), 2) if est_d is not None else None
                        us_d = round(float(eff_us), 2) if (tid == us_target_tid and eff_us is not None) else None
                        # Only fuse ultrasonic onto a center camera track when they are physically plausible
                        us_plausible = (
                            us_d is not None
                            and (cam_d is None or abs(cam_d - us_d) <= 1.2 or us_d < emg_thresh)
                        )
                        if us_plausible and us_d is not None:
                            dist = us_d
                            src = "fused_us+cam" if raw_us_dist is not None else "us_hold"
                            dist_conf = 0.92 if raw_us_dist is not None else 0.72
                            is_emg = (us_d < emg_thresh)
                        else:
                            dist = cam_d
                            src = "camera_kalman"
                            dist_conf = 0.55 if (cam_d is not None and cam_d <= 3.0) else 0.35
                            # Only allow camera to warn emergency when ultrasonic has NO valid reading at all
                            is_emg = (eff_us is None and dist is not None and dist < emg_thresh and lane == "center")
                            if is_emg and not cam_emg_cand:
                                cam_emg_cand = True
                                cam_emg_msg = f"{_vi_label(trk.class_name)} {_lane_vi(lane)} (~{dist:.2f} m, dự phòng camera)"
                        risk = _compute_risk_score(dist if dist is not None else 2.5, trk.class_name, bbox, img_w)
                        obstacles.append({
                            "track_id": tid,
                            "class_name": str(trk.class_name),
                            "confidence": round(float(trk.confidence), 2),
                            "bbox": list(bbox),
                            "lane": lane,
                            "distance_m": dist,
                            "camera_distance_m": cam_d,
                            "ultrasonic_distance_m": us_d,
                            "fused_distance_m": dist if src.startswith("fused_") else None,
                            "distance_source": src,
                            "distance_confidence": dist_conf,
                            "risk_score": risk,
                            "is_emergency": is_emg,
                            "source": src,
                        })
                    obstacles.sort(key=lambda o: o["risk_score"], reverse=True)
                    if not any_emg:
                        self._cam_emg_streak = (self._cam_emg_streak + 1) if cam_emg_cand else 0
                        if self._cam_emg_streak >= 2:
                            any_emg = True
                            emg_reason = cam_emg_msg
                        else:
                            for o in obstacles:
                                if o["source"] == "camera_only":
                                    o["is_emergency"] = False

                # 4. Update FPS
                now = time.perf_counter()
                dt = max(1e-3, now - self._last_loop_ts)
                self._last_loop_ts = now
                inst_fps = 1.0 / dt
                self._fps_ema = inst_fps if self._fps_ema <= 0 else (0.82 * self._fps_ema + 0.18 * inst_fps)

                # 5. Annotate frame for live MJPEG preview
                annotated = self._annotate_frame(
                    frame,
                    obstacles,
                    spec=spec,
                    fps=self._fps_ema,
                    inf_ms=det.last_inference_ms,
                    us_dist=raw_us_dist,
                    is_emergency=any_emg,
                )

                jpeg_quality = max(40, min(92, int(cfg.get("jpeg_quality", 72))))
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                if ok:
                    jpg_bytes = buf.tobytes()
                    with self._frame_lock:
                        self._last_jpeg = jpg_bytes
                        self._last_jpeg_id += 1

                    # Record emergency alert snapshot with cooldown
                    cooldown = float(cfg.get("alert_cooldown_s", 5.0))
                    if any_emg and obstacles and (time.time() - self._last_alert_ts >= cooldown):
                        self._record_alert(obstacles[0], annotated)

                with self._state_lock:
                    self._obstacles = obstacles
                    self._emergency = any_emg
                    self._emergency_reason = (
                        f"Cảnh báo siêu âm tức thời: vật cản {held_us_dist:.2f} m"
                        if ultrasonic_emergency
                        else emg_reason
                    )
                self.events.clear_warning("engine.loop")

                # Update cached last known GPS fix for indoor SOS fallback
                g_now = self.gps.get_data()
                if g_now.get("has_fix"):
                    self._last_known_gps = {"lat": float(g_now["lat"]), "lon": float(g_now["lng"]), "fix": True}

                # Advance FallDetector countdown even without new IMU hardware samples
                if self._fall_detector is not None:
                    f_state = self._fall_detector.tick()
                    now_sos_ts = time.time()
                    if f_state == STATE_SOS_TRIGGERED and not self._sos_silenced:
                        if now_sos_ts - self._last_sos_alarm_ts >= 3.0:
                            self._last_sos_alarm_ts = now_sos_ts
                            self._play_local_beep()
                        if bool(self.config_store.get("tts_enabled", True)) and (now_sos_ts - self._last_sos_repeat_tts_ts >= 15.0):
                            self._last_sos_repeat_tts_ts = now_sos_ts
                            self.speak_tts("Đã phát hiện té ngã! Cần trợ giúp khẩn cấp!", priority="emergency", auto=True)

                # Compute per-track closing speed & TTC + 3-zone FreePathAdvisor cue
                now_mono = time.monotonic()
                if len(self._track_dist_hist) > 100:
                    self._track_dist_hist = {k: v for k, v in self._track_dist_hist.items() if now_mono - v[0] < 10.0}
                for o in obstacles:
                    tid = int(o.get("track_id", -1))
                    dm = o.get("distance_m")
                    o["zone"] = (
                        map_corridor_zone(o["bbox"], img_w)
                        if (map_corridor_zone is not None and o.get("bbox"))
                        else {"left": "LEFT", "right": "RIGHT"}.get(o.get("lane", "center"), "CENTER")
                    )
                    closing_spd = 0.0
                    if tid >= 0 and dm is not None:
                        prev = self._track_dist_hist.get(tid)
                        if prev is not None:
                            dt_d = now_mono - prev[0]
                            if dt_d >= 0.05:
                                closing_spd = (prev[1] - float(dm)) / dt_d
                                self._track_dist_hist[tid] = (now_mono, float(dm))
                        else:
                            self._track_dist_hist[tid] = (now_mono, float(dm))
                    o["closing_speed_mps"] = round(closing_spd, 2)
                    ttc_val = compute_ttc(dm, closing_spd) if compute_ttc is not None else math.inf
                    o["ttc_sec"] = ttc_val if math.isfinite(ttc_val) else None

                us_for_fp = None if dmode == "camera_only" else raw_us_dist
                if self._free_path_advisor is not None:
                    cue = self._free_path_advisor.advise(obstacles, frame_width=img_w, us_distance_m=us_for_fp)
                    with self._state_lock:
                        self._last_cue = cue.to_dict()
                    # Prioritize Fall SOS speech over obstacle guidance while in countdown/SOS
                    fall_state_now = self._fall_detector.state if self._fall_detector is not None else "NORMAL"
                    if (fall_state_now not in (STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED)) or self._sos_silenced:
                        if bool(self.config_store.get("tts_enabled", True)):
                            if cue.priority == "P0" and ultrasonic_emergency:
                                d_emg = float(held_us_dist if held_us_dist is not None else us_for_fp)
                                self._last_emg_dist_m = d_emg
                                emg_act = self._audio_arbiter.update_emergency_zone(True, d_emg, max_dist_m=emg_thresh)
                                self._audio_mode = "emergency"
                                self._beep_interval_s = emg_act["beep_interval_s"]
                                if emg_act["speak_stop"]:
                                    self._interrupt_non_emergency_speech()
                                    self.speak_tts("Dừng lại", priority="stop", auto=True, source="emergency_stop")
                                elif emg_act["play_beep"]:
                                    self._last_beep_ts = time.time()
                                    self._play_local_beep()
                            elif cue.priority in ("P0", "P1", "P2"):
                                self._last_emg_dist_m = None
                                self._audio_arbiter.update_emergency_zone(False)
                                self._motion_gate.should_beep(False, None)
                                self._beep_interval_s = 0.0
                                # Strictly silence obstacles farther than 3.0m (PBL Priority 4 spec)
                                if cue.top_distance_m is not None and cue.top_distance_m > 3.0:
                                    self._audio_mode = "safe"
                                else:
                                    lbl_vi = _vi_label_whitelist(cue.top_class) if cue.top_class else None
                                    if lbl_vi is not None:
                                        self._audio_mode = "guidance"
                                        l_key = (cue.top_zone or "CENTER").lower()
                                        d_mem = cue.top_distance_m if cue.top_distance_m is not None else 2.0
                                        if self._motion_gate.should_speak(lbl_vi, l_key, d_mem):
                                            self.speak_tts(cue.text, priority="guidance", auto=True, source="navigation")
                                    else:
                                        self._audio_mode = "safe"
                            else:
                                self._last_emg_dist_m = None
                                self._audio_arbiter.update_emergency_zone(False)
                                self._motion_gate.should_beep(False, None)
                                self._motion_gate.prune_absent(time.monotonic())
                                self._audio_mode = "safe"
                                self._beep_interval_s = 0.0
                else:
                    self._run_edge_audio_policy(obstacles, tracked_items, any_emg, us_for_fp, emg_thresh)

            except Exception as exc:
                self.events.set_warning(
                    "engine.loop",
                    "ENGINE",
                    "PIPELINE_LOOP_ERROR",
                    f"Lỗi vòng lặp pipeline: {exc}",
                    degraded_mode="retry",
                )
                time.sleep(0.1)
                continue

            elapsed = time.perf_counter() - t_start
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)

    def _record_alert(self, top_obs: Dict[str, Any], annotated: np.ndarray) -> None:
        self._last_alert_ts = time.time()
        self._alert_seq += 1
        thumb_b64 = ""
        try:
            thumb = cv2.resize(annotated, (320, 180))
            ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            if ok:
                thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            pass
        dist_str = f"{top_obs['distance_m']:.2f} m" if top_obs.get("distance_m") is not None else "--"
        entry = {
            "id": self._alert_seq,
            "ts": time.strftime("%H:%M:%S"),
            "class_name": top_obs["class_name"],
            "confidence": top_obs["confidence"],
            "distance_m": top_obs.get("distance_m"),
            "lane": top_obs["lane"],
            "risk_score": top_obs["risk_score"],
            "source": top_obs["source"],
            "level": "dng" if top_obs["is_emergency"] else "wrn",
            "message": f"Phát hiện {top_obs['class_name']} ở cự ly {dist_str} (làn {top_obs['lane']})",
            "snapshot": thumb_b64,
            "acked": False,
        }
        with self._state_lock:
            self._alerts.appendleft(entry)
            self._unacked_alerts += 1
        self.events.log("AI_YOLO", "WARN", entry["message"], code="OBSTACLE_ALERT")

    def _annotate_frame(
        self,
        frame: np.ndarray,
        obstacles: List[Dict[str, Any]],
        *,
        spec: Optional[ModelSpec],
        fps: float,
        inf_ms: float,
        us_dist: Optional[float],
        is_emergency: bool,
    ) -> np.ndarray:
        out = frame
        h, w = out.shape[:2]

        # Subtle lane divider lines
        cv2.line(out, (w // 3, 0), (w // 3, h), (70, 90, 110), 1, cv2.LINE_AA)
        cv2.line(out, (2 * w // 3, 0), (2 * w // 3, h), (70, 90, 110), 1, cv2.LINE_AA)

        for obs in obstacles:
            x1, y1, x2, y2 = obs["bbox"]
            color = _color_for_track(obs["track_id"], obs["is_emergency"])
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            tid_lbl = f"#{obs['track_id']} " if obs["track_id"] >= 0 else ""
            dm = obs.get("distance_m")
            dist_lbl = (" >5m" if dm > 5.0 else f" {dm:.2f}m") if dm is not None else ""
            disp_name = _ascii_display_label(obs["class_name"])
            label = f"{tid_lbl}{disp_name}{dist_lbl}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
            cv2.putText(out, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (10, 14, 22), 1, cv2.LINE_AA)

        # Warning badge if any hardware is degraded
        if self.camera.simulated or self.ultrasonic.simulated or self.gps.simulated:
            degraded_parts = []
            if self.camera.simulated:
                degraded_parts.append("CAM")
            if self.ultrasonic.simulated:
                degraded_parts.append("US")
            if self.gps.simulated:
                degraded_parts.append("GPS")
            warn_txt = "FALLBACK: " + "/".join(degraded_parts)
            (ww, _), _ = cv2.getTextSize(warn_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (w - ww - 18, 4), (w - 6, 26), (11, 140, 235), -1)
            cv2.putText(out, warn_txt, (w - ww - 12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (12, 12, 16), 1, cv2.LINE_AA)

        if is_emergency:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (48, 48, 239), 4)

        return out

    # ------------------------------------------------------------------
    # Full Telemetry Snapshot
    # ------------------------------------------------------------------
    def get_telemetry(self) -> Dict[str, Any]:
        with self._state_lock:
            obstacles = list(self._obstacles)
            emergency = self._emergency
            emg_reason = self._emergency_reason
            unacked = self._unacked_alerts

        gps_data = self.gps.get_data()
        us_data = self.ultrasonic.get_reading()
        cam_status = self.camera.get_status()
        us_status = self.ultrasonic.get_status(reading=us_data)
        gps_status = self.gps.get_status(data=gps_data)
        mpu_status = (
            self._mpu.get_status()
            if self._mpu is not None
            else {"name": "IMU MPU-6050 (GY-521)", "status": "error", "available": False, "simulated": False, "message": "Chưa có driver MPU-6050."}
        )
        sos_info = self.get_sos_status()
        sys_metrics = self.sys_mon.get_metrics()
        warnings = self.events.get_warnings()
        with self._state_lock:
            fp_cue = dict(self._last_cue)

        return {
            "timestamp": time.time(),
            "device_name": self.config_store.get("device_name", "BlindNav-Pi4-01"),
            "scenario": self._active_scenario,
            "emergency": emergency or bool(sos_info.get("sos_active")),
            "emergency_reason": emg_reason,
            "unacked_alerts": unacked,
            "fps": round(self._fps_ema, 1),
            "distance_mode": self._distance_mode,
            "free_path": fp_cue,
            "top_ttc": fp_cue.get("top_ttc_sec"),
            "imu": {
                "ax": mpu_status.get("ax", 0.0),
                "ay": mpu_status.get("ay", 0.0),
                "az": mpu_status.get("az", 1.0),
                "gx": mpu_status.get("gx", 0.0),
                "gy": mpu_status.get("gy", 0.0),
                "gz": mpu_status.get("gz", 0.0),
                "pitch_deg": mpu_status.get("pitch_deg", 0.0),
                "roll_deg": mpu_status.get("roll_deg", 0.0),
                "yaw_deg": mpu_status.get("yaw_deg", 0.0),
                "display_pitch_deg": mpu_status.get("display_pitch_deg", mpu_status.get("pitch_deg", 0.0)),
                "display_roll_deg": mpu_status.get("display_roll_deg", mpu_status.get("roll_deg", 0.0)),
                "display_yaw_deg": mpu_status.get("display_yaw_deg", mpu_status.get("yaw_deg", 0.0)),
                "q": mpu_status.get("q", [1.0, 0.0, 0.0, 0.0]),
                "zero_active": mpu_status.get("zero_active", False),
                "rot_active": mpu_status.get("rot_active", False),
                "rot_det": mpu_status.get("rot_det", 1.0),
                "cal_step1_ready": mpu_status.get("cal_step1_ready", False),
                "recorded_directions": mpu_status.get("recorded_directions", []),
                "stationary": mpu_status.get("stationary", False),
                "box_height_m": mpu_status.get("box_height_m", 1.0),
                "vert_sign": mpu_status.get("vert_sign", 1),
                "dz_m": mpu_status.get("dz_m", 0.0),
                "est_height_m": mpu_status.get("est_height_m", 1.0),
                "min_height_m": mpu_status.get("min_height_m", mpu_status.get("box_height_m", 1.0)),
                "last_drop_m": mpu_status.get("last_drop_m", 0.0),
                "drop_hold_active": mpu_status.get("drop_hold_active", False),
                "height_source": mpu_status.get("height_source", "imu_rel"),
                "low_height_enabled": bool(self.config_store.get("fall_low_height_enabled", True)),
                "low_height_threshold_m": float(self.config_store.get("fall_low_height_m", 0.50)),
                "low_height_confirm_s": float(self.config_store.get("fall_low_height_confirm_s", 0.8)),
                "low_height_alert": (
                    float(mpu_status.get("est_height_m", 1.0)) < float(self.config_store.get("fall_low_height_m", 0.50))
                ),
                "calibrated": mpu_status.get("calibrated", False),
                "svm_g": mpu_status.get("svm_g", 1.0),
                "gyro_mag_dps": mpu_status.get("gyro_mag_dps", 0.0),
                "available": mpu_status.get("available", False),
                "simulated": mpu_status.get("simulated", False),
                "status": mpu_status.get("status", "error"),
                "message": mpu_status.get("message", ""),
                "last_error": mpu_status.get("last_error", ""),
            },
            "fall": sos_info,
            "sos_active": bool(sos_info.get("sos_active")),
            "sos_event": sos_info.get("sos_event"),
            "model": self.get_active_model_info(),
            "tracker": self.tracker.get_active_info(),
            "ultrasonic": us_data,
            "gps": gps_data,
            "obstacles": obstacles,
            "hardware": {
                "camera": cam_status,
                "ultrasonic": us_status,
                "gps": gps_status,
                "mpu6050": mpu_status,
                "vlm_button": self.vlm_button.get_status(),
            },
            "system": sys_metrics,
            "warnings": warnings,
            "degraded": len(warnings) > 0,
            "tts": {
                "speaker_volume": int(self.config_store.get("speaker_volume", 100)),
                "mode": self._audio_mode,
                "beep_interval_s": self._beep_interval_s,
                "last_id": self._last_tts_id,
                "last_text": self._last_tts_text,
                "last_ts": self._last_tts_ts,
                "last_priority": self._last_tts_priority,
                "hardware_played": self._last_tts_hw_played,
                "beep_hardware_played": bool(self._aplay_bin and os.path.exists(BEEP_WAV_PATH)),
                "backend": self._lazy_tts.active_backend_name(),
                "last_backend": self._last_tts_backend,
                "enabled": bool(self.config_store.get("tts_enabled", True)),
                "arbitration": self._audio_arbiter.get_snapshot(),
            },
            "sos": sos_info,
            "caregiver_last_message": self._last_caregiver_msg,
            "vlm": self.get_vlm_status(),
        }
