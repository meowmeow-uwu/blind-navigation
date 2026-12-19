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
import logging
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .config import (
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
from .model_registry import ModelRegistry, ModelSpec
from .tracker_manager import TrackerManager

logger = logging.getLogger("blindnav.engine")

if str(EDGE_DEVICE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DEVICE_DIR))

try:
    from core.fusion_engine import SensorFusionEngine
    from modules.decision.track_state_manager import TrackStateManager
    from modules.tracking.byte_tracker import TrackedItem
    HAS_EDGE_DECISION = True
except Exception as exc:
    SensorFusionEngine = None
    TrackStateManager = None
    TrackedItem = None
    HAS_EDGE_DECISION = False
    logger.warning("Could not import edge_device decision modules (%s); using built-in fallback.", exc)

BEEP_WAV_PATH = "/tmp/blindnav_short_beep.wav"


def _ensure_beep_wav() -> None:
    if os.path.exists(BEEP_WAV_PATH):
        return
    try:
        sr = 22050
        n = int(sr * 0.05)
        with wave.open(BEEP_WAV_PATH, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            for i in range(n):
                val = int(26000.0 * math.sin(2.0 * math.pi * 1400.0 * (i / sr)))
                f.writeframes(struct.pack("<h", val))
    except Exception:
        pass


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
    "electrical pole": "Cột điện",
    "pole": "Cột",
    "electrical box": "Tủ điện",
    "guard rail": "Lan can",
    "traffic cone": "Cọc chắn",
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
NON_OBSTACLE_CLASSES = {"road", "building", "pedestrian crosswalk", "traffic sign", "tree", "traffic light"}


def _vi_label(name: str) -> str:
    key = (name or "").strip().lower()
    return CLASS_VI_MAP.get(key, name)


def _lane_vi(lane: str) -> str:
    return {"left": "bên trái", "center": "trước mặt", "right": "bên phải"}.get(lane, "trước mặt")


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
            home_lat=cfg["home_lat"],
            home_lng=cfg["home_lng"],
            geofence_radius_m=cfg["geofence_radius_m"],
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
        self._last_auto_tts_ts: float = 0.0
        self._last_spoken_key: Tuple[str, str] = ("", "")
        self._last_spoken_key_ts: float = 0.0
        self._tts_queue: queue.Queue = queue.Queue(maxsize=3)
        self._tts_thread: Optional[threading.Thread] = None
        self._tts_proc: Optional[subprocess.Popen] = None
        self._tts_proc_lock = threading.Lock()
        self._speaker_bin: Optional[str] = shutil.which("espeak-ng") or shutil.which("espeak")
        _ensure_beep_wav()

        # Reuse real 2_edge_device decision & fusion engines
        self._edge_fusion_cfg = _load_edge_fusion_config()
        self._edge_fusion_cfg.setdefault("ultrasonic", {})["emergency_distance_m"] = float(cfg["emergency_distance_m"])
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
        self._last_valid_us_dist: Optional[float] = None
        self._last_valid_us_ts: float = 0.0
        self._cam_emg_streak: int = 0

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

        self._running = True
        self._tts_thread = threading.Thread(target=self._tts_worker, name="TtsWorker", daemon=True)
        self._tts_thread.start()
        self._thread = threading.Thread(target=self._loop, name="InferenceEngine", daemon=True)
        self._thread.start()
        self.events.log("SYSTEM", "INFO", "Pipeline AI & phần cứng đã sẵn sàng.")

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._tts_thread and self._tts_thread.is_alive():
            self._tts_thread.join(timeout=0.8)
        self.camera.stop()
        self.ultrasonic.stop()
        self.gps.stop()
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
            self._emergency_reason = f"Cảnh báo siêu âm tức thời: vật cản {distance_m:.2f} m"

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
        new_det = build_detector(
            spec,
            conf_thresh=conf_thresh,
            nms_thresh=nms_thresh,
            num_threads=num_threads,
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
        self.events.log("SYSTEM", "INFO", "Đang thử kết nối lại toàn bộ phần cứng (Camera, HC-SR04, GPS)...")
        cam = self.camera.reconnect()
        us = self.ultrasonic.reconnect()
        gps = self.gps.reconnect()
        return {"camera": cam, "ultrasonic": us, "gps": gps, "warnings": self.events.get_warnings()}

    def set_scenario(self, scenario: str, distance_m: Optional[float] = None) -> Dict[str, Any]:
        scn = (scenario or "normal").lower()
        self._active_scenario = scn
        if distance_m is not None:
            self.ultrasonic.set_simulated_distance(distance_m)
            self._active_scenario = "custom"
            self.events.log("HC-SR04", "INFO", f"Đặt khoảng cách siêu âm mô phỏng: {distance_m:.2f} m")
            return {"scenario": self._active_scenario, "distance_m": distance_m}

        if scn == "normal":
            self.ultrasonic.set_simulated_distance(2.35)
            self.gps.clear_simulated_override()
            self.events.log("SYSTEM", "INFO", "Kịch bản: Bình thường (2.35 m)")
        elif scn == "emergency":
            self.ultrasonic.set_simulated_distance(0.62)
            self.events.log("HC-SR04", "WARN", "Kịch bản mô phỏng: Vật cản nguy hiểm 0.62 m")
        elif scn == "invisible":
            self.ultrasonic.set_simulated_distance(0.78)
            self.events.log("HC-SR04", "WARN", "Kịch bản mô phỏng: Vật cản vô hình/kính 0.78 m")
        elif scn == "geofence":
            self.gps.set_simulated_location(self.gps.home_lat + 0.0028, self.gps.home_lng + 0.0019, speed_mps=1.2)
            self.events.log("GPS", "WARN", "Kịch bản mô phỏng: Người dùng rời khỏi vùng an toàn")
        else:
            raise ValueError(f"Kịch bản không hợp lệ: {scenario}")
        return {"scenario": scn}

    def _preempt_speech(self) -> None:
        with self._tts_proc_lock:
            if self._tts_proc is not None and self._tts_proc.poll() is None:
                try:
                    self._tts_proc.terminate()
                except Exception:
                    pass
                self._tts_proc = None

    def _play_local_beep(self) -> None:
        if not os.path.exists(BEEP_WAV_PATH):
            return
        player = shutil.which("aplay") or shutil.which("afplay")
        if not player:
            return
        cmd = [player, "-q", BEEP_WAV_PATH] if player.endswith("aplay") else [player, "-q", "1", BEEP_WAV_PATH]
        threading.Thread(
            target=lambda: subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False),
            daemon=True,
        ).start()

    def _tts_worker(self) -> None:
        """Single-worker queue (zero overlap, preemptable by emergency — matches audio_manager.py)."""
        while self._running:
            try:
                text, lang, is_priority = self._tts_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if self._emergency and not is_priority:
                continue
            if not self._speaker_bin:
                self._speaker_bin = shutil.which("espeak-ng") or shutil.which("espeak")
            if not self._speaker_bin:
                continue
            proc = None
            with self._tts_proc_lock:
                try:
                    self._tts_proc = subprocess.Popen(
                        [self._speaker_bin, "-v", lang, "-s", "175", text],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    proc = self._tts_proc
                except Exception as exc:
                    self._tts_proc = None
                    self.events.log("AUDIO_TTS", "WARN", f"Lỗi phát loa ({exc}).")
            if proc is not None:
                try:
                    proc.wait(timeout=4.0)
                except Exception:
                    self._preempt_speech()
                with self._tts_proc_lock:
                    if self._tts_proc is proc:
                        self._tts_proc = None

    def speak_tts(self, text: str, *, priority: str = "normal", auto: bool = False) -> Dict[str, Any]:
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "message": "Nội dung TTS trống."}
        now = time.time()
        is_prio = (priority in ("priority", "emergency"))
        with self._state_lock:
            self._last_tts_id += 1
            self._last_tts_text = clean
            self._last_tts_ts = now
            self._last_tts_priority = priority
            tts_id = self._last_tts_id

        lang = str(self.config_store.get("language", "vi") or "vi")
        spoken = False
        if self._speaker_bin:
            if is_prio:
                self._preempt_speech()
                while not self._tts_queue.empty():
                    try:
                        self._tts_queue.get_nowait()
                    except queue.Empty:
                        break
            try:
                self._tts_queue.put_nowait((clean, lang, is_prio))
                spoken = True
            except queue.Full:
                pass
        self._last_tts_hw_played = spoken

        if not auto:
            if spoken:
                self.events.log("AUDIO_TTS", "INFO", f"Phát loa ({self._speaker_bin}): \"{clean}\"")
            else:
                self.events.log("AUDIO_TTS", "INFO", f"Gửi TTS lên trình duyệt: \"{clean}\"")
        return {"ok": True, "id": tts_id, "text": clean, "priority": priority, "hardware_played": spoken}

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
        if any_emg:
            d = us_dist if (us_dist is not None and us_dist > 0) else 0.7
            interval = max(0.14, min(0.55, 0.12 + d * 0.40))
            self._audio_mode = "emergency"
            self._beep_interval_s = round(interval, 2)
            self._preempt_speech()
            if now - self._last_beep_ts >= interval:
                self._last_beep_ts = now
                self._play_local_beep()
            return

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

        # Pick ONLY the single highest-priority obstacle needing announcement
        for obs in actionable:
            tid = int(obs["track_id"])
            dist_val = obs.get("distance_m")
            dist_for_mem = float(dist_val) if dist_val is not None else 2.0
            risk = float(obs.get("risk_score", 0.5))
            trk = track_by_id.get(tid)

            # Silent Tracking check (byte_tracker.TrackedItem.should_reannounce)
            if trk is not None and hasattr(trk, "should_reannounce"):
                if not trk.should_reannounce(dist_for_mem):
                    continue
            elif self._track_state_mgr is not None:
                if not self._track_state_mgr.should_alert(tid, risk):
                    continue

            # Extra anti-spam guard when tracker is raw_yolo (new ID every frame)
            cls_vi = _vi_label(obs["class_name"])
            lane_vi = _lane_vi(obs.get("lane", "center"))
            key = (cls_vi, lane_vi)
            if self.tracker.tracker_id == "raw_yolo" and key == self._last_spoken_key and (now - self._last_spoken_key_ts < 6.0):
                continue

            # Short 1-2 word keyword format from 2_edge_device/modules/audio/audio_manager.py
            phrase = f"{cls_vi} {lane_vi}"
            self._last_auto_tts_ts = now
            self._last_spoken_key = key
            self._last_spoken_key_ts = now
            self._audio_mode = "guidance"
            if trk is not None and hasattr(trk, "mark_announced"):
                trk.mark_announced(dist_for_mem)
            if self._track_state_mgr is not None:
                self._track_state_mgr.should_alert(tid, risk)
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
        if "emergency_distance_m" in clean:
            self.ultrasonic.set_emergency_distance(float(clean["emergency_distance_m"]))
            if self._fusion_engine is not None:
                self._fusion_engine.emergency_distance_m = float(clean["emergency_distance_m"])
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
        if "tts_cooldown_s" in clean and self._track_state_mgr is not None:
            self._track_state_mgr.cooldown_seconds = max(2.5, float(clean["tts_cooldown_s"]))
        if "geofence_radius_m" in clean or "home_lat" in clean or "home_lng" in clean:
            self.gps.set_home(
                lat=clean.get("home_lat"),
                lng=clean.get("home_lng"),
                radius_m=clean.get("geofence_radius_m"),
            )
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
        while self._running:
            t_start = time.perf_counter()
            cfg = self.config_store.get_all()
            target_fps = max(2, min(25, int(cfg.get("target_stream_fps", 12))))
            min_interval = 1.0 / float(target_fps)

            try:
                frame, _fid, _ts = self.camera.read_latest()
                if frame is None:
                    time.sleep(0.05)
                    continue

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

                # Prune stale EMA cache
                if len(self._track_dist_ema) > 80:
                    active_ids = {int(t.track_id) for t in tracked_items}
                    self._track_dist_ema = {k: v for k, v in self._track_dist_ema.items() if k in active_ids}

                def smooth_cam_dist(tid: int, bbox: Tuple[int, int, int, int]) -> float:
                    raw = _estimate_distance_pinhole(bbox, img_w, img_h)
                    prev = self._track_dist_ema.get(tid)
                    val = raw if prev is None else (0.72 * prev + 0.28 * raw)
                    self._track_dist_ema[tid] = val
                    return round(val, 2)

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
                        lane = _classify_lane(bbox, img_w)
                        area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                        if lane == "center":
                            center_candidates.append((area, int(trk.track_id)))
                    center_candidates.sort(key=lambda x: x[0], reverse=True)
                    us_target_tid = center_candidates[0][1] if (center_candidates and eff_us is not None) else None

                    if eff_us is not None and eff_us < 1.8 and not center_candidates:
                        obstacles.append({
                            "track_id": -1,
                            "class_name": "vật cản",
                            "confidence": 1.0,
                            "bbox": [int(img_w * 0.30), int(img_h * 0.25), int(img_w * 0.70), int(img_h * 0.85)],
                            "lane": "center",
                            "distance_m": round(eff_us, 2),
                            "risk_score": 0.95 if eff_us < emg_thresh else 0.75,
                            "is_emergency": eff_us < emg_thresh,
                            "source": "ultrasonic_only",
                        })

                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        lane = _classify_lane(bbox, img_w)
                        tid = int(trk.track_id)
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
                        lane = _classify_lane(bbox, img_w)
                        tid = int(trk.track_id)
                        dist = smooth_cam_dist(tid, bbox)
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

                else:  # auto_fusion (prefer HC-SR04 with hold window + smoothed/debounced camera fallback)
                    eff_us = held_us_dist if raw_us_dist is None else float(raw_us_dist)
                    if eff_us is not None and eff_us < emg_thresh:
                        any_emg = True
                        emg_reason = f"Vật cản siêu âm ở {eff_us:.2f} m"
                        self._cam_emg_streak = 0

                    center_candidates = []
                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        lane = _classify_lane(bbox, img_w)
                        est_d = smooth_cam_dist(int(trk.track_id), bbox)
                        if lane == "center":
                            center_candidates.append((est_d, int(trk.track_id)))
                    center_candidates.sort(key=lambda x: x[0])
                    us_target_tid = center_candidates[0][1] if (center_candidates and eff_us is not None) else None

                    if eff_us is not None and eff_us < 1.8 and not center_candidates:
                        obstacles.append({
                            "track_id": -1,
                            "class_name": "vật cản",
                            "confidence": 1.0,
                            "bbox": [int(img_w * 0.30), int(img_h * 0.25), int(img_w * 0.70), int(img_h * 0.85)],
                            "lane": "center",
                            "distance_m": round(eff_us, 2),
                            "risk_score": 0.94 if eff_us < emg_thresh else 0.74,
                            "is_emergency": eff_us < emg_thresh,
                            "source": "ultrasonic_only",
                        })

                    cam_emg_cand = False
                    cam_emg_msg = ""
                    for trk in tracked_items:
                        bbox = tuple(int(v) for v in trk.bbox)
                        lane = _classify_lane(bbox, img_w)
                        tid = int(trk.track_id)
                        est_d = self._track_dist_ema.get(tid) or smooth_cam_dist(tid, bbox)
                        if tid == us_target_tid and eff_us is not None:
                            dist = round(eff_us, 2)
                            src = "fused_us+cam" if raw_us_dist is not None else "us_hold"
                            is_emg = (eff_us < emg_thresh)
                        else:
                            dist = est_d
                            src = "camera_only"
                            # Only allow camera to warn emergency when ultrasonic has NO valid reading at all
                            is_emg = (eff_us is None and dist < emg_thresh and lane == "center")
                            if is_emg and not cam_emg_cand:
                                cam_emg_cand = True
                                cam_emg_msg = f"{_vi_label(trk.class_name)} {_lane_vi(lane)} (~{dist:.2f} m, dự phòng camera)"
                        risk = _compute_risk_score(dist, trk.class_name, bbox, img_w)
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
                    us_dist=us_dist,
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
                    self._emergency_reason = emg_reason
                self.events.clear_warning("engine.loop")

                # 6. Exact 2_edge_device 3-tier Silent-Tracking Audio Policy
                us_for_audio = None if dmode == "camera_only" else raw_us_dist
                self._run_edge_audio_policy(obstacles, tracked_items, any_emg, us_for_audio, emg_thresh)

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
            dist_lbl = f" {dm:.2f}m" if dm is not None else ""
            label = f"{tid_lbl}{obs['class_name']}{dist_lbl}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
            cv2.putText(out, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (10, 14, 22), 1, cv2.LINE_AA)

        # HUD top bar
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, 30), (10, 14, 24), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
        mdl_lbl = f"{spec.family} {spec.runtime.upper()} {spec.imgsz}" if spec else "NO MODEL"
        trk_lbl = self.tracker.tracker_id
        dm_tag = {"ultrasonic_only": "US", "camera_only": "CAM", "auto_fusion": "AUTO"}.get(self._distance_mode, "US")
        us_lbl = f"{us_dist:.2f}m" if us_dist is not None else "--"
        hud = f"{mdl_lbl} | {trk_lbl} | {fps:.1f} FPS ({inf_ms:.0f}ms) | [{dm_tag}] US {us_lbl}"
        cv2.putText(out, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 240, 255), 1, cv2.LINE_AA)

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
        us_status = self.ultrasonic.get_status()
        gps_status = self.gps.get_status()
        sys_metrics = self.sys_mon.get_metrics()
        warnings = self.events.get_warnings()

        return {
            "timestamp": time.time(),
            "device_name": self.config_store.get("device_name", "BlindNav-Pi4-01"),
            "scenario": self._active_scenario,
            "emergency": emergency,
            "emergency_reason": emg_reason,
            "geofence_breach": gps_data["geofence_breach"],
            "unacked_alerts": unacked,
            "fps": round(self._fps_ema, 1),
            "distance_mode": self._distance_mode,
            "model": self.get_active_model_info(),
            "tracker": self.tracker.get_active_info(),
            "ultrasonic": us_data,
            "gps": gps_data,
            "obstacles": obstacles,
            "hardware": {
                "camera": cam_status,
                "ultrasonic": us_status,
                "gps": gps_status,
            },
            "system": sys_metrics,
            "warnings": warnings,
            "degraded": len(warnings) > 0,
            "tts": {
                "mode": self._audio_mode,
                "beep_interval_s": self._beep_interval_s,
                "last_id": self._last_tts_id,
                "last_text": self._last_tts_text,
                "last_ts": self._last_tts_ts,
                "last_priority": self._last_tts_priority,
                "hardware_played": self._last_tts_hw_played,
                "enabled": bool(self.config_store.get("tts_enabled", True)),
            },
        }
