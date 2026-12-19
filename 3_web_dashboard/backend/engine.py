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
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    DEFAULT_CLASS_DANGER_WEIGHTS,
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

# Vietnamese obstacle names covering BOTH ROD-25 and COCO-80 labels
CLASS_VI_MAP: Dict[str, str] = {
    "person": "người",
    "bike": "xe đạp",
    "bicycle": "xe đạp",
    "car": "ô tô",
    "motorcycle": "xe máy",
    "bus": "xe buýt",
    "truck": "xe tải",
    "train": "tàu",
    "stairs": "cầu thang",
    "manhole": "hố ga",
    "electrical pole": "cột điện",
    "pole": "cột điện",
    "electrical box": "tủ điện",
    "guard rail": "lan can",
    "traffic cone": "cọc giao thông",
    "teraffic barrel": "thùng chắn",
    "traffic sign": "biển báo",
    "traffic light": "đèn giao thông",
    "fire hydrant": "trụ cứu hỏa",
    "dustbin": "thùng rác",
    "bench": "băng ghế",
    "chair": "ghế",
    "couch": "ghế sofa",
    "dining table": "bàn",
    "bed": "giường",
    "plant pot": "chậu cây",
    "potted plant": "chậu cây",
    "bicycle rack": "giá xe đạp",
    "tree": "cây",
    "dog": "chó",
    "cat": "mèo",
    "backpack": "ba lô",
    "suitcase": "vali",
    "umbrella": "ô dù",
    "bottle": "chai nước",
    "cup": "ly",
    "vật cản (siêu âm)": "vật cản",
}

NON_OBSTACLE_CLASSES = {"road", "building", "pedestrian crosswalk"}


def _vi_label(name: str) -> str:
    key = (name or "").strip().lower()
    return CLASS_VI_MAP.get(key, name)


def _lane_vi(lane: str) -> str:
    return {"left": "bên trái", "center": "phía trước", "right": "bên phải"}.get(lane, "phía trước")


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
        self._last_auto_tts_ts: float = 0.0
        self._last_auto_emg_ts: float = 0.0
        self._announced_tracks: Dict[int, Tuple[float, float]] = {}  # track_id -> (ts, dist_m)
        self._tts_queue: queue.Queue = queue.Queue(maxsize=4)
        self._tts_thread: Optional[threading.Thread] = None
        self._speaker_bin: Optional[str] = shutil.which("espeak-ng") or shutil.which("espeak")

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

    def _on_ultrasonic_emergency(self, distance_m: float) -> None:
        # Lightweight non-blocking callback for <30ms emergency flagging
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

    def _tts_worker(self) -> None:
        """Single-worker queue so hardware speaker never overlaps two phrases."""
        while self._running:
            try:
                item = self._tts_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            text, lang = item
            if not self._speaker_bin:
                self._speaker_bin = shutil.which("espeak-ng") or shutil.which("espeak")
            if not self._speaker_bin:
                continue
            try:
                # For Vietnamese espeak-ng uses -v vi, fallback safely if voice fails
                cmd = [self._speaker_bin, "-v", lang, "-s", "165", text]
                subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=6,
                    check=False,
                )
            except Exception as exc:
                self.events.log("AUDIO_TTS", "WARN", f"Lỗi phát loa ({exc}).")

    def speak_tts(self, text: str, *, priority: str = "normal", auto: bool = False) -> Dict[str, Any]:
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "message": "Nội dung TTS trống."}
        now = time.time()
        with self._state_lock:
            self._last_tts_id += 1
            self._last_tts_text = clean
            self._last_tts_ts = now
            self._last_tts_priority = priority
            tts_id = self._last_tts_id

        lang = str(self.config_store.get("language", "vi") or "vi")
        spoken = False
        if self._speaker_bin:
            if priority == "emergency":
                # Flush stale queued normal messages before emergency alert
                while not self._tts_queue.empty():
                    try:
                        self._tts_queue.get_nowait()
                    except queue.Empty:
                        break
            try:
                self._tts_queue.put_nowait((clean, lang))
                spoken = True
            except queue.Full:
                try:
                    self._tts_queue.get_nowait()
                    self._tts_queue.put_nowait((clean, lang))
                    spoken = True
                except Exception:
                    pass
        self._last_tts_hw_played = spoken

        if spoken:
            if not auto:
                self.events.log("AUDIO_TTS", "INFO", f"Phát loa ({self._speaker_bin}): \"{clean}\"")
        else:
            if not auto:
                self.events.log(
                    "AUDIO_TTS",
                    "WARN",
                    f"Chưa cài espeak/espeak-ng trên thiết bị. Đã đẩy TTS lên trình duyệt: \"{clean}\"",
                )
        return {"ok": True, "id": tts_id, "text": clean, "priority": priority, "hardware_played": spoken}

    def _maybe_announce_obstacles(self, obstacles: List[Dict[str, Any]], any_emg: bool, us_dist: Optional[float], emg_thresh: float) -> None:
        if not bool(self.config_store.get("tts_enabled", True)):
            return
        now = time.time()
        emg_cd = float(self.config_store.get("emergency_tts_cooldown_s", 1.5))
        norm_cd = float(self.config_store.get("tts_cooldown_s", 2.8))

        # Prune stale track history (>20s)
        if len(self._announced_tracks) > 60:
            self._announced_tracks = {k: v for k, v in self._announced_tracks.items() if now - v[0] < 20.0}

        # Filter to actionable obstacles
        candidates = [
            o for o in obstacles
            if (o.get("class_name", "").lower() not in NON_OBSTACLE_CLASSES)
            and (o.get("distance_m") is None or float(o["distance_m"]) <= 4.0)
        ]
        if not candidates:
            if any_emg and us_dist is not None and (now - self._last_auto_emg_ts >= emg_cd):
                self._last_auto_emg_ts = now
                self.speak_tts(f"Dừng lại! Vật cản {us_dist:.1f} mét", priority="emergency", auto=True)
            return

        top = candidates[0]
        vi_name = _vi_label(top["class_name"])
        dist = float(top.get("distance_m") or 2.0)
        lane = top.get("lane", "center")
        tid = int(top.get("track_id", -1))

        # Emergency speech interrupts normal cooldown
        if any_emg or (dist < emg_thresh and lane == "center"):
            if now - self._last_auto_emg_ts >= emg_cd:
                self._last_auto_emg_ts = now
                self._announced_tracks[tid] = (now, dist)
                msg = f"Dừng lại! Có {vi_name} {_lane_vi(lane)} {dist:.1f} mét"
                self.speak_tts(msg, priority="emergency", auto=True)
            return

        # Normal guidance cooldown
        if now - self._last_auto_tts_ts < norm_cd:
            return

        prev = self._announced_tracks.get(tid)
        # Speak if new track, or moved significantly closer (>=0.6m), or >8s elapsed
        should_speak = (
            prev is None
            or (prev[1] - dist >= 0.6)
            or (now - prev[0] >= 8.0)
        )
        if not should_speak:
            return

        self._last_auto_tts_ts = now
        self._announced_tracks[tid] = (now, dist)

        if lane == "center":
            has_left = any(o.get("lane") == "left" for o in candidates[1:])
            has_right = any(o.get("lane") == "right" for o in candidates[1:])
            if not has_right:
                msg = f"Có {vi_name} phía trước {dist:.1f} mét, né sang phải"
            elif not has_left:
                msg = f"Có {vi_name} phía trước {dist:.1f} mét, né sang trái"
            else:
                msg = f"Chú ý {vi_name} chắn phía trước {dist:.1f} mét"
        else:
            msg = f"Có {vi_name} {_lane_vi(lane)} {dist:.1f} mét"

        self.speak_tts(msg, priority="normal", auto=True)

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
        if any(k in clean for k in ("ultrasonic_trig_pin", "ultrasonic_echo_pin", "ultrasonic_poll_rate_hz")):
            self.ultrasonic.set_pins(
                trig_pin=int(updated.get("ultrasonic_trig_pin", 27)),
                echo_pin=int(updated.get("ultrasonic_echo_pin", 17)),
                poll_rate_hz=int(updated.get("ultrasonic_poll_rate_hz", 15)),
            )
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

                # 3. Ultrasonic reading & fusion
                us_data = self.ultrasonic.get_reading()
                us_dist = us_data.get("distance_m")
                emg_thresh = float(us_data.get("emergency_distance_m", 1.0))

                obstacles: List[Dict[str, Any]] = []
                any_emg = False
                emg_reason = ""

                if us_dist is not None and us_dist < emg_thresh:
                    any_emg = True
                    emg_reason = f"Vật cản siêu âm ở {us_dist:.2f} m"

                # Determine which tracked object is closest in center cone (for ultrasonic assignment)
                center_candidates = []
                for trk in tracked_items:
                    bbox = tuple(int(v) for v in trk.bbox)
                    lane = _classify_lane(bbox, img_w)
                    est_d = _estimate_distance_pinhole(bbox, img_w, img_h)
                    if lane == "center":
                        center_candidates.append((est_d, trk.track_id))
                center_candidates.sort(key=lambda x: x[0])
                us_target_tid = center_candidates[0][1] if (center_candidates and us_dist is not None) else None

                # Invisible/glass obstacle check if ultrasonic sees close object but camera sees nothing in center
                if us_dist is not None and us_dist < 1.8 and not center_candidates:
                    obstacles.append({
                        "track_id": -1,
                        "class_name": "vật cản (siêu âm)",
                        "confidence": 1.0,
                        "bbox": [int(img_w * 0.30), int(img_h * 0.25), int(img_w * 0.70), int(img_h * 0.85)],
                        "lane": "center",
                        "distance_m": round(us_dist, 2),
                        "risk_score": 0.94 if us_dist < emg_thresh else 0.74,
                        "is_emergency": us_dist < emg_thresh,
                        "source": "ultrasonic_only",
                    })

                for trk in tracked_items:
                    bbox = tuple(int(v) for v in trk.bbox)
                    lane = _classify_lane(bbox, img_w)
                    est_d = _estimate_distance_pinhole(bbox, img_w, img_h)
                    if trk.track_id == us_target_tid and us_dist is not None:
                        dist = round(us_dist, 2)
                        src = "fused_us+cam"
                    else:
                        dist = est_d
                        src = "camera_only"
                    risk = _compute_risk_score(dist, trk.class_name, bbox, img_w)
                    is_emg = (dist < emg_thresh and lane == "center")
                    if is_emg:
                        any_emg = True
                        if not emg_reason:
                            emg_reason = f"{trk.class_name} ở làn giữa ({dist:.2f} m)"
                    obstacles.append({
                        "track_id": int(trk.track_id),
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

                # 6. Auto voice navigation (browser Web Speech + Pi speaker queue)
                self._maybe_announce_obstacles(obstacles, any_emg, us_dist, emg_thresh)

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
        entry = {
            "id": self._alert_seq,
            "ts": time.strftime("%H:%M:%S"),
            "class_name": top_obs["class_name"],
            "confidence": top_obs["confidence"],
            "distance_m": top_obs["distance_m"],
            "lane": top_obs["lane"],
            "risk_score": top_obs["risk_score"],
            "source": top_obs["source"],
            "level": "dng" if top_obs["is_emergency"] else "wrn",
            "message": f"Phát hiện {top_obs['class_name']} ở cự ly {top_obs['distance_m']:.2f} m (làn {top_obs['lane']})",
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
            label = f"{tid_lbl}{obs['class_name']} {obs['distance_m']:.2f}m"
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
        us_lbl = f"{us_dist:.2f}m" if us_dist is not None else "--"
        hud = f"{mdl_lbl} | {trk_lbl} | {fps:.1f} FPS ({inf_ms:.0f}ms) | US {us_lbl}"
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
                "last_id": self._last_tts_id,
                "last_text": self._last_tts_text,
                "last_ts": self._last_tts_ts,
                "last_priority": self._last_tts_priority,
                "hardware_played": self._last_tts_hw_played,
                "enabled": bool(self.config_store.get("tts_enabled", True)),
            },
        }
