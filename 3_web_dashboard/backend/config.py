"""
config.py - Cấu hình trung tâm cho BlindNav Edge Backend (Raspberry Pi 4 & PC)
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("blindnav.config")

BACKEND_DIR = Path(__file__).resolve().parent
DASHBOARD_DIR = BACKEND_DIR.parent
FRONTEND_DIR = DASHBOARD_DIR / "frontend"
BLIND_NAV_ROOT = DASHBOARD_DIR.parent
WORKSPACE_ROOT = BLIND_NAV_ROOT.parent

MODEL_DEV_DIR = BLIND_NAV_ROOT / "1_model_development"
EDGE_DEVICE_DIR = BLIND_NAV_ROOT / "2_edge_device"

RUNTIME_CONFIG_PATH = BACKEND_DIR / "runtime_config.json"


def _load_env_files() -> None:
    for env_path in (DASHBOARD_DIR / ".env", BLIND_NAV_ROOT / ".env"):
        if not env_path.exists():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except Exception as exc:
            logger.warning("Failed to read %s (%s)", env_path, exc)


_load_env_files()

DEFAULT_FALLBACK_VIDEOS: list[Path] = [
    MODEL_DEV_DIR / "assets" / "benchmark_video" / "walking_scene.mp4",
    WORKSPACE_ROOT / "example.mp4",
]

ROD_CLASSES: list[str] = [
    "Bike",
    "Building",
    "Car",
    "Person",
    "Stairs",
    "Traffic sign",
    "Electrical Pole",
    "Road",
    "Motorcycle",
    "Dustbin",
    "Dog",
    "Manhole",
    "Tree",
    "Guard rail",
    "Pedestrian crosswalk",
    "Truck",
    "Bus",
    "Bench",
    "Traffic Cone",
    "Fire hydrant",
    "Teraffic Barrel",
    "Plant Pot",
    "Electrical Box",
    "Chair",
    "Bicycle Rack",
]

ROD_29_CLASSES: list[str] = [
    *ROD_CLASSES,
    "Board",         # 25
    "Door",          # 26
    "Road Barrier",  # 27
    "Table",         # 28
]

COCO_CLASSES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

DEFAULT_CLASS_DANGER_WEIGHTS: dict[str, float] = {
    "stairs": 0.95,
    "car": 0.95,
    "bus": 0.95,
    "truck": 0.95,
    "motorcycle": 0.90,
    "bicycle": 0.80,
    "bike": 0.80,
    "manhole": 0.88,
    "road barrier": 0.80,
    "guard rail": 0.72,
    "electrical pole": 0.80,
    "pole": 0.80,
    "traffic cone": 0.65,
    "teraffic barrel": 0.70,
    "person": 0.75,
    "dog": 0.70,
    "fire hydrant": 0.65,
    "door": 0.65,
    "table": 0.60,
    "board": 0.55,
    "dustbin": 0.55,
    "bench": 0.55,
    "chair": 0.50,
    "couch": 0.50,
    "dining table": 0.45,
    "electrical box": 0.60,
    "bicycle rack": 0.60,
    "plant pot": 0.45,
    "tree": 0.60,
    "building": 0.25,
    "road": 0.20,
    "pedestrian crosswalk": 0.20,
    "traffic sign": 0.35,
    "default": 0.50,
}

# Per-class confidence thresholds (Task 3 - Section 2.2):
# - Lower for dangerous / small classes to boost Recall
# - Higher for noisy / easily-confused background classes to reduce False Positives
DEFAULT_PER_CLASS_CONF: dict[str, float] = {
    "person": 0.45,
    "car": 0.55,
    "motorcycle": 0.48,
    "stairs": 0.55,
    "manhole": 0.45,
    "electrical pole": 0.45,
    "pole": 0.45,
    "bike": 0.45,
    "bicycle": 0.45,
    "dog": 0.45,
    "guard rail": 0.45,
    "road barrier": 0.45,
    "door": 0.48,
    "table": 0.48,
    "board": 0.48,
    "dustbin": 0.48,
    "tree": 0.50,
    "chair": 0.48,
    "plant pot": 0.50,
    "potted plant": 0.50,
    "road": 0.55,
    "building": 0.55,
    "bench": 0.48,
    "pedestrian crosswalk": 0.48,
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "device_name": os.getenv("BLINDNAV_DEVICE_NAME", "BlindNav-Pi4-01"),
    "model_id": os.getenv("BLINDNAV_MODEL_ID", "ncnn_yolo26n_rod29_320_fp32"),
    "tracker_id": os.getenv("BLINDNAV_TRACKER_ID", "edge_bytetrack"),
    "conf_threshold": 0.50,
    "per_class_conf_enabled": True,
    "per_class_conf": dict(DEFAULT_PER_CLASS_CONF),
    "nms_threshold": 0.45,
    "num_threads": 4,
    "tracker_max_age": 12,
    "tracker_min_hits": 2,
    "tracker_iou_threshold": 0.25,
    "camera_device_id": int(os.getenv("BLINDNAV_CAMERA_ID", "0")),
    "camera_width": 640,
    "camera_height": 480,
    "camera_fps": 30,
    "camera_fallback_video": False,
    "ultrasonic_trig_pin": int(os.getenv("BLINDNAV_US_TRIG", "27")),
    "ultrasonic_echo_pin": int(os.getenv("BLINDNAV_US_ECHO", "17")),
    "ultrasonic_beam_angle_deg": 30.0,
    "ultrasonic_poll_rate_hz": 15,
    "emergency_distance_m": 1.0,
    # Distance source mode: "ultrasonic_only" | "camera_only" | "auto_fusion"
    "distance_mode": os.getenv("BLINDNAV_DISTANCE_MODE", "ultrasonic_only"),
    "gps_port": os.getenv("BLINDNAV_GPS_PORT", "auto"),
    "gps_baudrate": int(os.getenv("BLINDNAV_GPS_BAUD", "9600")),
    # Fall detection thresholds (MPU-6050 4-stage FSM — editable live from Dashboard Settings)
    "fall_free_fall_g": 0.58,
    "fall_free_fall_ms": 40,
    "fall_impact_g": 1.65,
    "fall_strong_impact_g": 2.0,
    "fall_tilt_change_deg": 30.0,
    "fall_still_acc_tol_g": 0.38,
    "fall_still_gyro_dps": 45.0,
    "fall_still_confirm_s": 0.55,
    "fall_sos_countdown_s": 10.0,
    "fall_detect_mode": os.getenv("BLINDNAV_FALL_MODE", "hybrid"),
    "fall_ml_threshold": float(os.getenv("BLINDNAV_FALL_ML_THR", "0.50")),
    "fall_ml_consec_hits": int(os.getenv("BLINDNAV_FALL_ML_HITS", "2")),
    "fall_ml_stride_s": float(os.getenv("BLINDNAV_FALL_ML_STRIDE", "0.50")),
    "fall_ml_model_path": "",
    "fall_ml_scaler_path": "",
    "fall_ml_axis_path": "",
    "imu_box_height_m": 1.0,
    "imu_vert_sign": 1,
    "fall_low_height_enabled": True,
    "fall_low_height_m": 0.65,
    "fall_low_height_confirm_s": 0.6,
    "language": "vi",
    # TTS (Task 3): strictly ONE natural native Vietnamese female voice (HoaiMyNeural):
    # Tier 1: pre-generated audio_cache/vi/*.wav (< 10ms, 100% offline, native Vietnamese!)
    # Tier 2: Piper offline (if installed) or edge-tts (vi-VN-HoaiMyNeural) + lazy MD5 cache
    # Tier 3: espeak-ng vi+f3 only as last-resort fallback when no WAV cache/Piper/Internet exists
    "tts_backend": os.getenv("BLINDNAV_TTS_BACKEND", "piper"),
    "tts_voice": os.getenv("BLINDNAV_TTS_VOICE", "vi+f3"),
    "tts_edge_voice": os.getenv("BLINDNAV_TTS_EDGE_VOICE", "vi-VN-HoaiMyNeural"),
    "tts_edge_pitch": os.getenv("BLINDNAV_TTS_EDGE_PITCH", "+0Hz"),
    "tts_edge_rate": os.getenv("BLINDNAV_TTS_EDGE_RATE", "+5%"),
    "tts_piper_model": os.getenv("BLINDNAV_PIPER_MODEL", ""),
    "tts_pitch": int(os.getenv("BLINDNAV_TTS_PITCH", "70")),
    "tts_use_wav_cache": True,
    "tts_lazy_cache_enabled": True,
    # Camera calibration defaults (Task 3 - Section 4.2)
    "camera_fx": float(os.getenv("BLINDNAV_CAM_FX", "480.0")),
    "camera_fy": float(os.getenv("BLINDNAV_CAM_FY", "480.0")),
    "camera_height_m": float(os.getenv("BLINDNAV_CAM_HEIGHT_M", "1.45")),
    "camera_tilt_deg": float(os.getenv("BLINDNAV_CAM_TILT_DEG", "5.0")),
    # VLM Scene Description (OpenRouter free vision or Ollama LAN — OFF until user clicks toggle button)
    # NOTE: OPENROUTER_API_KEY is read directly from environment, never persisted to runtime_config.json.
    "vlm_provider": os.getenv("BLINDNAV_VLM_PROVIDER", "openrouter"),
    "vlm_url": os.getenv(
        "BLINDNAV_VLM_URL",
        os.getenv("BLINDNAV_OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions"),
    ),
    "vlm_model": os.getenv("BLINDNAV_VLM_MODEL", "google/gemma-4-26b-a4b-it:free"),
    "vlm_max_size": int(os.getenv("BLINDNAV_VLM_MAX_SIZE", "448")),
    "vlm_timeout_s": float(os.getenv("BLINDNAV_VLM_TIMEOUT_S", "12.0")),
    "vlm_keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
    "vlm_button_pin": int(os.getenv("BLINDNAV_VLM_BUTTON_PIN", "12")),
    "speaker_volume": 100,
    "tts_enabled": True,
    "tts_cooldown_s": 8.0,
    "semantic_cooldown_s": 10.0,
    "phrase_cooldown_s": 8.0,
    "emergency_tts_cooldown_s": 1.5,
    "target_stream_fps": 12,
    "jpeg_quality": 72,
    "log_retention_days": 30,
    "alert_cooldown_s": 5.0,
}


class RuntimeConfigStore:
    """Persists dashboard settings cleanly to runtime_config.json."""

    def __init__(self, path: Path = RUNTIME_CONFIG_PATH):
        self.path = path
        self._lock = threading.RLock()
        self._data: dict[str, Any] = dict(DEFAULT_SETTINGS)
        self.load()

    def load(self) -> dict[str, Any]:
        with self._lock:
            self._data = dict(DEFAULT_SETTINGS)
            if self.path.exists():
                try:
                    loaded = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        self._data.update(loaded)
                except Exception as exc:
                    logger.warning("Failed to load runtime_config.json (%s); using defaults.", exc)
            return dict(self._data)

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._data.update(patch)
            self._save_unlocked()
            return dict(self._data)

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._data = dict(DEFAULT_SETTINGS)
            self._save_unlocked()
            return dict(self._data)

    def _save_unlocked(self) -> None:
        try:
            self.path.write_text(
                json.dumps(self._data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Could not persist runtime_config.json: %s", exc)


def get_fallback_video_path() -> str:
    env_video = os.getenv("BLINDNAV_FALLBACK_VIDEO", "").strip()
    if env_video and Path(env_video).exists():
        return env_video
    for p in DEFAULT_FALLBACK_VIDEOS:
        if p.exists():
            return str(p)
    return ""
