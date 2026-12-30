"""
camera.py - Quản lý Camera chống crash (Zero-latency + Fallback Video / Standby Frame)
======================================================================================
- Tự động dò camera thật (`/dev/videoX`).
- Nếu không có camera hoặc mất kết nối giữa chừng -> phát WARNING rõ ràng, KHÔNG crash,
  tự chuyển sang phát lặp video mẫu (`walking_scene.mp4` / `example.mp4`) hoặc ảnh Standby.
- Hỗ trợ chuyển nguồn trực tiếp từ Dashboard (`auto`, `device`, `video`, `standby`) và `reconnect()`.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from ..config import get_fallback_video_path
from ..exceptions import EventLogger


def _make_error_frame(width: int = 640, height: int = 480, message: str = "LOI CAMERA") -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (16, 14, 28)
    cx, cy = width // 2, height // 2 - 18
    cv2.circle(frame, (cx, cy), 44, (68, 68, 239), 2)
    cv2.line(frame, (cx - 20, cy - 20), (cx + 20, cy + 20), (68, 68, 239), 3)
    cv2.line(frame, (cx + 20, cy - 20), (cx - 20, cy + 20), (68, 68, 239), 3)
    cv2.putText(frame, "CAMERA ERROR", (cx - 102, cy + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (120, 120, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, message[:52], (max(20, cx - 220), cy + 106),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 220), 1, cv2.LINE_AA)
    return frame


class CameraManager:
    """Thread-safe zero-latency camera reader with graceful fallback & warnings."""

    def __init__(
        self,
        events: EventLogger,
        device_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        allow_video_fallback: bool = False,
    ):
        self.events = events
        self.device_id = int(device_id)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.allow_video_fallback = bool(allow_video_fallback)
        self.fallback_video_path = get_fallback_video_path()

        self._lock = threading.RLock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_id: int = 0
        self._last_frame_ts: float = 0.0
        self._consecutive_fails: int = 0

        self.requested_mode: str = "camera"  # "camera" | "video" | "standby" | "auto"
        self.active_mode: str = "error"      # "camera" | "video" | "standby" | "error"
        self.status: str = "error"           # "ok" | "warning" | "error"
        self.message: str = "Đang khởi tạo camera..."
        self.last_error: str = ""
        self.reconnect_attempts: int = 0

    def start(self) -> None:
        if self._running:
            return
        self._open_best_source()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="CamGrabber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.8)
        self._release_cap()

    def _release_cap(self) -> None:
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def _try_open_camera(self) -> Optional[cv2.VideoCapture]:
        # Avoid noisy OpenCV warnings if /dev/videoX doesn't exist on Linux
        if os.name == "posix" and not os.path.exists(f"/dev/video{self.device_id}"):
            self.last_error = f"Không tìm thấy thiết bị /dev/video{self.device_id}"
            return None
        try:
            cap = cv2.VideoCapture(self.device_id)
            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                self.last_error = f"Không thể mở camera device {self.device_id}"
                return None
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                self.last_error = f"Camera {self.device_id} mở được nhưng không đọc được frame"
                return None
            with self._lock:
                self._latest_frame = frame
                self._latest_frame_id += 1
                self._last_frame_ts = time.time()
            self.last_error = ""
            return cap
        except Exception as exc:
            self.last_error = f"Lỗi mở camera: {exc}"
            return None

    def _try_open_video(self, path: str) -> Optional[cv2.VideoCapture]:
        if not path or not os.path.exists(path):
            return None
        try:
            cap = cv2.VideoCapture(path)
            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                return None
            return cap
        except Exception as exc:
            self.last_error = f"Lỗi mở video fallback: {exc}"
            return None

    def _open_best_source(self) -> None:
        self._release_cap()
        self._consecutive_fails = 0
        self.reconnect_attempts += 1

        if self.requested_mode == "standby":
            self.active_mode = "standby"
            self.status = "warning"
            self.message = "Camera đang ở chế độ Standby (theo yêu cầu người dùng)."
            self.events.set_warning(
                "hw.camera",
                "CAMERA",
                "CAMERA_STANDBY",
                self.message,
                degraded_mode="standby",
            )
            return

        if self.requested_mode in ("auto", "camera"):
            cap = self._try_open_camera()
            if cap is not None:
                with self._lock:
                    self._cap = cap
                self.active_mode = "camera"
                self.status = "ok"
                self.message = f"Camera /dev/video{self.device_id} đang hoạt động ({self.width}x{self.height})."
                self.events.clear_warning("hw.camera", resolved_msg=self.message)
                return

        if self.requested_mode == "video":
            vpath = self.fallback_video_path or get_fallback_video_path()
            vcap = self._try_open_video(vpath)
            if vcap is not None:
                with self._lock:
                    self._cap = vcap
                self.active_mode = "video"
                self.status = "warning"
                base_name = os.path.basename(vpath)
                self.message = f"Đang chạy video mô phỏng '{base_name}'."
                self.events.set_warning(
                    "hw.camera",
                    "CAMERA",
                    "CAMERA_SIMULATED_VIDEO",
                    self.message,
                    severity="WARN",
                    degraded_mode="simulated",
                )
                return
            self.last_error = "Không tìm thấy video mẫu để mô phỏng."

        # Real camera error (no silent fallback mockup)
        self.active_mode = "error"
        self.status = "error"
        self.message = f"Lỗi camera: {self.last_error or 'Không tìm thấy thiết bị.'}"
        self.events.set_warning(
            "hw.camera",
            "CAMERA",
            "CAMERA_ERROR",
            self.message,
            severity="ERR",
            degraded_mode="",
        )

    def _loop(self) -> None:
        last_static_key: Optional[Tuple[str, int, int, str]] = None
        while self._running:
            if self.active_mode in ("standby", "error"):
                msg = self.last_error or "CAMERA NOT CONNECTED"
                key = (self.active_mode, self.width, self.height, msg)
                if key != last_static_key:
                    frame = _make_error_frame(self.width, self.height, msg)
                    with self._lock:
                        self._latest_frame = frame
                        self._latest_frame_id += 1
                        self._last_frame_ts = time.time()
                    last_static_key = key
                else:
                    with self._lock:
                        self._last_frame_ts = time.time()
                time.sleep(0.35)
                continue
            last_static_key = None

            with self._lock:
                cap = self._cap

            if cap is None or not cap.isOpened():
                self._open_best_source()
                time.sleep(0.3)
                continue

            try:
                ret, frame = cap.read()
            except Exception as exc:
                ret, frame = False, None
                self.last_error = f"Lỗi đọc frame: {exc}"

            if not ret or frame is None:
                if self.active_mode == "video":
                    # Loop sample video seamlessly
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        self._open_best_source()
                    time.sleep(0.03)
                    continue

                self._consecutive_fails += 1
                if self._consecutive_fails >= 10:
                    self.events.set_warning(
                        "hw.camera",
                        "CAMERA",
                        "CAMERA_DISCONNECTED",
                        "Camera mất tín hiệu khi đang chạy — đang chuyển sang chế độ dự phòng.",
                        severity="WARN",
                        degraded_mode="fallback",
                    )
                    self._open_best_source()
                else:
                    time.sleep(0.03)
                continue

            self._consecutive_fails = 0
            # Resize video fallback to consistent capture geometry if huge
            if frame.shape[1] > 960:
                scale = 640.0 / frame.shape[1]
                frame = cv2.resize(frame, (640, max(240, int(frame.shape[0] * scale))))

            with self._lock:
                self._latest_frame = frame
                self._latest_frame_id += 1
                self._last_frame_ts = time.time()

            # Pace playback slightly for fallback video so it feels natural (~20-25fps)
            time.sleep(0.04 if self.active_mode == "video" else 0.005)

    def read_latest(self) -> Tuple[Optional[np.ndarray], int, float]:
        with self._lock:
            if self._latest_frame is None:
                return None, 0, 0.0
            return self._latest_frame.copy(), self._latest_frame_id, self._last_frame_ts

    def set_source(self, mode: str, device_id: Optional[int] = None, video_path: Optional[str] = None) -> Dict[str, Any]:
        if mode not in ("auto", "camera", "video", "standby"):
            raise ValueError(f"Chế độ camera không hợp lệ: {mode}")
        self.requested_mode = mode
        if device_id is not None:
            self.device_id = int(device_id)
        if video_path:
            self.fallback_video_path = video_path
        self._open_best_source()
        return self.get_status()

    def reconnect(self) -> Dict[str, Any]:
        self._open_best_source()
        return self.get_status()

    @property
    def simulated(self) -> bool:
        return self.active_mode == "video"

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "Camera",
            "status": self.status,
            "available": self.active_mode == "camera",
            "simulated": self.simulated,
            "mode": self.active_mode,
            "requested_mode": self.requested_mode,
            "device_id": self.device_id,
            "resolution": f"{self.width}x{self.height}",
            "fallback_video": os.path.basename(self.fallback_video_path) if self.fallback_video_path else "",
            "message": self.message,
            "last_error": self.last_error,
            "last_frame_age_s": round(time.time() - self._last_frame_ts, 2) if self._last_frame_ts else None,
        }
