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


def _make_standby_frame(width: int = 640, height: int = 480, message: str = "KHÔNG TÌM THẤY CAMERA") -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Dark blue gradient background
    ys = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    frame[:, :, 0] = (28 + 22 * ys).astype(np.uint8)
    frame[:, :, 1] = (18 + 10 * ys).astype(np.uint8)
    frame[:, :, 2] = (10 + 6 * ys).astype(np.uint8)

    # Subtle grid
    for x in range(0, width, 40):
        cv2.line(frame, (x, 0), (x, height), (38, 30, 22), 1)
    for y in range(0, height, 40):
        cv2.line(frame, (0, y), (width, y), (38, 30, 22), 1)

    cx, cy = width // 2, height // 2 - 20
    cv2.circle(frame, (cx, cy), 44, (0, 165, 255), 2)
    cv2.line(frame, (cx - 24, cy - 24), (cx + 24, cy + 24), (0, 165, 255), 2)
    cv2.putText(frame, "BLINDNAV EDGE STANDBY", (cx - 140, cy + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(frame, message[:48], (max(24, cx - 190), cy + 106),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 195, 215), 1, cv2.LINE_AA)
    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"Backend dang hoat dong binh thuong - {ts}", (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 220, 160), 1, cv2.LINE_AA)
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
        allow_video_fallback: bool = True,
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

        self.requested_mode: str = "auto"  # "auto" | "camera" | "video" | "standby"
        self.active_mode: str = "standby"  # "camera" | "video" | "standby"
        self.status: str = "warning"       # "ok" | "warning" | "error"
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

        if self.requested_mode in ("auto", "video") and (self.allow_video_fallback or self.requested_mode == "video"):
            vpath = self.fallback_video_path or get_fallback_video_path()
            vcap = self._try_open_video(vpath)
            if vcap is not None:
                with self._lock:
                    self._cap = vcap
                self.active_mode = "video"
                self.status = "warning"
                base_name = os.path.basename(vpath)
                if self.requested_mode == "video":
                    self.message = f"Đang chạy video mẫu '{base_name}' (chế độ mô phỏng)."
                else:
                    self.message = f"Thiếu camera thật ({self.last_error}). Đã tự chuyển sang video mẫu '{base_name}'."
                self.events.set_warning(
                    "hw.camera",
                    "CAMERA",
                    "CAMERA_MISSING_FALLBACK_VIDEO",
                    self.message,
                    degraded_mode="video_fallback",
                )
                return

        # Standby fallback (still never crashes!)
        self.active_mode = "standby"
        self.status = "warning"
        self.message = f"Thiếu camera thật ({self.last_error or 'Không có thiết bị'}). Đang chạy ở chế độ Standby."
        self.events.set_warning(
            "hw.camera",
            "CAMERA",
            "CAMERA_MISSING",
            self.message,
            degraded_mode="standby",
        )

    def _loop(self) -> None:
        while self._running:
            if self.active_mode == "standby":
                frame = _make_standby_frame(self.width, self.height, self.last_error or "CAMERA UNAVAILABLE")
                with self._lock:
                    self._latest_frame = frame
                    self._latest_frame_id += 1
                    self._last_frame_ts = time.time()
                time.sleep(0.25)
                continue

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
        return self.active_mode != "camera"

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
