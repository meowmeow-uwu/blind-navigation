"""
tracker_manager.py - Quản lý & hot-swap các thuật toán tracking có sẵn trong repo
=================================================================================
Tái sử dụng trực tiếp 4 tracker đã cài đặt ở `2_edge_device/experiments/tracking_benchmark/trackers.py`
và `2_edge_device/modules/tracking/byte_tracker.py` với cơ chế fallback an toàn nếu thiếu phụ thuộc.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .config import EDGE_DEVICE_DIR
from .exceptions import TrackerError

logger = logging.getLogger("blindnav.tracker")

if str(EDGE_DEVICE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DEVICE_DIR))

TRACKING_BENCH_DIR = EDGE_DEVICE_DIR / "experiments" / "tracking_benchmark"
if str(TRACKING_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(TRACKING_BENCH_DIR))

try:
    from modules.tracking.byte_tracker import TrackedItem
    from trackers import (
        DeepSORTTracker,
        EdgeByteTrackWrapper,
        RawNoTracker,
        SORTTracker,
    )
    HAS_REPO_TRACKERS = True
except Exception as exc:
    HAS_REPO_TRACKERS = False
    logger.warning("Could not import repo trackers (%s); using built-in lightweight fallback.", exc)


TRACKER_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "edge_bytetrack",
        "name": "ByteTrack (Edge 2-Stage)",
        "badge": "Khuyên dùng Pi 4",
        "recommended": True,
        "uses_reid": False,
        "description": "Liên kết 2 tầng (D_high + D_low) với IoU/Hungarian — nhẹ, giữ ID tốt khi che khuất mờ hình.",
        "complexity": "Rất thấp (CPU Pi 4)",
    },
    {
        "id": "sort",
        "name": "SORT (Kalman 2D + IoU)",
        "badge": "Cổ điển",
        "recommended": False,
        "uses_reid": False,
        "description": "Bộ lọc Kalman 7 trạng thái + gán cặp Hungarian 1 tầng trên detection độ tin cậy cao.",
        "complexity": "Thấp",
    },
    {
        "id": "deepsort",
        "name": "DeepSORT (Kalman + Re-ID)",
        "badge": "Ngoại hình 128-D",
        "recommended": False,
        "uses_reid": True,
        "description": "Matching Cascade kết hợp khoảng cách Cosine vector ngoại hình (ONNX CNN hoặc Sobel+HSV fallback).",
        "complexity": "Trung bình – Cao",
    },
    {
        "id": "raw_yolo",
        "name": "Raw YOLO (Không Tracking)",
        "badge": "Baseline",
        "recommended": False,
        "uses_reid": False,
        "description": "Không bám vết liên frame — gán ID mới mỗi khung hình, dùng để đối chiếu baseline.",
        "complexity": "Bằng 0",
    },
]


class _FallbackRawItem:
    _seq = 0

    def __init__(self, bbox, class_name: str, confidence: float):
        _FallbackRawItem._seq += 1
        self.track_id = _FallbackRawItem._seq
        self.bbox = tuple(int(v) for v in bbox)
        self.class_name = class_name
        self.confidence = float(confidence)
        self.hits = 2


class _FallbackTracker:
    def __init__(self, tracker_id: str):
        self.name = tracker_id
        self.reid_info = "Không"

    def reset(self) -> None:
        _FallbackRawItem._seq = 0

    def update(self, detections: list, frame: Optional[np.ndarray] = None):
        return [_FallbackRawItem(d["bbox"], d["class_name"], d["confidence"]) for d in detections]


class TrackerManager:
    """Quản lý tạo, reset và hot-swap thuật toán tracking an toàn."""

    def __init__(
        self,
        tracker_id: str = "edge_bytetrack",
        max_age: int = 15,
        min_hits: int = 2,
        iou_threshold: float = 0.25,
    ):
        self.tracker_id = tracker_id
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.last_tracking_ms: float = 0.0
        self.backend_note: str = ""
        self._tracker = self._create(tracker_id)

    def _create(self, tracker_id: str):
        if tracker_id not in {t["id"] for t in TRACKER_CATALOG}:
            raise TrackerError(f"Thuật toán tracking không hợp lệ: {tracker_id}")

        if not HAS_REPO_TRACKERS:
            self.backend_note = "Fallback raw tracker (không import được repo trackers)"
            return _FallbackTracker(tracker_id)

        try:
            if tracker_id == "edge_bytetrack":
                t = EdgeByteTrackWrapper(
                    max_age=self.max_age,
                    min_hits=self.min_hits,
                    iou_threshold=self.iou_threshold,
                )
            elif tracker_id == "sort":
                t = SORTTracker(
                    max_age=max(6, self.max_age - 3),
                    min_hits=self.min_hits,
                    iou_threshold=self.iou_threshold,
                    conf_thresh=0.40,
                )
            elif tracker_id == "deepsort":
                t = DeepSORTTracker(
                    max_age=self.max_age,
                    min_hits=self.min_hits,
                    iou_threshold=self.iou_threshold,
                )
            else:
                t = RawNoTracker(conf_thresh=0.20)
            t.reset()
            self.backend_note = getattr(t, "reid_info", "OK")
            return t
        except Exception as exc:
            raise TrackerError(f"Không thể khởi tạo tracker '{tracker_id}': {exc}") from exc

    def switch(
        self,
        tracker_id: str,
        *,
        max_age: Optional[int] = None,
        min_hits: Optional[int] = None,
        iou_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        old_id = self.tracker_id
        old_tracker = self._tracker
        if max_age is not None:
            self.max_age = int(max(1, min(90, max_age)))
        if min_hits is not None:
            self.min_hits = int(max(1, min(10, min_hits)))
        if iou_threshold is not None:
            self.iou_threshold = float(max(0.05, min(0.95, iou_threshold)))

        try:
            new_tracker = self._create(tracker_id)
            self._tracker = new_tracker
            self.tracker_id = tracker_id
            return self.get_active_info()
        except Exception:
            self._tracker = old_tracker
            self.tracker_id = old_id
            raise

    def reset(self) -> None:
        try:
            self._tracker.reset()
        except Exception:
            pass

    def update(self, detections: List[Dict[str, Any]], frame: Optional[np.ndarray] = None):
        t0 = time.perf_counter()
        try:
            tracks = self._tracker.update(detections, frame=frame)
            self.last_tracking_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return tracks
        except Exception as exc:
            self.last_tracking_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning("Tracker '%s' update failed (%s); returning raw detections.", self.tracker_id, exc)
            return [_FallbackRawItem(d["bbox"], d["class_name"], d["confidence"]) for d in detections]

    def get_catalog(self) -> List[Dict[str, Any]]:
        out = []
        for item in TRACKER_CATALOG:
            entry = dict(item)
            entry["active"] = (item["id"] == self.tracker_id)
            entry["available"] = HAS_REPO_TRACKERS or item["id"] == "raw_yolo"
            out.append(entry)
        return out

    def get_active_info(self) -> Dict[str, Any]:
        meta = next((t for t in TRACKER_CATALOG if t["id"] == self.tracker_id), TRACKER_CATALOG[0])
        return {
            **meta,
            "backend_note": self.backend_note,
            "max_age": self.max_age,
            "min_hits": self.min_hits,
            "iou_threshold": self.iou_threshold,
            "last_tracking_ms": self.last_tracking_ms,
        }
