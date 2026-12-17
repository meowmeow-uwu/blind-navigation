"""
auto_generate_gt.py - Tự động sinh Ground-Truth (Silver GT) mượt bằng Offline Association + Interpolation
========================================================================================================
Dùng để sinh nhãn Ground-Truth tự động cho các video chưa được gán tay:
- Tuyệt đối KHÔNG ghi đè các file `*_gt.csv` đã tồn tại (giữ nguyên nhãn gán tay của người dùng).
- Với `s03_empty*` / `scen3_empty*`: sinh GT rỗng.
- Với các video khác:
  1. Chạy YOLOv8 NCNN (conf=0.18) lấy tất cả ứng viên.
  2. Liên kết đối tượng theo IoU + Khoảng cách tâm chuẩn hóa (Hungarian algorithm) với `max_age=20`.
  3. Nội suy tuyến tính (Linear Interpolation) cho các khoảng trống <= 15 frames khi vật bị che khuất/mờ.
  4. Lọc nhiễu các track thoáng qua (< 5 frames) và đánh số lại `gt_id` từ 1.
"""

import sys
import csv
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

EDGE_ROOT = Path(__file__).resolve().parents[2]
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from modules.vision_local.yolo_ncnn_runner import YoloNcnnRunner


def _iou(a: List[float], b: List[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _center_dist_norm(a: List[float], b: List[float]) -> float:
    cx1, cy1 = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
    cx2, cy2 = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    diag = max(20.0, ((a[2] - a[0]) ** 2 + (a[3] - a[1]) ** 2) ** 0.5)
    return (((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5) / diag


# Các lớp vật cản thực tế trong hành lang / giao thông đô thị (loại bỏ lớp nhiễu như toothbrush, fork, tie, giraffe...)
VALID_OBSTACLE_CLASSES = {
    "person", "chair", "bench", "couch", "dining table", "bed",
    "potted plant", "backpack", "suitcase", "handbag", "umbrella",
    "bicycle", "motorcycle", "car", "bus", "truck", "obstacle",
}


def generate_silver_gt_for_video(
    video_path: Path,
    detector: YoloNcnnRunner,
    max_age: int = 45,
    max_interp_gap: int = 30,
    min_track_len: int = 10,
    init_conf: float = 0.35,
) -> Tuple[int, Dict[int, List[dict]]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, {}

    # Track state: {tid: {"obs": {fid: (bbox, class_name)}, "last_fid": int, "last_bbox": list, "class_name": str}}
    tracks: Dict[int, dict] = {}
    next_tid = 1
    fid = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        raw_dets = detector.detect(frame)
        # Chỉ giữ các lớp vật cản hợp lệ
        dets = [d for d in raw_dets if d.get("class_name") in VALID_OBSTACLE_CLASSES]
        active_tids = [tid for tid, t in tracks.items() if (fid - t["last_fid"]) <= max_age]

        matched_dets = set()
        if active_tids and dets:
            cost = np.full((len(active_tids), len(dets)), 1e6, dtype=np.float32)
            for r, tid in enumerate(active_tids):
                tb = tracks[tid]["last_bbox"]
                t_cls = tracks[tid]["class_name"]
                for c, d in enumerate(dets):
                    db = list(d["bbox"])
                    iou = _iou(tb, db)
                    cdist = _center_dist_norm(tb, db)
                    if iou >= 0.08 or cdist <= 0.85:
                        cls_penalty = 0.0 if d["class_name"] == t_cls else 0.35
                        cost[r, c] = (1.0 - iou) + 0.6 * cdist + cls_penalty

            row_idx, col_idx = linear_sum_assignment(cost)
            for r, c in zip(row_idx, col_idx):
                if cost[r, c] < 1.35:
                    tid = active_tids[r]
                    d = dets[c]
                    tracks[tid]["obs"][fid] = (list(d["bbox"]), d["class_name"])
                    tracks[tid]["last_fid"] = fid
                    tracks[tid]["last_bbox"] = list(d["bbox"])
                    matched_dets.add(c)

        for c, d in enumerate(dets):
            if c not in matched_dets and d.get("confidence", 0.0) >= init_conf:
                tracks[next_tid] = {
                    "obs": {fid: (list(d["bbox"]), d["class_name"])},
                    "last_fid": fid,
                    "last_bbox": list(d["bbox"]),
                    "class_name": d["class_name"],
                }
                next_tid += 1

        fid += 1

    cap.release()
    total_frames = fid

    # Lọc nhiễu & Nội suy tuyến tính khoảng trống <= max_interp_gap
    frame_boxes: Dict[int, List[dict]] = {}
    clean_id = 1
    for tid in sorted(tracks.keys()):
        obs = tracks[tid]["obs"]
        if len(obs) < min_track_len:
            continue
        fids = sorted(obs.keys())
        # Ghi các điểm quan sát thật + nội suy các khoảng trống ngắn ở giữa
        for i in range(len(fids)):
            f_cur = fids[i]
            bbox_cur, cls_cur = obs[f_cur]
            frame_boxes.setdefault(f_cur, []).append({
                "gt_id": clean_id,
                "bbox": bbox_cur,
                "class_name": cls_cur,
            })
            if i + 1 < len(fids):
                f_next = fids[i + 1]
                gap = f_next - f_cur
                if 1 < gap <= max_interp_gap:
                    bbox_next, _ = obs[f_next]
                    for g in range(1, gap):
                        alpha = g / float(gap)
                        interp_box = [
                            int(round((1.0 - alpha) * bbox_cur[k] + alpha * bbox_next[k]))
                            for k in range(4)
                        ]
                        frame_boxes.setdefault(f_cur + g, []).append({
                            "gt_id": clean_id,
                            "bbox": interp_box,
                            "class_name": cls_cur,
                        })
        clean_id += 1

    return total_frames, frame_boxes


def save_gt_csv(gt_path: Path, frame_boxes: Dict[int, List[dict]]):
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gt_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["frame_id", "gt_id", "x1", "y1", "x2", "y2", "class_name"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for fid in sorted(frame_boxes.keys()):
            for box in frame_boxes[fid]:
                writer.writerow({
                    "frame_id": fid,
                    "gt_id": box["gt_id"],
                    "x1": int(box["bbox"][0]),
                    "y1": int(box["bbox"][1]),
                    "x2": int(box["bbox"][2]),
                    "y2": int(box["bbox"][3]),
                    "class_name": box["class_name"],
                })


def main():
    parser = argparse.ArgumentParser(description="Tự động sinh Ground-Truth cho tập video kịch bản")
    parser.add_argument("--videos-dir", type=str, required=True)
    parser.add_argument("--gt-dir", type=str, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè kể cả file đã tồn tại")
    args = parser.parse_args()

    videos_dir = Path(args.videos_dir)
    gt_dir = Path(args.gt_dir)
    gt_dir.mkdir(parents=True, exist_ok=True)

    video_files = sorted(videos_dir.glob("*.mp4"))
    if not video_files:
        print(f"❌ Không tìm thấy video .mp4 trong {videos_dir}")
        return

    param_path = EDGE_ROOT / "modules/vision_local/models/yolov8n.param"
    bin_path = EDGE_ROOT / "modules/vision_local/models/yolov8n.bin"
    detector = YoloNcnnRunner(str(param_path), str(bin_path), target_size=320, conf_thresh=0.18)

    created = 0
    skipped = 0
    for vp in video_files:
        gt_path = gt_dir / f"{vp.stem}_gt.csv"
        if gt_path.exists() and not args.overwrite:
            skipped += 1
            continue

        if "empty" in vp.stem.lower():
            save_gt_csv(gt_path, {})
            print(f"  ✓ [EMPTY-GT] {vp.name} -> {gt_path.name}")
        else:
            n_frames, boxes = generate_silver_gt_for_video(vp, detector)
            n_boxes = sum(len(v) for v in boxes.values())
            save_gt_csv(gt_path, boxes)
            print(f"  ✓ [AUTO-GT ] {vp.name} ({n_frames} frames, {n_boxes} boxes) -> {gt_path.name}")
        created += 1

    print(f"\n✅ Hoàn tất sinh Ground-Truth: Tạo mới {created} file | Giữ nguyên {skipped} file đã có.")


if __name__ == "__main__":
    main()
