"""Kaggle Process 1 (CPU): Auto-label uploaded images with YOLO-World + Base YOLO.

Reads job configuration and images from `/kaggle/input/blindnav-job-input/`,
runs YOLO-World for new classes and the selected base checkpoint for existing
classes (reusing the exact IoU >= 0.5 deduplication logic from `training.py`),
packages `labels_bundle.zip` and `previews_bundle.zip`, uploads them back to
Raspberry Pi via Cloudflare Tunnel webhook, and saves copies in `/kaggle/working/`
as fallback for `kaggle kernels output`.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("blindnav.kaggle.cpu_autolabel")

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
def _find_weight_file(weights_dir: Path, filename: str) -> Path:
    direct = weights_dir / filename
    if direct.is_file():
        return direct
    matches = list(weights_dir.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Không tìm thấy file trọng số {filename} trong {weights_dir}")

def _resolve_kaggle_dir(env_key: str, default_dir: str, marker_glob: str) -> Path:
    if os.environ.get(env_key):
        return Path(os.environ[env_key])
    p = Path(default_dir)
    if p.exists():
        return p
    input_root = Path("/kaggle/input")
    if input_root.exists():
        matches = list(input_root.rglob(marker_glob))
        if matches:
            return matches[0].parent
    return p

JOB_INPUT_DIR = _resolve_kaggle_dir("BLINDNAV_JOB_INPUT_DIR", "/kaggle/input/blindnav-job-input", "job_config.json")
BASE_WEIGHTS_DIR = _resolve_kaggle_dir("BLINDNAV_BASE_WEIGHTS_DIR", "/kaggle/input/blindnav-base-weights", "*.pt")
WORKING_DIR = Path(os.environ.get("BLINDNAV_WORKING_DIR", "/kaggle/working"))


def _ensure_dependencies() -> None:
    """Ensure ultralytics and requests are available on Kaggle CPU runtime."""
    missing: list[str] = []
    for pkg in ("ultralytics", "requests", "cv2"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append("opencv-python-headless" if pkg == "cv2" else pkg)
    if missing:
        logger.info("Installing missing packages: %s", ", ".join(missing))
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU between two normalized YOLO boxes [cx, cy, w, h]."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = max(0.0, min(ax + aw / 2.0, bx + bw / 2.0) - max(ax - aw / 2.0, bx - bw / 2.0))
    height = max(0.0, min(ay + ah / 2.0, by + bh / 2.0) - max(ay - ah / 2.0, by - bh / 2.0))
    intersection = width * height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0.0 else 0.0


def _post_callback(
    callback_url: str,
    job_id: str,
    job_token: str,
    payload: dict[str, Any],
    timeout: float = 10.0,
) -> None:
    """Send non-fatal progress/status callback to Raspberry Pi."""
    if not callback_url:
        return
    import requests

    url = f"{callback_url.rstrip('/')}/api/training/jobs/{job_id}/callback"
    headers = {"X-Job-Token": job_token} if job_token else {}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        if resp.status_code >= 400:
            logger.warning("Callback returned HTTP %s: %s", resp.status_code, resp.text[:300])
    except Exception as exc:
        logger.warning("Callback failed (non-fatal): %s", exc)


def _discover_images(input_dir: Path, image_order: list[str] | None = None) -> list[Path]:
    """Locate input images in deterministic order matching upload order."""
    images_dir = input_dir / "images"
    search_root = images_dir if images_dir.is_dir() else input_dir
    if image_order:
        resolved: list[Path] = []
        for rel_name in image_order:
            candidate = search_root / Path(rel_name).name
            if not candidate.is_file():
                raise FileNotFoundError(f"Không tìm thấy ảnh theo thứ tự khai báo: {rel_name}")
            resolved.append(candidate)
        return resolved

    found = sorted(
        p for p in search_root.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if not found:
        raise ValueError(f"Không tìm thấy ảnh đầu vào trong {search_root}")
    return found


def _resolve_weights(weights_dir: Path, filename: str) -> Path:
    """Resolve checkpoint file inside Kaggle base weights dataset."""
    direct = weights_dir / filename
    if direct.is_file():
        return direct
    matches = list(weights_dir.rglob(Path(filename).name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Không tìm thấy file trọng số {filename} trong {weights_dir}")


def _render_preview_jpeg(
    image_path: Path,
    boxes_to_draw: list[tuple[int, list[float], bool]],
    class_names: list[str],
    max_side: int = 960,
) -> bytes:
    """Draw labeled bounding boxes onto image, resize longest side <= max_side, encode JPEG."""
    import cv2
    import numpy as np

    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV không đọc được ảnh: {image_path.name}")

    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / float(max(height, width)))
    if scale < 1.0:
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        height, width = image.shape[:2]

    for cls_id, coords, is_new in boxes_to_draw:
        x, y, w, h = coords
        x1 = max(0, int((x - w / 2.0) * width))
        y1 = max(0, int((y - h / 2.0) * height))
        x2 = min(width - 1, int((x + w / 2.0) * width))
        y2 = min(height - 1, int((y + h / 2.0) * height))
        # New classes in bright orange/amber, existing base classes in green.
        color = (30, 165, 255) if is_new else (70, 220, 80)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
        ascii_name = name.encode("ascii", "ignore").decode().strip()
        label = f"{cls_id} {ascii_name}".strip()
        cv2.putText(
            image,
            label,
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError(f"Không thể mã hóa JPEG preview cho {image_path.name}")
    return encoded.tobytes()


def _upload_autolabel_result(
    callback_url: str,
    job_id: str,
    job_token: str,
    labels_zip_path: Path,
    previews_zip_path: Path,
    summary: dict[str, Any],
    max_retries: int = 3,
) -> bool:
    """Upload labels_bundle.zip, previews_bundle.zip, and summary_json to Pi webhook."""
    if not callback_url:
        logger.warning("callback_url trống; bỏ qua upload webhook, giữ kết quả tại %s", WORKING_DIR)
        return False

    import requests

    url = f"{callback_url.rstrip('/')}/api/training/jobs/{job_id}/autolabel_result"
    headers = {"X-Job-Token": job_token} if job_token else {}
    summary_str = json.dumps(summary, ensure_ascii=False)

    for attempt in range(1, max_retries + 1):
        try:
            with labels_zip_path.open("rb") as lf, previews_zip_path.open("rb") as pf:
                files = {
                    "labels_zip": (labels_zip_path.name, lf, "application/zip"),
                    "previews_zip": (previews_zip_path.name, pf, "application/zip"),
                }
                data = {"summary_json": summary_str}
                resp = requests.post(url, headers=headers, files=files, data=data, timeout=120)
            if 200 <= resp.status_code < 300:
                logger.info("Đã gửi autolabel_result thành công (HTTP %s).", resp.status_code)
                return True
            logger.warning(
                "Upload autolabel_result lần %d/%d thất bại (HTTP %s): %s",
                attempt,
                max_retries,
                resp.status_code,
                resp.text[:300],
            )
        except Exception as exc:
            logger.warning("Upload autolabel_result lần %d/%d lỗi: %s", attempt, max_retries, exc)
        if attempt < max_retries:
            time.sleep(3 * attempt)

    logger.error(
        "Không thể gửi webhook autolabel_result sau %d lần. Bản sao đã lưu tại %s để Pi pull fallback.",
        max_retries,
        WORKING_DIR,
    )
    return False


def main() -> None:
    config_path = JOB_INPUT_DIR / "job_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {config_path}")

    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    job_id = str(config["job_id"])
    base_weights_file = str(config["base_weights_file"])
    world_weights_file = str(config.get("world_weights_file") or "yolov8m-worldv2.pt")
    class_names: list[str] = list(config["class_names"])
    existing_count: int = int(config["existing_count"])
    text_prompts: list[str] = list(config.get("text_prompts") or [])
    imgsz: int = int(config.get("imgsz", 320))
    callback_url: str = str(config.get("callback_url") or "")
    job_token: str = str(config.get("job_token") or "")
    preview_max_side: int = int(config.get("preview_max_side", 960))
    image_order: list[str] | None = config.get("image_order")

    _ensure_dependencies()

    try:
        _post_callback(
            callback_url,
            job_id,
            job_token,
            {
                "stage": "autolabel",
                "status": "extracting",
                "progress": 5,
                "message": "Kaggle CPU đang nạp mô hình và gán nhãn tự động...",
            },
        )

        if not text_prompts:
            raise ValueError("Process 1 (CPU autolabel) yêu cầu danh sách text_prompts không rỗng.")
        if existing_count < 0 or existing_count >= len(class_names):
            raise ValueError(f"existing_count không hợp lệ: {existing_count} / {len(class_names)}")

        image_paths = _discover_images(JOB_INPUT_DIR, image_order=image_order)
        base_weights_path = _resolve_weights(BASE_WEIGHTS_DIR, base_weights_file)
        world_weights_path = _resolve_weights(BASE_WEIGHTS_DIR, world_weights_file)

        from ultralytics import YOLO, YOLOWorld

        logger.info("Loading base model %s and YOLO-World %s", base_weights_path.name, world_weights_path.name)
        base_model = YOLO(str(base_weights_path))
        world_model = YOLOWorld(str(world_weights_path))
        world_model.set_classes(text_prompts)

        WORKING_DIR.mkdir(parents=True, exist_ok=True)
        labels_dir = WORKING_DIR / "_tmp_labels"
        previews_dir = WORKING_DIR / "_tmp_previews"
        labels_dir.mkdir(parents=True, exist_ok=True)
        previews_dir.mkdir(parents=True, exist_ok=True)

        total_boxes = 0
        world_counts: dict[int, int] = {}
        class_counts: dict[str, int] = {}
        per_image_counts: list[dict[str, Any]] = []
        new_class_count = len(class_names) - existing_count

        for index, source_path in enumerate(image_paths):
            image_boxes: list[dict[str, Any]] = []

            # 1) YOLO-World detects new classes from text prompts (exact params from training.py)
            world_results = world_model.predict(
                source=str(source_path),
                imgsz=max(640, imgsz),
                conf=0.25,
                verbose=False,
                save=False,
            )
            if not world_results:
                raise ValueError(f"YOLO-World không đọc được ảnh: {source_path.name}")
            world_boxes = world_results[0].boxes
            if world_boxes is not None and len(world_boxes):
                for cls_val, coords in zip(
                    world_boxes.cls.detach().cpu().tolist(),
                    world_boxes.xywhn.detach().cpu().tolist(),
                ):
                    cls_idx = int(cls_val)
                    if 0 <= cls_idx < new_class_count:
                        image_boxes.append({"class": cls_idx, "xywh": [float(v) for v in coords]})
                        world_counts[cls_idx] = world_counts.get(cls_idx, 0) + 1

            # 2) Base YOLO pseudo-labels existing classes with IoU >= 0.5 deduplication
            base_results = base_model.predict(
                source=str(source_path),
                imgsz=imgsz,
                conf=0.45,
                verbose=False,
                save=False,
            )
            if not base_results:
                raise ValueError(f"Model gốc không đọc được ảnh: {source_path.name}")

            label_rows: list[str] = []
            draw_items: list[tuple[int, list[float], bool]] = []
            boxes = base_results[0].boxes
            if boxes is not None and len(boxes):
                xywhn = boxes.xywhn.detach().cpu().tolist()
                class_ids = boxes.cls.detach().cpu().tolist()
                for class_id_value, coords in zip(class_ids, xywhn):
                    class_id = int(class_id_value)
                    if class_id < 0 or class_id >= existing_count:
                        continue
                    coords_f = [float(v) for v in coords]
                    if any(_box_iou(coords_f, box["xywh"]) >= 0.5 for box in image_boxes):
                        continue
                    label_rows.append(
                        f"{class_id} " + " ".join(f"{value:.6f}" for value in coords_f)
                    )
                    draw_items.append((class_id, coords_f, False))
                    cname = class_names[class_id]
                    class_counts[cname] = class_counts.get(cname, 0) + 1

            # 3) Append new class detections shifted by existing_count
            for box in image_boxes:
                class_id = existing_count + int(box["class"])
                coords_f = [float(v) for v in box["xywh"]]
                label_rows.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in coords_f))
                draw_items.append((class_id, coords_f, True))
                cname = class_names[class_id]
                class_counts[cname] = class_counts.get(cname, 0) + 1

            total_boxes += len(label_rows)
            label_name = f"image_{index:04d}.txt"
            label_text = "\n".join(label_rows) + ("\n" if label_rows else "")
            (labels_dir / label_name).write_text(label_text, encoding="utf-8")

            preview_bytes = _render_preview_jpeg(
                source_path,
                draw_items,
                class_names=class_names,
                max_side=preview_max_side,
            )
            (previews_dir / f"preview_{index:04d}.jpg").write_bytes(preview_bytes)

            per_image_counts.append({
                "index": index,
                "source_name": source_path.name,
                "label_file": label_name,
                "total_boxes": len(label_rows),
                "new_class_boxes": len(image_boxes),
                "existing_class_boxes": len(label_rows) - len(image_boxes),
            })

        missing = [
            name for i, name in enumerate(class_names[existing_count:])
            if not world_counts.get(i)
        ]
        if missing:
            raise ValueError(
                "YOLO-World không tìm thấy class: "
                + ", ".join(missing)
                + ". Hãy thử ảnh rõ hơn hoặc mô tả tiếng Anh khác."
            )
        if total_boxes == 0:
            raise ValueError(
                "Model không tìm thấy vật thể nào trong ảnh. Hãy chọn ảnh có vật thể thuộc class của checkpoint."
            )

        summary: dict[str, Any] = {
            "job_id": job_id,
            "image_count": len(image_paths),
            "total_boxes": total_boxes,
            "existing_count": existing_count,
            "class_names": class_names,
            "class_counts": class_counts,
            "new_class_counts": {
                class_names[existing_count + i]: world_counts.get(i, 0)
                for i in range(new_class_count)
            },
            "per_image": per_image_counts,
            "generated_at": time.time(),
        }

        summary_json_bytes = json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")
        (WORKING_DIR / "label_summary.json").write_bytes(summary_json_bytes)

        labels_zip_path = WORKING_DIR / "labels_bundle.zip"
        with zipfile.ZipFile(labels_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for txt_file in sorted(labels_dir.glob("*.txt")):
                zf.write(txt_file, arcname=txt_file.name)
            zf.writestr("label_summary.json", summary_json_bytes)

        previews_zip_path = WORKING_DIR / "previews_bundle.zip"
        with zipfile.ZipFile(previews_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for jpg_file in sorted(previews_dir.glob("*.jpg")):
                zf.write(jpg_file, arcname=jpg_file.name)

        logger.info(
            "Created %s (%.1f KB) and %s (%.1f KB) for %d images (%d boxes).",
            labels_zip_path.name,
            labels_zip_path.stat().st_size / 1024.0,
            previews_zip_path.name,
            previews_zip_path.stat().st_size / 1024.0,
            len(image_paths),
            total_boxes,
        )

        _upload_autolabel_result(
            callback_url=callback_url,
            job_id=job_id,
            job_token=job_token,
            labels_zip_path=labels_zip_path,
            previews_zip_path=previews_zip_path,
            summary=summary,
        )
        logger.info("Process 1 (CPU autolabel) hoàn tất cho job %s.", job_id)
    except Exception as exc:
        logger.exception("CPU autolabel worker failed for job %s", job_id)
        _post_callback(
            callback_url,
            job_id,
            job_token,
            {
                "stage": "autolabel",
                "status": "failed",
                "message": "Gán nhãn tự động trên Kaggle CPU thất bại.",
                "error": str(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
