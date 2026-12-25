"""Kaggle Process 2 (GPU): Fine-tune YOLO and export ONNX/NCNN 320 for Raspberry Pi 4.

Supports both execution modes configured in `/kaggle/input/blindnav-job-input/job_config.json`:
1. `manual`: Pseudo-labels existing classes with the selected base checkpoint,
   deduplicates overlapping boxes (IoU >= 0.5) against user-drawn `manual_boxes`,
   and merges them into a YOLO dataset.
2. `reviewed_autolabel`: Extracts the user-approved `labels_bundle.zip` produced
   by Process 1 (CPU autolabel) without re-running YOLO-World.

Streams epoch progress callbacks to Raspberry Pi via Cloudflare Tunnel, exports
the trained `best.pt` to ONNX FP32 or NCNN FP32 (`imgsz`), uploads the artifact
and `training_metadata.json`, and retains copies in `/kaggle/working/` as fallback.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("blindnav.kaggle.gpu_train")

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_LABELS_ARCHIVE_MEMBERS = 5_000
MAX_LABELS_EXTRACTED_BYTES = 100 * 1024 * 1024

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


def _ensure_dependencies(export_format: str) -> None:
    """Ensure ultralytics and export dependencies are installed on Kaggle GPU runtime."""
    packages: list[str] = []
    for mod, pkg in (("ultralytics", "ultralytics"), ("requests", "requests"), ("yaml", "pyyaml")):
        try:
            __import__(mod)
        except ImportError:
            packages.append(pkg)
    if export_format == "onnx":
        for mod, pkg in (("onnx", "onnx"), ("onnxslim", "onnxslim")):
            try:
                __import__(mod)
            except ImportError:
                packages.append(pkg)
    elif export_format == "ncnn":
        try:
            __import__("ncnn")
        except ImportError:
            packages.append("ncnn")
    if packages:
        logger.info("Installing missing packages: %s", ", ".join(packages))
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])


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
    timeout: float = 5.0,
) -> None:
    """Send non-fatal progress callback to Raspberry Pi (never crashes training)."""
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
    """Locate input images in deterministic upload order."""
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


def _safe_extract_zip(archive_path: Path, destination: Path) -> None:
    """Safely extract a zip archive preventing zip-slip, symlinks, and zip bombs."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if not members or len(members) > MAX_LABELS_ARCHIVE_MEMBERS:
            raise ValueError(f"Archive không hợp lệ (số file: {len(members)}).")
        total_size = sum(m.file_size for m in members)
        if total_size > MAX_LABELS_EXTRACTED_BYTES:
            raise ValueError("Archive giải nén vượt quá giới hạn cho phép.")
        for member in members:
            member_path = PurePosixPath(member.filename)
            mode = (member.external_attr >> 16) & 0o170000
            if (
                not member.filename
                or "\\" in member.filename
                or member_path.is_absolute()
                or ".." in member_path.parts
                or (member_path.parts and ":" in member_path.parts[0])
                or mode == stat.S_IFLNK
                or member.flag_bits & 0x1
            ):
                raise ValueError(f"ZIP chứa mục không an toàn: {member.filename!r}")
            target = (root / Path(*member_path.parts)).resolve()
            target.relative_to(root)
        archive.extractall(root)


def _compute_val_indexes(image_count: int) -> set[int]:
    """Match exact train/val split logic from training.py."""
    if image_count < 5:
        return set(range(image_count))
    return set(range(4, image_count, 5))


def _write_data_yaml(dataset_dir: Path, class_names: list[str]) -> Path:
    import yaml

    data_yaml = dataset_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": class_names,
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def _prepare_dataset_manual(
    image_paths: list[Path],
    dataset_dir: Path,
    base_model: Any,
    class_names: list[str],
    imgsz: int,
    existing_count: int | None,
    manual_boxes: list[dict[str, Any]],
) -> tuple[Path, int]:
    """Build YOLO dataset for mode='manual' using base pseudo-labels + IoU >= 0.5 dedup + manual_boxes."""
    train_images = dataset_dir / "images" / "train"
    train_labels = dataset_dir / "labels" / "train"
    val_images = dataset_dir / "images" / "val"
    val_labels = dataset_dir / "labels" / "val"
    for path in (train_images, train_labels, val_images, val_labels):
        path.mkdir(parents=True, exist_ok=True)

    val_indexes = _compute_val_indexes(len(image_paths))
    base_limit = existing_count if existing_count is not None else len(class_names)
    total_boxes = 0

    for index, source_path in enumerate(image_paths):
        image_boxes = [box for box in manual_boxes if int(box["image"]) == index]
        results = base_model.predict(
            source=str(source_path),
            imgsz=imgsz,
            conf=0.45,
            verbose=False,
            save=False,
        )
        if not results:
            raise ValueError(f"Không đọc được ảnh: {source_path.name}")

        label_rows: list[str] = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes):
            xywhn = boxes.xywhn.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()
            for class_id_value, coords in zip(class_ids, xywhn):
                class_id = int(class_id_value)
                if class_id < 0 or class_id >= base_limit:
                    continue
                if any(_box_iou(coords, box["xywh"]) >= 0.5 for box in image_boxes):
                    continue
                label_rows.append(
                    f"{class_id} " + " ".join(f"{float(v):.6f}" for v in coords)
                )

        for box in image_boxes:
            class_id = base_limit + int(box["class"])
            label_rows.append(
                f"{class_id} " + " ".join(f"{float(v):.6f}" for v in box["xywh"])
            )

        total_boxes += len(label_rows)
        image_name = f"image_{index:04d}{source_path.suffix.lower()}"
        label_name = f"image_{index:04d}.txt"
        label_text = "\n".join(label_rows) + ("\n" if label_rows else "")
        shutil.copy2(source_path, train_images / image_name)
        (train_labels / label_name).write_text(label_text, encoding="utf-8")
        if index in val_indexes:
            shutil.copy2(source_path, val_images / image_name)
            (val_labels / label_name).write_text(label_text, encoding="utf-8")

    if total_boxes == 0:
        raise ValueError("Không có bounding box nào được tạo cho tập huấn luyện.")
    return _write_data_yaml(dataset_dir, class_names), total_boxes


def _prepare_dataset_reviewed_autolabel(
    image_paths: list[Path],
    dataset_dir: Path,
    input_dir: Path,
    class_names: list[str],
) -> tuple[Path, int]:
    """Build YOLO dataset for mode='reviewed_autolabel' directly from approved labels_bundle.zip."""
    labels_zip = input_dir / "labels_bundle.zip"
    unpacked_dir = input_dir / "labels_bundle"
    if not labels_zip.is_file() and unpacked_dir.is_dir():
        # Kaggle CLI --dir-mode zip tự bung nén labels_bundle.zip thành thư mục labels_bundle/ (input chỉ đọc nên lưu zip vào WORKING_DIR)
        labels_zip = WORKING_DIR / "labels_bundle.zip"
        with zipfile.ZipFile(labels_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in unpacked_dir.rglob("*"):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(unpacked_dir))
    if not labels_zip.is_file():
        raise FileNotFoundError(f"Không tìm thấy {labels_zip} hoặc thư mục {unpacked_dir} cho chế độ reviewed_autolabel.")

    extracted_labels_dir = WORKING_DIR / "_extracted_reviewed_labels"
    if extracted_labels_dir.exists():
        shutil.rmtree(extracted_labels_dir)
    _safe_extract_zip(labels_zip, extracted_labels_dir)

    train_images = dataset_dir / "images" / "train"
    train_labels = dataset_dir / "labels" / "train"
    val_images = dataset_dir / "images" / "val"
    val_labels = dataset_dir / "labels" / "val"
    for path in (train_images, train_labels, val_images, val_labels):
        path.mkdir(parents=True, exist_ok=True)

    val_indexes = _compute_val_indexes(len(image_paths))
    total_boxes = 0

    for index, source_path in enumerate(image_paths):
        label_name = f"image_{index:04d}.txt"
        src_label = extracted_labels_dir / label_name
        if not src_label.is_file():
            # Fallback search if nested in a folder inside zip
            candidates = list(extracted_labels_dir.rglob(label_name))
            src_label = candidates[0] if candidates else src_label

        label_text = src_label.read_text(encoding="utf-8") if src_label.is_file() else ""
        non_empty_lines = [line for line in label_text.splitlines() if line.strip()]
        total_boxes += len(non_empty_lines)

        image_name = f"image_{index:04d}{source_path.suffix.lower()}"
        shutil.copy2(source_path, train_images / image_name)
        (train_labels / label_name).write_text(label_text, encoding="utf-8")
        if index in val_indexes:
            shutil.copy2(source_path, val_images / image_name)
            (val_labels / label_name).write_text(label_text, encoding="utf-8")

    if total_boxes == 0:
        raise ValueError("labels_bundle.zip không chứa nhãn vật thể hợp lệ nào.")
    return _write_data_yaml(dataset_dir, class_names), total_boxes


def _export_for_edge(best_pt: Path, export_format: str, imgsz: int) -> tuple[Path, str]:
    """Export trained best.pt to ONNX FP32 or NCNN FP32 zip in WORKING_DIR."""
    from ultralytics import YOLO

    export_model = YOLO(str(best_pt))
    fmt = export_format.strip().lower()

    if fmt == "ncnn":
        exported_path = Path(str(export_model.export(format="ncnn", imgsz=imgsz)))
        ncnn_dir = exported_path if exported_path.is_dir() else best_pt.parent / "best_ncnn_model"
        if not ncnn_dir.is_dir():
            raise RuntimeError(f"Export NCNN hoàn tất nhưng không tìm thấy thư mục {ncnn_dir}")
        has_param = any(ncnn_dir.glob("*.param"))
        has_bin = any(ncnn_dir.glob("*.bin"))
        if not (has_param and has_bin):
            raise RuntimeError(f"Thư mục NCNN thiếu file .param hoặc .bin: {ncnn_dir}")

        zip_out = WORKING_DIR / "best_ncnn.zip"
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(ncnn_dir.rglob("*")):
                if item.is_file():
                    arcname = str(Path("best_ncnn_model") / item.relative_to(ncnn_dir))
                    zf.write(item, arcname=arcname)
        return zip_out, "ncnn"

    # Default: ONNX FP32 opset 12
    exported_path = Path(str(export_model.export(format="onnx", imgsz=imgsz, opset=12, simplify=True)))
    if not exported_path.is_file():
        candidate = best_pt.with_suffix(".onnx")
        if candidate.is_file():
            exported_path = candidate
        else:
            raise RuntimeError(f"Export ONNX hoàn tất nhưng không tìm thấy file {exported_path}")
    onnx_out = WORKING_DIR / "best.onnx"
    if exported_path.resolve() != onnx_out.resolve():
        shutil.copy2(exported_path, onnx_out)
    return onnx_out, "onnx"


def _upload_artifact(
    callback_url: str,
    job_id: str,
    job_token: str,
    artifact_path: Path,
    metadata: dict[str, Any],
    max_retries: int = 3,
) -> bool:
    """Upload exported ONNX/NCNN artifact + metadata_json to Raspberry Pi webhook."""
    if not callback_url:
        logger.warning("callback_url trống; bỏ qua upload artifact, giữ bản sao tại %s", WORKING_DIR)
        return False

    import requests

    url = f"{callback_url.rstrip('/')}/api/training/jobs/{job_id}/artifact"
    headers = {"X-Job-Token": job_token} if job_token else {}
    metadata_str = json.dumps(metadata, ensure_ascii=False)
    content_type = "application/zip" if artifact_path.suffix.lower() == ".zip" else "application/octet-stream"

    for attempt in range(1, max_retries + 1):
        try:
            with artifact_path.open("rb") as af:
                files = {"artifact_file": (artifact_path.name, af, content_type)}
                data = {"metadata_json": metadata_str}
                resp = requests.post(url, headers=headers, files=files, data=data, timeout=180)
            if 200 <= resp.status_code < 300:
                logger.info("Upload artifact thành công (HTTP %s).", resp.status_code)
                return True
            logger.warning(
                "Upload artifact lần %d/%d thất bại (HTTP %s): %s",
                attempt,
                max_retries,
                resp.status_code,
                resp.text[:300],
            )
        except Exception as exc:
            logger.warning("Upload artifact lần %d/%d lỗi: %s", attempt, max_retries, exc)
        if attempt < max_retries:
            time.sleep(5 * attempt)

    logger.error(
        "Không thể gửi webhook artifact sau %d lần. Bản sao đã lưu tại %s để Pi pull fallback.",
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
    mode = str(config.get("mode") or "manual").strip().lower()
    base_weights_file = str(config["base_weights_file"])
    model_family = str(config.get("model_family") or "YOLO")
    model_name = str(config.get("model_name") or f"{model_family} · Fine-tuned · Dashboard")
    class_names: list[str] = list(config["class_names"])
    existing_count: int | None = (
        int(config["existing_count"]) if config.get("existing_count") is not None else None
    )
    manual_boxes: list[dict[str, Any]] = list(config.get("manual_boxes") or [])
    epochs: int = int(config.get("epochs", 15))
    imgsz: int = int(config.get("imgsz", 320))
    batch: int = int(config.get("batch", 8))
    export_format: str = str(config.get("export_format") or "onnx").strip().lower()
    callback_url: str = str(config.get("callback_url") or "")
    job_token: str = str(config.get("job_token") or "")
    image_order: list[str] | None = config.get("image_order")

    _ensure_dependencies(export_format)

    try:
        if mode not in {"manual", "reviewed_autolabel"}:
            raise ValueError(f"Chế độ mode không hợp lệ: {mode!r} (chỉ hỗ trợ 'manual' hoặc 'reviewed_autolabel').")

        _post_callback(
            callback_url,
            job_id,
            job_token,
            {
                "stage": "prepare",
                "status": "extracting",
                "progress": 2,
                "epoch": 0,
                "epochs": epochs,
                "message": f"Kaggle GPU đang chuẩn bị tập dữ liệu ({mode})...",
            },
        )

        image_paths = _discover_images(JOB_INPUT_DIR, image_order=image_order)
        base_weights_path = _resolve_weights(BASE_WEIGHTS_DIR, base_weights_file)

        import torch
        from ultralytics import YOLO

        WORKING_DIR.mkdir(parents=True, exist_ok=True)
        dataset_dir = WORKING_DIR / f"dataset_{job_id}"
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)

        model = YOLO(str(base_weights_path))
        if mode == "manual":
            data_yaml, box_count = _prepare_dataset_manual(
                image_paths=image_paths,
                dataset_dir=dataset_dir,
                base_model=model,
                class_names=class_names,
                imgsz=imgsz,
                existing_count=existing_count,
                manual_boxes=manual_boxes,
            )
        else:
            data_yaml, box_count = _prepare_dataset_reviewed_autolabel(
                image_paths=image_paths,
                dataset_dir=dataset_dir,
                input_dir=JOB_INPUT_DIR,
                class_names=class_names,
            )

        logger.info("Dataset ready (%s): %d images, %d boxes.", mode, len(image_paths), box_count)
        _post_callback(
            callback_url,
            job_id,
            job_token,
            {
                "stage": "training",
                "status": "training",
                "progress": 5,
                "epoch": 0,
                "epochs": epochs,
                "message": f"Bắt đầu huấn luyện trên Kaggle GPU ({len(class_names)} class, {box_count} box).",
            },
        )

        last_metrics: dict[str, float] = {}

        def on_epoch_end(trainer: Any) -> None:
            epoch = min(int(trainer.epoch) + 1, epochs)
            total_epochs = int(getattr(trainer, "epochs", epochs) or epochs)
            metrics = getattr(trainer, "metrics", {}) or {}
            clean_metrics: dict[str, float] = {}
            if isinstance(metrics, dict):
                for key, value in metrics.items():
                    try:
                        clean_metrics[str(key)] = float(value)
                    except (TypeError, ValueError):
                        continue
            last_metrics.clear()
            last_metrics.update(clean_metrics)
            # Reserve 95..100 for edge export & artifact upload
            progress = min(94, max(5, int(epoch * 94 / max(total_epochs, 1))))
            _post_callback(
                callback_url,
                job_id,
                job_token,
                {
                    "stage": "training",
                    "status": "training",
                    "progress": progress,
                    "epoch": epoch,
                    "epochs": total_epochs,
                    "metrics": clean_metrics,
                    "message": f"Kaggle GPU đang huấn luyện epoch {epoch}/{total_epochs}.",
                },
                timeout=5.0,
            )

        model.add_callback("on_train_epoch_end", on_epoch_end)
        runs_dir = WORKING_DIR / "runs"
        effective_batch = batch if torch.cuda.is_available() else min(batch, 4)
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            project=str(runs_dir),
            name=job_id,
            exist_ok=True,
            batch=effective_batch,
            workers=min(4, max(0, (os.cpu_count() or 2) - 1)),
            plots=False,
            save=True,
            verbose=False,
        )

        best_pt = runs_dir / job_id / "weights" / "best.pt"
        if not best_pt.is_file():
            raise RuntimeError("Huấn luyện kết thúc nhưng không tìm thấy weights/best.pt.")

        _post_callback(
            callback_url,
            job_id,
            job_token,
            {
                "stage": "export",
                "status": "training",
                "progress": 96,
                "epoch": epochs,
                "epochs": epochs,
                "metrics": last_metrics,
                "message": f"Đang xuất model sang {export_format.upper()} ({imgsz}x{imgsz}) cho Raspberry Pi 4...",
            },
        )

        artifact_path, runtime_name = _export_for_edge(
            best_pt=best_pt,
            export_format=export_format,
            imgsz=imgsz,
        )

        metadata: dict[str, Any] = {
            "model_name": model_name,
            "model_family": model_family,
            "class_names": class_names,
            "imgsz": imgsz,
            "runtime": runtime_name,
            "export_format": runtime_name,
            "source_model": base_weights_file,
            "auto_labeled": mode == "reviewed_autolabel",
            "mode": mode,
            "training_images": len(image_paths),
            "job_id": job_id,
            "trained_at": time.time(),
            "metrics": last_metrics,
            "artifact_filename": artifact_path.name,
        }
        metadata_path = WORKING_DIR / "training_metadata.json"
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        _post_callback(
            callback_url,
            job_id,
            job_token,
            {
                "stage": "upload",
                "status": "downloading_artifact",
                "progress": 98,
                "epoch": epochs,
                "epochs": epochs,
                "metrics": last_metrics,
                "message": f"Đang gửi {artifact_path.name} ({artifact_path.stat().st_size / (1024 * 1024):.1f} MB) về Raspberry Pi...",
            },
        )

        _upload_artifact(
            callback_url=callback_url,
            job_id=job_id,
            job_token=job_token,
            artifact_path=artifact_path,
            metadata=metadata,
        )
        logger.info("Process 2 (GPU train & export) hoàn tất cho job %s.", job_id)
    except Exception as exc:
        logger.exception("GPU train worker failed for job %s", job_id)
        _post_callback(
            callback_url,
            job_id,
            job_token,
            {
                "stage": "training",
                "status": "failed",
                "message": "Huấn luyện trên Kaggle GPU thất bại.",
                "error": str(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
