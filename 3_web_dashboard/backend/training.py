"""Dashboard-triggered YOLO fine-tuning jobs."""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import stat
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional

import yaml

from .config import MODEL_DEV_DIR
from .model_registry import ModelRegistry

logger = logging.getLogger("blindnav.training")

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
MAX_EXTRACTED_BYTES = 8 * 1024 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 50_000
MAX_UPLOAD_IMAGES = 200
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_class_names(value: str) -> List[str]:
    names = [name.strip() for line in value.splitlines() for name in line.split(",")]
    names = [name for name in names if name]
    if not names:
        raise ValueError("Vui lòng nhập ít nhất một tên class.")
    if len(names) > 100:
        raise ValueError("Tối đa 100 class cho một lần fine-tuning.")
    if any(len(name) > 64 for name in names):
        raise ValueError("Tên class không được dài quá 64 ký tự.")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Tên class không được trùng nhau.")
    return names


def parse_new_annotations(names_json: str, boxes_json: str, existing: List[str], image_count: int):
    """Validate new class names and normalized boxes indexed by upload order."""
    try:
        names = json.loads(names_json)
        boxes = json.loads(boxes_json)
    except (ValueError, TypeError) as exc:
        raise ValueError("Dữ liệu nhãn mới không hợp lệ.") from exc
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("Danh sách class mới không hợp lệ.")
    names = [n.strip() for n in names]
    if any(not n or len(n) > 64 for n in names) or len(existing) + len(names) > 100:
        raise ValueError("Tên class phải dài 1–64 ký tự, tổng số class tối đa 100.")
    if len({n.casefold() for n in existing + names}) != len(existing + names):
        raise ValueError("Tên class không được trùng class đã có hoặc class mới khác.")
    if not isinstance(boxes, list):
        raise ValueError("Danh sách bounding box không hợp lệ.")
    seen = set()
    for box in boxes:
        if not isinstance(box, dict):
            raise ValueError("Bounding box không hợp lệ.")
        i, c = box.get("image"), box.get("class")
        coords = box.get("xywh")
        if (type(i) is not int or not 0 <= i < image_count or type(c) is not int
                or not 0 <= c < len(names) or not isinstance(coords, list) or len(coords) != 4
                or not all(type(v) in (int, float) and 0 <= v <= 1 for v in coords)):
            raise ValueError("Tọa độ hoặc class của bounding box không hợp lệ.")
        x, y, w, h = coords
        if w <= 0 or h <= 0 or x - w / 2 < -1e-6 or y - h / 2 < -1e-6 or x + w / 2 > 1.000001 or y + h / 2 > 1.000001:
            raise ValueError("Bounding box phải nằm trong ảnh.")
        seen.add(c)
    if len(seen) != len(names):
        raise ValueError("Mỗi class mới cần ít nhất một bounding box được vẽ trên ảnh.")
    return names, boxes


def _box_iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = max(0, min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2))
    height = max(0, min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
    intersection = width * height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0


def _build_auto_labeled_dataset(
    image_paths: List[Path],
    destination: Path,
    model: Any,
    class_names: List[str],
    imgsz: int,
    existing_count: Optional[int] = None,
    manual_boxes: Optional[List[Dict[str, Any]]] = None,
) -> tuple[Path, int]:
    """Create a small YOLO dataset by pseudo-labeling images with the selected model."""
    if not image_paths:
        raise ValueError("Tải lên ít nhất một ảnh.")
    if not class_names:
        raise ValueError("Checkpoint đã chọn không có thông tin class.")

    destination.mkdir(parents=True, exist_ok=False)
    train_images = destination / "images" / "train"
    train_labels = destination / "labels" / "train"
    val_images = destination / "images" / "val"
    val_labels = destination / "labels" / "val"
    for path in (train_images, train_labels, val_images, val_labels):
        path.mkdir(parents=True, exist_ok=True)

    # With fewer than five photos, use them for both splits so a one-image
    # upload can still run. Larger uploads hold out roughly one fifth for val.
    if len(image_paths) < 5:
        val_indexes = set(range(len(image_paths)))
    else:
        val_indexes = set(range(4, len(image_paths), 5))

    total_boxes = 0
    for index, source_path in enumerate(image_paths):
        image_boxes = [box for box in manual_boxes or [] if box["image"] == index]
        results = model.predict(
            source=str(source_path),
            imgsz=imgsz,
            conf=0.20,
            verbose=False,
            save=False,
        )
        if not results:
            raise ValueError(f"Không đọc được ảnh: {source_path.name}")

        boxes = results[0].boxes
        label_rows: List[str] = []
        if boxes is not None and len(boxes):
            xywhn = boxes.xywhn.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()
            for class_id_value, coords in zip(class_ids, xywhn):
                class_id = int(class_id_value)
                if class_id < 0 or class_id >= (existing_count if existing_count is not None else len(class_names)):
                    continue
                if any(_box_iou(coords, box["xywh"]) >= 0.5 for box in image_boxes):
                    continue
                label_rows.append(
                    f"{class_id} " + " ".join(f"{float(value):.6f}" for value in coords)
                )
        for box in image_boxes:
            class_id = (existing_count if existing_count is not None else len(class_names)) + box["class"]
            label_rows.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in box["xywh"]))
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
        raise ValueError(
            "Model không tìm thấy vật thể nào trong ảnh. Hãy chọn ảnh có vật thể thuộc class của checkpoint."
        )

    data_yaml = destination / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(destination.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": class_names,
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml, total_boxes


def _extract_dataset(archive_path: Path, destination: Path, class_names: List[str]) -> Path:
    destination.mkdir(parents=True, exist_ok=False)
    root = destination.resolve()

    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if not members or len(members) > MAX_ARCHIVE_MEMBERS:
            raise ValueError(f"Dataset phải có từ 1 đến {MAX_ARCHIVE_MEMBERS} file.")
        total_size = sum(member.file_size for member in members)
        if total_size > MAX_EXTRACTED_BYTES:
            raise ValueError("Dataset giải nén vượt quá giới hạn 8 GiB.")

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
                raise ValueError(f"ZIP chứa đường dẫn hoặc mục không an toàn: {member.filename!r}")
            target = (root / Path(*member_path.parts)).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Đường dẫn ZIP nằm ngoài thư mục dataset: {member.filename!r}") from exc

        archive.extractall(root)

    data_files = list(root.rglob("data.yaml")) + list(root.rglob("data.yml"))
    if len(data_files) != 1:
        raise ValueError("ZIP phải chứa đúng một file data.yaml hoặc data.yml.")
    data_file = data_files[0]
    config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Nội dung data.yaml không hợp lệ.")

    extraction_root = data_file.parent.resolve()
    declared_root = config.get("path")
    dataset_root = extraction_root
    if isinstance(declared_root, str) and declared_root and not Path(declared_root).is_absolute():
        dataset_root = (extraction_root / declared_root).resolve()
    try:
        dataset_root.relative_to(root)
    except ValueError as exc:
        raise ValueError("Đường dẫn path trong data.yaml nằm ngoài ZIP.") from exc

    normalized_splits: Dict[str, Any] = {}
    for split in ("train", "val"):
        value = config.get(split)
        if isinstance(value, str):
            paths = [value]
        elif isinstance(value, list) and value and all(isinstance(item, str) for item in value):
            paths = value
        else:
            raise ValueError(f"data.yaml cần khai báo đường dẫn {split} hợp lệ.")
        resolved_paths = []
        for value_path in paths:
            candidate = Path(value_path)
            if candidate.is_absolute():
                raise ValueError(f"Đường dẫn {split} phải tương đối với thư mục dataset.")
            resolved = (dataset_root / candidate).resolve()
            try:
                resolved.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Đường dẫn {split} thoát khỏi thư mục dataset.") from exc
            if not resolved.exists():
                raise ValueError(f"Không tìm thấy dữ liệu {split}: {value_path}")
            resolved_paths.append(str(resolved))
        normalized_splits[split] = resolved_paths if isinstance(value, list) else resolved_paths[0]

    yaml_names = config.get("names")
    if isinstance(yaml_names, dict):
        yaml_names = [yaml_names[key] for key in sorted(yaml_names, key=lambda item: int(item))]
    if yaml_names is not None and (not isinstance(yaml_names, list) or len(yaml_names) != len(class_names)):
        raise ValueError("Số class trong data.yaml phải khớp với số tên class đã nhập.")
    if "nc" in config and int(config["nc"]) != len(class_names):
        raise ValueError("Giá trị nc trong data.yaml phải khớp với số tên class đã nhập.")

    normalized = {
        "path": str(dataset_root),
        **normalized_splits,
        "nc": len(class_names),
        "names": {index: name for index, name in enumerate(class_names)},
    }
    prepared_path = destination / "dashboard_data.yaml"
    prepared_path.write_text(yaml.safe_dump(normalized, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return prepared_path


class TrainingManager:
    def __init__(
        self,
        registry: ModelRegistry,
        activate_model: Callable[[str], Dict[str, Any]],
    ) -> None:
        self.registry = registry
        self.activate_model = activate_model
        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._active_job_id: Optional[str] = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blindnav-training")
        self._upload_root = MODEL_DEV_DIR / "datasets" / "dashboard_uploads"
        self._run_root = MODEL_DEV_DIR / "runs" / "dashboard_finetuning"

    def list_models(self) -> List[Dict[str, Any]]:
        self.registry.refresh()
        result = []
        for item in self.registry.list_models():
            spec = self.registry.get(item["id"])
            if spec is not None and spec.runtime == "pytorch":
                result.append({
                    "id": spec.id,
                    "name": spec.name,
                    "family": spec.family,
                    "dataset": spec.dataset,
                    "imgsz": spec.imgsz,
                    "available": spec.available and Path(spec.path).is_file(),
                })
        return result

    def start(
        self,
        *,
        image_paths: List[Path],
        model_id: str,
        model_path: Path,
        model_name: str,
        model_family: str,
        class_names: List[str],
        epochs: int,
        imgsz: int,
        existing_count: Optional[int] = None,
        manual_boxes: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._active_job_id:
                active = self._jobs.get(self._active_job_id, {})
                if active.get("status") in {"queued", "extracting", "training"}:
                    raise RuntimeError("Đang có một tác vụ fine-tuning chạy. Hãy đợi tác vụ đó hoàn tất.")

            job_id = uuid.uuid4().hex[:12]
            now = time.time()
            job = {
                "id": job_id,
                "status": "queued",
                "progress": 0,
                "epoch": 0,
                "epochs": epochs,
                "message": f"Đã nhận {len(image_paths)} ảnh, đang chờ bắt đầu.",
                "model_id": model_id,
                "model_name": model_name,
                "class_names": class_names,
                "image_count": len(image_paths),
                "created_at": now,
                "updated_at": now,
                "metrics": {},
                "logs": [],
                "error": None,
                "activation": "pending",
                "activation_error": None,
                "model_artifact": None,
            }
            self._jobs[job_id] = job
            self._active_job_id = job_id
            self._executor.submit(
                self._run,
                job_id,
                image_paths,
                model_path,
                model_family,
                class_names,
                epochs,
                imgsz,
                existing_count,
                manual_boxes,
            )
            return copy.deepcopy(job)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(job) for job in sorted(
                self._jobs.values(), key=lambda item: item["created_at"], reverse=True
            )[:20]]

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.update(fields)
            job["updated_at"] = time.time()

    def _log(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["logs"].append(message)
            job["logs"] = job["logs"][-100:]
            job["updated_at"] = time.time()

    def _run(
        self,
        job_id: str,
        image_paths: List[Path],
        model_path: Path,
        model_family: str,
        class_names: List[str],
        epochs: int,
        imgsz: int,
        existing_count: Optional[int] = None,
        manual_boxes: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        dataset_dir = self._upload_root / job_id
        run_dir = self._run_root / job_id
        try:
            self._update(job_id, status="extracting", message="Model đang tự gán nhãn cho ảnh tải lên.")
            self._log(job_id, f"Tự gán nhãn {len(image_paths)} ảnh bằng checkpoint {model_path.name}.")

            import torch
            from ultralytics import YOLO

            model = YOLO(str(model_path))
            data_yaml, box_count = _build_auto_labeled_dataset(
                image_paths=image_paths,
                destination=dataset_dir,
                model=model,
                class_names=class_names,
                imgsz=imgsz,
                existing_count=existing_count,
                manual_boxes=manual_boxes,
            )
            self._log(job_id, f"Tạo được {box_count} nhãn vật thể trên {len(image_paths)} ảnh.")
            self._update(job_id, status="training", message="Đang fine-tuning model.")
            self._log(job_id, f"Bắt đầu fine-tuning với {len(class_names)} class.")
            batch_size = 4 if torch.cuda.is_available() else 2

            def on_epoch_end(trainer: Any) -> None:
                epoch = min(int(trainer.epoch) + 1, epochs)
                total_epochs = int(getattr(trainer, "epochs", epochs) or epochs)
                metrics = getattr(trainer, "metrics", {}) or {}
                clean_metrics = {}
                if isinstance(metrics, dict):
                    for key, value in metrics.items():
                        try:
                            clean_metrics[str(key)] = float(value)
                        except (TypeError, ValueError):
                            continue
                self._update(
                    job_id,
                    progress=min(99, int(epoch * 100 / max(total_epochs, 1))),
                    epoch=epoch,
                    epochs=total_epochs,
                    message=f"Đang huấn luyện epoch {epoch}/{total_epochs}.",
                    metrics=clean_metrics,
                )

            model.add_callback("on_train_epoch_end", on_epoch_end)
            model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                project=str(self._run_root),
                name=job_id,
                exist_ok=True,
                batch=batch_size,
                workers=min(4, max(0, (os.cpu_count() or 2) - 1)),
                plots=False,
                save=True,
                verbose=False,
            )

            best_path = run_dir / "weights" / "best.pt"
            if not best_path.is_file():
                raise RuntimeError("Huấn luyện kết thúc nhưng không tìm thấy weights/best.pt.")

            metadata = {
                "model_name": f"{model_family} · Fine-tuned · Dashboard",
                "model_family": model_family,
                "class_names": class_names,
                "imgsz": imgsz,
                "source_model": str(model_path),
                "auto_labeled": True,
                "training_images": len(image_paths),
                "job_id": job_id,
                "trained_at": time.time(),
            }
            (run_dir / "training_metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.registry.refresh()
            trained_spec = next(
                (
                    spec for item in self.registry.list_models()
                    if (spec := self.registry.get(item["id"])) is not None
                    and Path(spec.path).resolve() == best_path.resolve()
                ),
                None,
            )
            if trained_spec is None:
                raise RuntimeError("Checkpoint đã tạo nhưng không được thêm vào model registry.")
            del model
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self._update(
                job_id,
                progress=100,
                epoch=epochs,
                message="Fine-tuning hoàn tất, model mới đã được đăng ký.",
                model_artifact=str(best_path),
                trained_model_id=trained_spec.id,
            )
            try:
                self.activate_model(trained_spec.id)
            except Exception as exc:
                logger.exception("Could not activate fine-tuned model %s", trained_spec.id)
                self._update(
                    job_id,
                    status="completed",
                    activation="failed",
                    activation_error=str(exc),
                    message="Fine-tuning hoàn tất; model đã lưu nhưng chưa thể chuyển sang model mới.",
                )
            else:
                self._update(job_id, status="completed", activation="activated")
                self._log(job_id, "Đã chuyển dashboard sang model mới.")
        except Exception as exc:
            logger.exception("Fine-tuning job %s failed", job_id)
            self._update(
                job_id,
                status="failed",
                message="Fine-tuning thất bại.",
                error=str(exc),
            )
            self._log(job_id, f"Lỗi: {exc}")
        finally:
            if image_paths:
                try:
                    shutil.rmtree(image_paths[0].parent)
                except FileNotFoundError:
                    pass
                except OSError:
                    logger.warning("Could not remove uploaded images in %s", image_paths[0].parent, exc_info=True)
            try:
                shutil.rmtree(dataset_dir)
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Could not remove extracted dataset %s", dataset_dir, exc_info=True)
            finally:
                with self._lock:
                    if self._active_job_id == job_id:
                        self._active_job_id = None
