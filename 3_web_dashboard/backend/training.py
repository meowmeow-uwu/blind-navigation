"""Dashboard-triggered YOLO fine-tuning jobs (Local PyTorch & Remote Kaggle API)."""

from __future__ import annotations

import copy
import hmac
import json
import logging
import os
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional

import yaml

from .config import BACKEND_DIR, MODEL_DEV_DIR, ROD_CLASSES
from .model_registry import ModelRegistry, check_runtime_available

logger = logging.getLogger("blindnav.training")

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
MAX_EXTRACTED_BYTES = 8 * 1024 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 50_000
MAX_UPLOAD_IMAGES = 200
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Webhook & Kaggle remote fine-tuning limits (Section 4.1 & 4.2)
MAX_WEBHOOK_PAYLOAD_BYTES = 80 * 1024 * 1024
MAX_ARTIFACT_EXTRACTED_BYTES = 500 * 1024 * 1024
MAX_BUNDLE_EXTRACTED_BYTES = 200 * 1024 * 1024
MAX_BUNDLE_MEMBERS = 5_000

CPU_TOKEN_TTL_S = 30 * 60
GPU_TOKEN_TTL_S = 90 * 60
CPU_KERNEL_TIMEOUT_S = 15 * 60
GPU_KERNEL_TIMEOUT_S = 60 * 60
REVIEW_TIMEOUT_S = 30 * 60
POLL_INTERVAL_S = 15.0
WEBHOOK_FALLBACK_GRACE_S = 30.0
MAX_DASHBOARD_RUNS_KEEP = int(os.environ.get("BLINDNAV_MAX_SAVED_RUNS", "5"))

ACTIVE_JOB_STATUSES = {
    "queued",
    "extracting",
    "uploading_kaggle",
    "kaggle_cpu_autolabel",
    "awaiting_review",
    "uploading_kaggle_gpu",
    "kaggle_gpu_queued",
    "training",
    "downloading_artifact",
}

TERMINAL_JOB_STATUSES = {"completed", "failed", "cancelled"}

KAGGLE_WORKERS_DIR = BACKEND_DIR / "kaggle_workers"

KAGGLE_BASE_MODELS: List[Dict[str, Any]] = [
    {
        "id": "kaggle_pt_yolo26n_rod",
        "name": "YOLO26n · ROD-25 · Kaggle GPU",
        "family": "YOLO26n",
        "dataset": "ROD-25",
        "imgsz": 320,
        "weights_file": "yolo26n.pt",
        "classes": list(ROD_CLASSES),
    },
    {
        "id": "kaggle_pt_yolo12n_rod",
        "name": "YOLO12n · ROD-25 · Kaggle GPU",
        "family": "YOLO12n",
        "dataset": "ROD-25",
        "imgsz": 320,
        "weights_file": "yolo12n.pt",
        "classes": list(ROD_CLASSES),
    },
    {
        "id": "kaggle_pt_yolo11n_rod",
        "name": "YOLO11n · ROD-25 · Kaggle GPU",
        "family": "YOLO11n",
        "dataset": "ROD-25",
        "imgsz": 320,
        "weights_file": "yolo11n.pt",
        "classes": list(ROD_CLASSES),
    },
    {
        "id": "kaggle_pt_yolov8n_rod",
        "name": "YOLOv8n · ROD-25 · Kaggle GPU",
        "family": "YOLOv8n",
        "dataset": "ROD-25",
        "imgsz": 320,
        "weights_file": "yolov8n.pt",
        "classes": list(ROD_CLASSES),
    },
]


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


def parse_new_annotations(
    names_json: str,
    boxes_json: str,
    existing: List[str],
    image_count: int,
    allow_unlabeled: bool = False,
):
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
        if (
            type(i) is not int
            or not 0 <= i < image_count
            or type(c) is not int
            or not 0 <= c < len(names)
            or not isinstance(coords, list)
            or len(coords) != 4
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in coords)
        ):
            raise ValueError("Tọa độ hoặc class của bounding box không hợp lệ.")
        x, y, w, h = coords
        if (
            w <= 0
            or h <= 0
            or x - w / 2 < -1e-6
            or y - h / 2 < -1e-6
            or x + w / 2 > 1.000001
            or y + h / 2 > 1.000001
        ):
            raise ValueError("Bounding box phải nằm trong ảnh.")
        seen.add(c)
    if len(seen) != len(names) and (boxes or not allow_unlabeled):
        raise ValueError("Mỗi class mới cần ít nhất một bounding box được vẽ trên ảnh.")
    return names, boxes


def parse_text_prompts(value: str, names: List[str]) -> List[str]:
    try:
        prompts = json.loads(value)
    except ValueError as exc:
        raise ValueError("Mô tả class không hợp lệ.") from exc
    if prompts == []:
        return list(names)
    if (
        not isinstance(prompts, list)
        or len(prompts) != len(names)
        or not all(isinstance(p, str) and 0 < len(p.strip()) <= 200 for p in prompts)
    ):
        raise ValueError("Nhập một mô tả tiếng Anh cho mỗi class mới.")
    if len({p.strip().casefold() for p in prompts}) != len(prompts):
        raise ValueError("Mô tả cho các class mới phải khác nhau.")
    return [p.strip() for p in prompts]


def _box_iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = max(0, min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2))
    height = max(0, min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
    intersection = width * height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0


def safe_extract_zip(
    archive_path: Path,
    destination: Path,
    *,
    max_extracted_bytes: int = MAX_EXTRACTED_BYTES,
    max_members: int = MAX_ARCHIVE_MEMBERS,
    exist_ok: bool = False,
) -> Path:
    """Safely extract a ZIP archive, blocking zip-slip, symlinks, encrypted entries, and zip bombs."""
    destination.mkdir(parents=True, exist_ok=exist_ok)
    root = destination.resolve()

    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if not members or len(members) > max_members:
            raise ValueError(f"Archive phải có từ 1 đến {max_members} file.")
        total_size = sum(member.file_size for member in members)
        if total_size > max_extracted_bytes:
            limit_mb = max_extracted_bytes // (1024 * 1024)
            raise ValueError(f"Archive giải nén vượt quá giới hạn {limit_mb} MiB.")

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
                raise ValueError(f"Đường dẫn ZIP nằm ngoài thư mục đích: {member.filename!r}") from exc

        archive.extractall(root)
    return root


def _build_auto_labeled_dataset(
    image_paths: List[Path],
    destination: Path,
    model: Any,
    class_names: List[str],
    imgsz: int,
    existing_count: Optional[int] = None,
    manual_boxes: Optional[List[Dict[str, Any]]] = None,
    world_model: Any = None,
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
    world_counts = {}
    for index, source_path in enumerate(image_paths):
        image_boxes = [box for box in manual_boxes or [] if box["image"] == index]
        if world_model is not None:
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
                for cls, coords in zip(
                    world_boxes.cls.detach().cpu().tolist(),
                    world_boxes.xywhn.detach().cpu().tolist(),
                ):
                    cls = int(cls)
                    if existing_count is not None and 0 <= cls < len(class_names) - existing_count:
                        image_boxes.append({"class": cls, "xywh": coords})
                        world_counts[cls] = world_counts.get(cls, 0) + 1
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

    if world_model is not None and existing_count is not None:
        missing = [name for i, name in enumerate(class_names[existing_count:]) if not world_counts.get(i)]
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
    root = safe_extract_zip(
        archive_path,
        destination,
        max_extracted_bytes=MAX_EXTRACTED_BYTES,
        max_members=MAX_ARCHIVE_MEMBERS,
        exist_ok=False,
    )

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


class KaggleTrainingBackend:
    """Handles Kaggle CLI dataset/kernel orchestration and status polling."""

    def __init__(self, workers_dir: Path = KAGGLE_WORKERS_DIR) -> None:
        self.workers_dir = workers_dir

    @property
    def public_url(self) -> str:
        return os.environ.get("BLINDNAV_PUBLIC_URL", "").strip().rstrip("/")

    @property
    def username(self) -> str:
        return os.environ.get("BLINDNAV_KAGGLE_USERNAME", "").strip()

    @property
    def base_dataset(self) -> str:
        default = f"{self.username}/blindnav-base-weights" if self.username else ""
        return os.environ.get("BLINDNAV_KAGGLE_BASE_DATASET", default).strip()

    @property
    def job_dataset(self) -> str:
        default = f"{self.username}/blindnav-job-input" if self.username else ""
        return os.environ.get("BLINDNAV_KAGGLE_JOB_DATASET", default).strip()

    @property
    def cpu_kernel(self) -> str:
        default = f"{self.username}/blindnav-autolabel-cpu" if self.username else ""
        return os.environ.get("BLINDNAV_KAGGLE_CPU_KERNEL", default).strip()

    @property
    def gpu_kernel(self) -> str:
        default = f"{self.username}/blindnav-finetune-gpu" if self.username else ""
        return os.environ.get("BLINDNAV_KAGGLE_GPU_KERNEL", default).strip()

    @property
    def export_format(self) -> str:
        fmt = os.environ.get("BLINDNAV_EXPORT_FORMAT", "onnx").strip().lower()
        return fmt if fmt in {"onnx", "ncnn"} else "onnx"

    def _has_credentials(self) -> bool:
        config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
        if (config_dir / "kaggle.json").is_file() or (config_dir / "access_token").is_file():
            return True
        return bool(
            os.environ.get("KAGGLE_API_TOKEN")
            or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        )
    
    def is_available(self) -> bool:
        url = self.public_url
        has_valid_url = url.startswith("http://") or url.startswith("https://")
        return bool(self._has_credentials() and has_valid_url and self.username)

    def list_models(self) -> List[Dict[str, Any]]:
        available = self.is_available()
        return [
            {
                "id": item["id"],
                "name": item["name"],
                "family": item["family"],
                "dataset": item["dataset"],
                "imgsz": item["imgsz"],
                "available": available,
            }
            for item in KAGGLE_BASE_MODELS
        ]

    def get_base_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        for item in KAGGLE_BASE_MODELS:
            if item["id"] == model_id:
                result = copy.deepcopy(item)
                result["available"] = self.is_available()
                return result
        return None

    def run_cli(self, args: List[str], timeout: float = 300.0) -> subprocess.CompletedProcess:
        cmd = ["kaggle", *args]
        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).parent)
        env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
        logger.info("Running Kaggle CLI: %s", " ".join(cmd))
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )

    def push_dataset(self, staging_dir: Path, message: str) -> None:
        """Push private job-input dataset (tries version update first, falls back to create)."""
        if not self.job_dataset:
            raise RuntimeError("Thiếu cấu hình BLINDNAV_KAGGLE_JOB_DATASET hoặc BLINDNAV_KAGGLE_USERNAME.")
        metadata_path = staging_dir / "dataset-metadata.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "title": "BlindNav Job Input",
                    "id": self.job_dataset,
                    "licenses": [{"name": "CC0-1.0"}],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        res = self.run_cli(
            ["datasets", "version", "-p", str(staging_dir), "-m", message, "--dir-mode", "zip"],
            timeout=300.0,
        )
        if res.returncode == 0:
            return
        combined = f"{res.stdout}\n{res.stderr}".lower()
        if "404" in combined or "not found" in combined or "does not exist" in combined:
            create_res = self.run_cli(
                ["datasets", "create", "-p", str(staging_dir), "--dir-mode", "zip"],
                timeout=300.0,
            )
            if create_res.returncode == 0:
                return
            raise RuntimeError(
                f"Kaggle datasets create thất bại: {(create_res.stderr or create_res.stdout).strip()}"
            )
        raise RuntimeError(f"Kaggle datasets version thất bại: {(res.stderr or res.stdout).strip()}")

    def push_kernel(self, *, stage: str, staging_kernel_dir: Path) -> str:
        """Prepare templated kernel-metadata.json + worker script and push to Kaggle."""
        if stage == "cpu":
            template_dir = self.workers_dir / "cpu_autolabel"
            code_file = "autolabel_worker.py"
            kernel_slug = self.cpu_kernel
            title = "BlindNav Autolabel CPU"
            enable_gpu = "false"
        elif stage == "gpu":
            template_dir = self.workers_dir / "gpu_train"
            code_file = "train_worker.py"
            kernel_slug = self.gpu_kernel
            title = "BlindNav Finetune GPU"
            enable_gpu = "true"
        else:
            raise ValueError(f"Unsupported Kaggle kernel stage: {stage!r}")

        if not kernel_slug or not self.base_dataset or not self.job_dataset:
            raise RuntimeError("Thiếu cấu hình slug Kaggle kernel hoặc dataset.")

        src_script = template_dir / code_file
        if not src_script.is_file():
            raise FileNotFoundError(f"Không tìm thấy worker script: {src_script}")

        if staging_kernel_dir.exists():
            shutil.rmtree(staging_kernel_dir)
        staging_kernel_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_script, staging_kernel_dir / code_file)

        metadata = {
            "id": kernel_slug,
            "title": title,
            "code_file": code_file,
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": enable_gpu,
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [self.base_dataset, self.job_dataset],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (staging_kernel_dir / "kernel-metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        last_err = ""
        for attempt in range(1, 4):
            res = self.run_cli(["kernels", "push", "-p", str(staging_kernel_dir)], timeout=180.0)
            if res.returncode == 0:
                break
            last_err = (res.stderr or res.stdout).strip()
            if attempt < 3:
                time.sleep(5.0)
        else:
            raise RuntimeError(f"Kaggle kernels push ({stage}) thất bại sau 3 lần thử: {last_err}")
        return kernel_slug

    def get_kernel_status(self, kernel_slug: str) -> str:
        """Query `kaggle kernels status <slug>` and normalize state."""
        res = self.run_cli(["kernels", "status", kernel_slug], timeout=45.0)
        text = f"{res.stdout}\n{res.stderr}".upper()
        for state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "RUNNING", "QUEUED"):
            if state in text:
                return state
        return "UNKNOWN"

    def pull_kernel_output(self, kernel_slug: str, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        res = self.run_cli(["kernels", "output", kernel_slug, "-p", str(dest_dir)], timeout=300.0)
        if res.returncode != 0:
            raise RuntimeError(f"Kaggle kernels output thất bại: {(res.stderr or res.stdout).strip()}")
        return dest_dir


class TrainingManager:
    def __init__(
        self,
        registry: ModelRegistry,
        activate_model: Callable[[str], Dict[str, Any]],
        kaggle_backend: Optional[KaggleTrainingBackend] = None,
    ) -> None:
        self.registry = registry
        self.activate_model = activate_model
        self.kaggle = kaggle_backend or KaggleTrainingBackend()
        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._job_contexts: Dict[str, Dict[str, Any]] = {}
        self._job_tokens: Dict[str, Dict[str, Any]] = {}
        self._reviews: Dict[str, threading.Event] = {}
        self._review_timers: Dict[str, threading.Timer] = {}
        self._active_job_id: Optional[str] = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blindnav-training")
        self._upload_root = MODEL_DEV_DIR / "datasets" / "dashboard_uploads"
        self._run_root = MODEL_DEV_DIR / "runs" / "dashboard_finetuning"

    def get_backend_mode(self) -> str:
        mode = os.environ.get("BLINDNAV_TRAINING_BACKEND", "local").strip().lower()
        return "kaggle" if mode == "kaggle" else "local"

    def is_available(self) -> bool:
        if self.get_backend_mode() == "kaggle":
            return self.kaggle.is_available()
        return check_runtime_available("pytorch")

    def list_models(self) -> List[Dict[str, Any]]:
        if self.get_backend_mode() == "kaggle":
            return self.kaggle.list_models()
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

    def get_model_for_training(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Resolve a base model record for either Kaggle or Local PyTorch fine-tuning."""
        if self.get_backend_mode() == "kaggle":
            return self.kaggle.get_base_model(model_id)
        self.registry.refresh()
        spec = self.registry.get(model_id)
        if spec is None or spec.runtime != "pytorch":
            return None
        return {
            "id": spec.id,
            "name": spec.name,
            "family": spec.family,
            "dataset": spec.dataset,
            "imgsz": spec.imgsz,
            "path": Path(spec.path),
            "weights_file": Path(spec.path).name,
            "classes": list(spec.classes),
            "available": bool(spec.available and Path(spec.path).is_file()),
        }

    # ------------------------------------------------------------------
    # Per-job Webhook Token Management (hmac.compare_digest + TTL)
    # ------------------------------------------------------------------
    def _issue_job_token(self, job_id: str, ttl_s: float, stage: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._job_tokens[job_id] = {
                "token": token,
                "expires_at": time.time() + ttl_s,
                "stage": stage,
            }
        return token

    def verify_job_token(self, job_id: str, provided_token: Optional[str]) -> bool:
        if not provided_token:
            return False
        with self._lock:
            entry = self._job_tokens.get(job_id)
            if not entry:
                return False
            if time.time() > float(entry["expires_at"]):
                self._job_tokens.pop(job_id, None)
                return False
            expected = str(entry["token"])
        return hmac.compare_digest(expected, provided_token)

    def _revoke_job_token(self, job_id: str) -> None:
        with self._lock:
            self._job_tokens.pop(job_id, None)

    def _cancel_review_timer(self, job_id: str) -> None:
        with self._lock:
            timer = self._review_timers.pop(job_id, None)
        if timer is not None:
            timer.cancel()

    def _release_active_job(self, job_id: str) -> None:
        self._cancel_review_timer(job_id)
        self._revoke_job_token(job_id)
        with self._lock:
            if self._active_job_id == job_id:
                self._active_job_id = None

    # ------------------------------------------------------------------
    # Public Job Lifecycle APIs
    # ------------------------------------------------------------------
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
        text_prompts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        backend_mode = self.get_backend_mode()
        with self._lock:
            if self._active_job_id:
                active = self._jobs.get(self._active_job_id, {})
                if active.get("status") in ACTIVE_JOB_STATUSES:
                    raise RuntimeError("Đang có một tác vụ fine-tuning chạy. Hãy đợi tác vụ đó hoàn tất.")

            job_id = uuid.uuid4().hex[:12]
            now = time.time()
            job = {
                "id": job_id,
                "backend": backend_mode,
                "status": "queued",
                "progress": 0,
                "epoch": 0,
                "epochs": epochs,
                "message": f"Đã nhận {len(image_paths)} ảnh, đang chờ bắt đầu.",
                "model_id": model_id,
                "model_name": model_name,
                "class_names": class_names,
                "existing_count": existing_count,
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

            if backend_mode == "kaggle":
                self._job_contexts[job_id] = {
                    "image_paths": list(image_paths),
                    "incoming_dir": image_paths[0].parent if image_paths else None,
                    "base_weights_file": model_path.name,
                    "model_name": model_name,
                    "model_family": model_family,
                    "class_names": list(class_names),
                    "existing_count": existing_count,
                    "manual_boxes": list(manual_boxes or []),
                    "text_prompts": list(text_prompts or []),
                    "epochs": epochs,
                    "imgsz": imgsz,
                    "autolabel_received": False,
                    "artifact_received": False,
                }
                self._executor.submit(self._run_kaggle_initial, job_id)
            else:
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
                    text_prompts,
                )
            return copy.deepcopy(job)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                copy.deepcopy(job)
                for job in sorted(
                    self._jobs.values(),
                    key=lambda item: item["created_at"],
                    reverse=True,
                )[:20]
            ]

    def review(self, job_id: str, approved: bool) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") != "awaiting_review":
                return False

            # Local PyTorch mode: unblock waiting worker thread
            event = self._reviews.get(job_id)
            if event is not None:
                if event.is_set():
                    return False
                job["review_approved"] = approved
                event.set()
                return True

            # Kaggle 2-process mode: either launch Process 2 (GPU) or cancel & clean up
            if job.get("backend") != "kaggle":
                return False
            self._cancel_review_timer(job_id)
            job["review_approved"] = approved
            if not approved:
                job["status"] = "cancelled"
                job["message"] = "Đã hủy huấn luyện sau khi xem nhãn."
                job["updated_at"] = time.time()
                self._log(job_id, "Người dùng đã hủy huấn luyện ở bước duyệt nhãn.")
                self._cleanup_job_temp(job_id)
                self._release_active_job(job_id)
                return True

            job["status"] = "uploading_kaggle_gpu"
            job["message"] = "Đã xác nhận nhãn. Đang đẩy dữ liệu sang Kaggle GPU..."
            job["updated_at"] = time.time()
            self._log(job_id, "Đã xác nhận nhãn tự động, chuẩn bị kích hoạt Process 2 (Kaggle GPU).")
            self._executor.submit(self._run_kaggle_gpu_after_review, job_id)
            return True

    def preview(self, job_id: str, index: int) -> Optional[bytes]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] != "awaiting_review" or not 0 <= index < job["image_count"]:
                return None
            names = list(job["class_names"])

        root = self._upload_root / job_id
        # Kaggle Process 1 pre-rendered JPEG preview (zero OpenCV overhead on Raspberry Pi)
        pre_rendered = root / "previews" / f"preview_{index:04d}.jpg"
        if pre_rendered.is_file():
            try:
                return pre_rendered.read_bytes()
            except OSError:
                return None

        import cv2
        import numpy as np

        paths = list((root / "images" / "train").glob(f"image_{index:04d}.*"))
        if not paths:
            return None
        try:
            image = cv2.imdecode(np.fromfile(str(paths[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            height, width = image.shape[:2]
            label_path = root / "labels" / "train" / f"image_{index:04d}.txt"
            for line in label_path.read_text(encoding="utf-8").splitlines():
                cls, x, y, w, h = map(float, line.split())
                x1, y1 = int((x - w / 2) * width), int((y - h / 2) * height)
                x2, y2 = int((x + w / 2) * width), int((y + h / 2) * height)
                cv2.rectangle(image, (x1, y1), (x2, y2), (70, 220, 80), 2)
                # OpenCV's built-in font supports ASCII; class IDs remain visible for Unicode names.
                name = names[int(cls)] if 0 <= int(cls) < len(names) else str(int(cls))
                label = f"{int(cls)} {name.encode('ascii', 'ignore').decode()}"
                cv2.putText(
                    image,
                    label,
                    (x1, max(15, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (70, 220, 80),
                    2,
                )
            ok, encoded = cv2.imencode(".jpg", image)
            return encoded.tobytes() if ok else None
        except (OSError, ValueError, cv2.error):
            return None

    # ------------------------------------------------------------------
    # Kaggle Webhook Handlers (called by app.py after token verification)
    # ------------------------------------------------------------------
    def handle_callback(self, job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError("Không tìm thấy tác vụ fine-tuning.")
            if job.get("status") in TERMINAL_JOB_STATUSES:
                return copy.deepcopy(job)

            status = payload.get("status")
            allowed_statuses = ACTIVE_JOB_STATUSES | {"failed"}
            updates: Dict[str, Any] = {}
            if isinstance(status, str) and status in allowed_statuses:
                updates["status"] = status
            if payload.get("progress") is not None:
                updates["progress"] = max(0, min(100, int(payload["progress"])))
            if payload.get("epoch") is not None:
                updates["epoch"] = max(0, int(payload["epoch"]))
            if payload.get("epochs") is not None:
                updates["epochs"] = max(1, int(payload["epochs"]))
            if isinstance(payload.get("metrics"), dict):
                updates["metrics"] = payload["metrics"]
            if isinstance(payload.get("message"), str) and payload["message"].strip():
                updates["message"] = payload["message"].strip()
            if isinstance(payload.get("error"), str) and payload["error"].strip():
                updates["error"] = payload["error"].strip()

            if updates:
                self._update(job_id, **updates)
            if updates.get("message"):
                self._log(job_id, updates["message"])
            if updates.get("status") == "failed":
                if updates.get("error"):
                    self._log(job_id, f"Lỗi Kaggle: {updates['error']}")
                self._cleanup_job_temp(job_id)
                self._release_active_job(job_id)
            return copy.deepcopy(self._jobs[job_id])

    def handle_autolabel_result(
        self,
        job_id: str,
        labels_zip_path: Path,
        previews_zip_path: Path,
        summary_json: str = "{}",
    ) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            ctx = self._job_contexts.get(job_id)
            if not job or not ctx:
                raise KeyError("Không tìm thấy tác vụ fine-tuning.")
            if job.get("status") in TERMINAL_JOB_STATUSES:
                return copy.deepcopy(job)

        job_dir = self._upload_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        previews_dir = job_dir / "previews"
        if previews_dir.exists():
            shutil.rmtree(previews_dir)

        # Validate both bundles against zip-slip / zip-bomb before storing
        labels_check_dir = job_dir / "_labels_verify"
        if labels_check_dir.exists():
            shutil.rmtree(labels_check_dir)
        try:
            safe_extract_zip(
                labels_zip_path,
                labels_check_dir,
                max_extracted_bytes=MAX_BUNDLE_EXTRACTED_BYTES,
                max_members=MAX_BUNDLE_MEMBERS,
                exist_ok=True,
            )
            safe_extract_zip(
                previews_zip_path,
                previews_dir,
                max_extracted_bytes=MAX_BUNDLE_EXTRACTED_BYTES,
                max_members=MAX_BUNDLE_MEMBERS,
                exist_ok=True,
            )
        finally:
            shutil.rmtree(labels_check_dir, ignore_errors=True)

        saved_labels_zip = job_dir / "labels_bundle.zip"
        shutil.copy2(labels_zip_path, saved_labels_zip)

        summary: Dict[str, Any] = {}
        try:
            parsed = json.loads(summary_json or "{}")
            if isinstance(parsed, dict):
                summary = parsed
        except ValueError:
            summary = {}

        # Revoke CPU token once Process 1 finishes; GPU token will be minted upon user approval
        self._revoke_job_token(job_id)
        with self._lock:
            ctx["autolabel_received"] = True
            ctx["labels_bundle_path"] = saved_labels_zip
            total_boxes = summary.get("total_boxes")
            self._update(
                job_id,
                status="awaiting_review",
                progress=30,
                autolabel_summary=summary,
                message="Kaggle CPU đã gán nhãn xong. Kiểm tra ảnh preview rồi xác nhận để huấn luyện GPU.",
            )
            if total_boxes is not None:
                self._log(job_id, f"Nhận được {total_boxes} nhãn tự động từ Kaggle CPU, đang chờ người dùng duyệt.")
            else:
                self._log(job_id, "Nhận được kết quả gán nhãn từ Kaggle CPU, đang chờ người dùng duyệt.")

            self._cancel_review_timer(job_id)
            timer = threading.Timer(REVIEW_TIMEOUT_S, self._on_review_timeout, args=(job_id,))
            timer.daemon = True
            self._review_timers[job_id] = timer
            timer.start()
            return copy.deepcopy(self._jobs[job_id])

    def handle_artifact(
        self,
        job_id: str,
        artifact_path: Path,
        artifact_filename: str,
        metadata_json: str,
    ) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            ctx = self._job_contexts.get(job_id)
            if not job:
                raise KeyError("Không tìm thấy tác vụ fine-tuning.")
            if job.get("status") in TERMINAL_JOB_STATUSES:
                return copy.deepcopy(job)

        try:
            metadata = json.loads(metadata_json)
            if not isinstance(metadata, dict):
                raise ValueError("metadata_json phải là JSON object.")
        except ValueError as exc:
            raise ValueError("metadata_json không hợp lệ.") from exc

        run_dir = self._run_root / job_id
        weights_dir = run_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)

        lower_name = Path(artifact_filename).name.lower()
        target_artifact_path: Path
        if lower_name.endswith(".zip"):
            extract_tmp = run_dir / "_artifact_extract"
            if extract_tmp.exists():
                shutil.rmtree(extract_tmp)
            try:
                safe_extract_zip(
                    artifact_path,
                    extract_tmp,
                    max_extracted_bytes=MAX_ARTIFACT_EXTRACTED_BYTES,
                    max_members=MAX_BUNDLE_MEMBERS,
                    exist_ok=True,
                )
                ncnn_dir = weights_dir / "best_ncnn_model"
                if ncnn_dir.exists():
                    shutil.rmtree(ncnn_dir)
                nested_ncnn = extract_tmp / "best_ncnn_model"
                src_ncnn = nested_ncnn if nested_ncnn.is_dir() else extract_tmp
                has_param = any(src_ncnn.glob("*.param"))
                has_bin = any(src_ncnn.glob("*.bin"))
                if not (has_param and has_bin):
                    raise ValueError("Artifact ZIP NCNN thiếu file .param hoặc .bin.")
                shutil.copytree(src_ncnn, ncnn_dir)
                target_artifact_path = ncnn_dir
            finally:
                shutil.rmtree(extract_tmp, ignore_errors=True)
        elif lower_name.endswith(".onnx"):
            target_artifact_path = weights_dir / "best.onnx"
            shutil.copy2(artifact_path, target_artifact_path)
        else:
            raise ValueError(f"Định dạng artifact không được hỗ trợ: {artifact_filename!r}")

        # Ensure metadata contains required fields for ModelRegistry
        metadata.setdefault("job_id", job_id)
        metadata.setdefault("trained_at", time.time())
        if ctx:
            metadata.setdefault("class_names", ctx["class_names"])
            metadata.setdefault("model_family", ctx["model_family"])
            metadata.setdefault("model_name", f"{ctx['model_family']} · Fine-tuned · Dashboard")
            metadata.setdefault("imgsz", ctx["imgsz"])
        (run_dir / "training_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if ctx:
            with self._lock:
                ctx["artifact_received"] = True

        self.registry.refresh()
        resolved_target = target_artifact_path.resolve()
        trained_spec = next(
            (
                spec
                for item in self.registry.list_models()
                if (spec := self.registry.get(item["id"])) is not None
                and Path(spec.path).resolve() == resolved_target
            ),
            None,
        )

        self._update(
            job_id,
            progress=100,
            epoch=job.get("epochs", 0),
            model_artifact=str(target_artifact_path),
            trained_model_id=trained_spec.id if trained_spec else None,
            metrics=metadata.get("metrics") or job.get("metrics") or {},
            message="Đã nhận model từ Kaggle GPU và lưu vào thiết bị.",
        )
        self._log(job_id, f"Đã lưu artifact {target_artifact_path.name} từ Kaggle GPU.")

        if trained_spec is None:
            self._update(
                job_id,
                status="completed",
                activation="failed",
                activation_error="Model đã lưu nhưng chưa được ModelRegistry nhận diện (cần cập nhật Giai đoạn 3.4).",
                message="Fine-tuning hoàn tất; model đã lưu nhưng chưa tự động kích hoạt.",
            )
        else:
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
                self._log(job_id, f"Đã chuyển dashboard sang model mới ({trained_spec.id}).")

        self._cleanup_job_temp(job_id)
        self._prune_old_runs(protect_job_id=job_id)
        self._release_active_job(job_id)
        return copy.deepcopy(self._jobs[job_id])

    # ------------------------------------------------------------------
    # Kaggle Orchestration Workers (Flow A & Flow B + Polling Fallback)
    # ------------------------------------------------------------------
    def _stage_kaggle_job_input(self, job_id: str, config: Dict[str, Any], *, include_labels_zip: bool = False) -> Path:
        ctx = self._job_contexts[job_id]
        staging_dir = self._upload_root / job_id / "kaggle_dataset_staging"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        images_dir = staging_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        image_order: List[str] = []
        for idx, src in enumerate(ctx["image_paths"]):
            dst_name = f"image_{idx:04d}{src.suffix.lower()}"
            shutil.copy2(src, images_dir / dst_name)
            image_order.append(dst_name)

        if include_labels_zip:
            labels_zip = ctx.get("labels_bundle_path")
            if not labels_zip or not Path(labels_zip).is_file():
                raise FileNotFoundError("Không tìm thấy labels_bundle.zip đã duyệt để gửi sang Kaggle GPU.")
            shutil.copy2(labels_zip, staging_dir / "labels_bundle.zip")

        payload = dict(config)
        payload["image_order"] = image_order
        (staging_dir / "job_config.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return staging_dir

    def _run_kaggle_initial(self, job_id: str) -> None:
        try:
            ctx = self._job_contexts[job_id]
            use_autolabel_flow = bool(ctx["text_prompts"]) and not bool(ctx["manual_boxes"])

            self._update(job_id, status="uploading_kaggle", progress=5, message="Đang đóng gói ảnh và đẩy lên Kaggle...")
            self._log(job_id, f"Khởi chạy luồng Kaggle ({'B: CPU Auto-label' if use_autolabel_flow else 'A: GPU Manual'}).")

            if use_autolabel_flow:
                token = self._issue_job_token(job_id, ttl_s=CPU_TOKEN_TTL_S, stage="cpu")
                job_config = {
                    "job_id": job_id,
                    "base_weights_file": ctx["base_weights_file"],
                    "world_weights_file": "yolov8m-worldv2.pt",
                    "class_names": ctx["class_names"],
                    "existing_count": ctx["existing_count"],
                    "text_prompts": ctx["text_prompts"],
                    "imgsz": ctx["imgsz"],
                    "callback_url": self.kaggle.public_url,
                    "job_token": token,
                }
                staging_dir = self._stage_kaggle_job_input(job_id, job_config, include_labels_zip=False)
                self.kaggle.push_dataset(staging_dir, message=f"BlindNav CPU autolabel input {job_id}")
                kernel_staging = self._upload_root / job_id / "kaggle_kernel_cpu"
                kernel_slug = self.kaggle.push_kernel(stage="cpu", staging_kernel_dir=kernel_staging)
                self._update(
                    job_id,
                    status="kaggle_cpu_autolabel",
                    progress=10,
                    message="Đã đẩy job lên Kaggle CPU. Đang chờ gán nhãn tự động...",
                )
                self._log(job_id, f"Đã kích hoạt Kaggle CPU kernel: {kernel_slug}")
                self._start_polling_thread(kernel_slug, job_id, stage="cpu")
            else:
                token = self._issue_job_token(job_id, ttl_s=GPU_TOKEN_TTL_S, stage="gpu")
                job_config = {
                    "job_id": job_id,
                    "mode": "manual",
                    "base_weights_file": ctx["base_weights_file"],
                    "model_name": ctx["model_name"],
                    "model_family": ctx["model_family"],
                    "class_names": ctx["class_names"],
                    "existing_count": ctx["existing_count"],
                    "manual_boxes": ctx["manual_boxes"],
                    "epochs": ctx["epochs"],
                    "imgsz": ctx["imgsz"],
                    "export_format": self.kaggle.export_format,
                    "callback_url": self.kaggle.public_url,
                    "job_token": token,
                }
                staging_dir = self._stage_kaggle_job_input(job_id, job_config, include_labels_zip=False)
                self.kaggle.push_dataset(staging_dir, message=f"BlindNav GPU manual input {job_id}")
                kernel_staging = self._upload_root / job_id / "kaggle_kernel_gpu"
                kernel_slug = self.kaggle.push_kernel(stage="gpu", staging_kernel_dir=kernel_staging)
                self._update(
                    job_id,
                    status="kaggle_gpu_queued",
                    progress=10,
                    message="Đã đẩy job lên hàng đợi Kaggle GPU...",
                )
                self._log(job_id, f"Đã kích hoạt Kaggle GPU kernel: {kernel_slug}")
                self._start_polling_thread(kernel_slug, job_id, stage="gpu")
        except Exception as exc:
            logger.exception("Failed to launch Kaggle job %s", job_id)
            self._fail_kaggle_job(job_id, f"Không thể khởi chạy Kaggle job: {exc}")

    def _run_kaggle_gpu_after_review(self, job_id: str) -> None:
        try:
            ctx = self._job_contexts[job_id]
            token = self._issue_job_token(job_id, ttl_s=GPU_TOKEN_TTL_S, stage="gpu")
            job_config = {
                "job_id": job_id,
                "mode": "reviewed_autolabel",
                "base_weights_file": ctx["base_weights_file"],
                "model_name": ctx["model_name"],
                "model_family": ctx["model_family"],
                "class_names": ctx["class_names"],
                "existing_count": ctx["existing_count"],
                "epochs": ctx["epochs"],
                "imgsz": ctx["imgsz"],
                "export_format": self.kaggle.export_format,
                "callback_url": self.kaggle.public_url,
                "job_token": token,
            }
            staging_dir = self._stage_kaggle_job_input(job_id, job_config, include_labels_zip=True)
            self.kaggle.push_dataset(staging_dir, message=f"BlindNav GPU reviewed input {job_id}")
            kernel_staging = self._upload_root / job_id / "kaggle_kernel_gpu"
            kernel_slug = self.kaggle.push_kernel(stage="gpu", staging_kernel_dir=kernel_staging)
            self._update(
                job_id,
                status="kaggle_gpu_queued",
                progress=35,
                message="Đã đẩy nhãn đã duyệt lên hàng đợi Kaggle GPU...",
            )
            self._log(job_id, f"Đã kích hoạt Process 2 (Kaggle GPU): {kernel_slug}")
            self._start_polling_thread(kernel_slug, job_id, stage="gpu")
        except Exception as exc:
            logger.exception("Failed to launch Kaggle GPU Process 2 for job %s", job_id)
            self._fail_kaggle_job(job_id, f"Không thể khởi chạy Kaggle GPU sau khi duyệt nhãn: {exc}")

    def _start_polling_thread(self, kernel_slug: str, job_id: str, stage: str) -> None:
        thread = threading.Thread(
            target=self._poll_kaggle_status,
            args=(kernel_slug, job_id, stage),
            name=f"kaggle-poll-{stage}-{job_id}",
            daemon=True,
        )
        thread.start()

    def _poll_kaggle_status(self, kernel_slug: str, job_id: str, stage: str) -> None:
        timeout_s = CPU_KERNEL_TIMEOUT_S if stage == "cpu" else GPU_KERNEL_TIMEOUT_S
        started_at = time.time()
        completed_seen_at: Optional[float] = None

        while True:
            time.sleep(POLL_INTERVAL_S)
            with self._lock:
                job = self._jobs.get(job_id)
                ctx = self._job_contexts.get(job_id)
                if not job or not ctx:
                    return
                if job.get("status") in TERMINAL_JOB_STATUSES:
                    return
                if stage == "cpu" and ctx.get("autolabel_received"):
                    return
                if stage == "gpu" and ctx.get("artifact_received"):
                    return

            if time.time() - started_at > timeout_s:
                mins = int(timeout_s // 60)
                self._fail_kaggle_job(job_id, f"Kaggle {stage.upper()} kernel quá hạn chờ ({mins} phút).")
                return

            try:
                k_status = self.kaggle.get_kernel_status(kernel_slug)
            except Exception as exc:
                logger.warning("Polling Kaggle status failed for %s: %s", kernel_slug, exc)
                continue

            if k_status in {"ERROR", "CANCEL_ACKNOWLEDGED"}:
                self._fail_kaggle_job(
                    job_id,
                    f"Kaggle {stage.upper()} kernel kết thúc với trạng thái {k_status}.",
                )
                return

            if k_status == "COMPLETE":
                if completed_seen_at is None:
                    completed_seen_at = time.time()
                    continue
                if time.time() - completed_seen_at < WEBHOOK_FALLBACK_GRACE_S:
                    continue
                # Webhook did not arrive within grace period -> fallback pull via Kaggle CLI
                self._log(
                    job_id,
                    f"Kaggle {stage.upper()} đã COMPLETE nhưng chưa nhận webhook sau {int(WEBHOOK_FALLBACK_GRACE_S)}s; đang kéo output fallback...",
                )
                self._fallback_pull_output(kernel_slug, job_id, stage)
                return

    def _fallback_pull_output(self, kernel_slug: str, job_id: str, stage: str) -> None:
        pull_dir = self._upload_root / job_id / f"kaggle_fallback_{stage}"
        try:
            self.kaggle.pull_kernel_output(kernel_slug, pull_dir)
            if stage == "cpu":
                labels_zip = pull_dir / "labels_bundle.zip"
                previews_zip = pull_dir / "previews_bundle.zip"
                summary_path = pull_dir / "label_summary.json"
                if not labels_zip.is_file() or not previews_zip.is_file():
                    raise FileNotFoundError("Fallback output thiếu labels_bundle.zip hoặc previews_bundle.zip.")
                summary_text = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else "{}"
                self.handle_autolabel_result(job_id, labels_zip, previews_zip, summary_text)
            else:
                metadata_path = pull_dir / "training_metadata.json"
                if not metadata_path.is_file():
                    raise FileNotFoundError("Fallback output thiếu training_metadata.json.")
                artifact_path = pull_dir / "best_ncnn.zip"
                if not artifact_path.is_file():
                    artifact_path = pull_dir / "best.onnx"
                if not artifact_path.is_file():
                    raise FileNotFoundError("Fallback output thiếu best_ncnn.zip hoặc best.onnx.")
                self.handle_artifact(
                    job_id,
                    artifact_path,
                    artifact_path.name,
                    metadata_path.read_text(encoding="utf-8"),
                )
        except Exception as exc:
            logger.exception("Kaggle fallback pull failed for job %s (%s)", job_id, stage)
            self._fail_kaggle_job(job_id, f"Không thể kéo kết quả fallback từ Kaggle: {exc}")

    def _on_review_timeout(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") != "awaiting_review":
                return
            self._update(
                job_id,
                status="cancelled",
                message="Hết 30 phút chờ xác nhận nhãn; tác vụ đã tự động hủy.",
            )
            self._log(job_id, "Hết hạn 30 phút chờ duyệt nhãn, tự động dọn ảnh tạm.")
        self._cleanup_job_temp(job_id)
        self._release_active_job(job_id)

    def _fail_kaggle_job(self, job_id: str, error_message: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") in TERMINAL_JOB_STATUSES:
                return
            self._update(
                job_id,
                status="failed",
                message="Fine-tuning từ xa trên Kaggle thất bại.",
                error=error_message,
            )
            self._log(job_id, f"Lỗi: {error_message}")
        self._cleanup_job_temp(job_id)
        self._release_active_job(job_id)

    # ------------------------------------------------------------------
    # SD Card Disk Cleanup Helpers
    # ------------------------------------------------------------------
    def _cleanup_job_temp(self, job_id: str) -> None:
        ctx = self._job_contexts.get(job_id)
        if ctx and ctx.get("incoming_dir"):
            shutil.rmtree(Path(ctx["incoming_dir"]), ignore_errors=True)
        shutil.rmtree(self._upload_root / job_id, ignore_errors=True)

    def _prune_old_runs(self, *, protect_job_id: Optional[str] = None, keep_last: int = MAX_DASHBOARD_RUNS_KEEP) -> None:
        if keep_last <= 0 or not self._run_root.is_dir():
            return
        run_dirs = [p for p in self._run_root.iterdir() if p.is_dir()]
        if len(run_dirs) <= keep_last:
            return
        run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old_dir in run_dirs[keep_last:]:
            if protect_job_id and old_dir.name == protect_job_id:
                continue
            try:
                shutil.rmtree(old_dir)
                logger.info("Pruned old dashboard fine-tuning run to free SD space: %s", old_dir.name)
            except OSError:
                logger.warning("Could not prune old run directory %s", old_dir, exc_info=True)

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

    # ------------------------------------------------------------------
    # Local PyTorch Fine-tuning Flow (Unchanged)
    # ------------------------------------------------------------------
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
        text_prompts: Optional[List[str]] = None,
    ) -> None:
        dataset_dir = self._upload_root / job_id
        run_dir = self._run_root / job_id
        try:
            self._update(job_id, status="extracting", message="Model đang tự gán nhãn cho ảnh tải lên.")
            self._log(job_id, f"Tự gán nhãn {len(image_paths)} ảnh bằng checkpoint {model_path.name}.")

            import torch
            from ultralytics import YOLO, YOLOWorld

            model = YOLO(str(model_path))
            world_model = None
            if text_prompts:
                weights = Path(
                    os.environ.get(
                        "BLINDNAV_YOLO_WORLD_WEIGHTS",
                        str(MODEL_DEV_DIR / "weights" / "yolov8m-worldv2.pt"),
                    )
                )
                weights.parent.mkdir(parents=True, exist_ok=True)
                self._log(job_id, "Đang nạp YOLO-World để tự tìm class mới.")
                world_model = YOLOWorld(str(weights))
                world_model.set_classes(text_prompts)
            data_yaml, box_count = _build_auto_labeled_dataset(
                image_paths=image_paths,
                destination=dataset_dir,
                model=model,
                class_names=class_names,
                imgsz=imgsz,
                existing_count=existing_count,
                manual_boxes=manual_boxes,
                world_model=world_model,
            )
            del world_model
            if text_prompts:
                import gc

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._log(job_id, f"Tạo được {box_count} nhãn vật thể trên {len(image_paths)} ảnh.")
            if text_prompts:
                event = threading.Event()
                with self._lock:
                    self._reviews[job_id] = event
                    self._update(
                        job_id,
                        status="awaiting_review",
                        message="Kiểm tra nhãn tự động rồi xác nhận để huấn luyện.",
                    )
                try:
                    if not event.wait(timeout=REVIEW_TIMEOUT_S):
                        raise RuntimeError("Hết 30 phút chờ xác nhận nhãn.")
                    if not self.get(job_id).get("review_approved"):
                        raise RuntimeError("Đã hủy huấn luyện sau khi xem nhãn.")
                finally:
                    with self._lock:
                        self._reviews.pop(job_id, None)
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
                    spec
                    for item in self.registry.list_models()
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
                self._prune_old_runs(protect_job_id=job_id)
                with self._lock:
                    if self._active_job_id == job_id:
                        self._active_job_id = None
