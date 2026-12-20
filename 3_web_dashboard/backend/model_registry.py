"""
model_registry.py - Tự động phát hiện và quản lý toàn bộ model YOLO có sẵn trong repo
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .config import COCO_CLASSES, EDGE_DEVICE_DIR, FINETUNING_DATA_DIR, MODEL_DEV_DIR, ROD_CLASSES

logger = logging.getLogger("blindnav.models")


def check_runtime_available(runtime: str) -> bool:
    if runtime == "ncnn":
        try:
            import ncnn  # noqa: F401
            return True
        except Exception:
            return False
    if runtime == "onnx":
        try:
            import onnxruntime  # noqa: F401
            return True
        except Exception:
            return False
    return False


@dataclass
class ModelSpec:
    id: str
    name: str
    family: str
    runtime: str        # "ncnn" | "onnx"
    precision: str      # "fp32" | "int8"
    dataset: str        # "ROD-25" | "COCO-80"
    imgsz: int
    num_classes: int
    classes: List[str]
    path: str
    param_path: str = ""
    bin_path: str = ""
    size_mb: float = 0.0
    available: bool = True
    recommended: bool = False
    note: str = ""
    danger_weights: Dict[str, float] = field(default_factory=dict)

    def to_public_dict(self) -> Dict:
        data = asdict(self)
        data.pop("classes", None)
        data.pop("danger_weights", None)
        return data


def _infer_family(stem: str) -> str:
    s = stem.lower()
    if "26n" in s:
        return "YOLO26n"
    if "12n" in s:
        return "YOLO12n"
    if "11n" in s:
        return "YOLO11n"
    if "9t" in s:
        return "YOLOv9t"
    if "8s" in s:
        return "YOLOv8s"
    if "8n" in s:
        return "YOLOv8n"
    return stem


def _infer_imgsz(name: str, default: int = 320) -> int:
    if "640" in name:
        return 640
    if "320" in name:
        return 320
    return default


def _file_mb(path: Path) -> float:
    try:
        return round(path.stat().st_size / (1024 * 1024), 2)
    except Exception:
        return 0.0


def _read_ncnn_metadata(folder: Path) -> tuple[int, List[str]]:
    meta = folder / "metadata.yaml"
    imgsz = _infer_imgsz(folder.name, 320)
    classes = list(ROD_CLASSES)
    if meta.exists():
        try:
            loaded = yaml.safe_load(meta.read_text(encoding="utf-8")) or {}
            sz = loaded.get("imgsz")
            if isinstance(sz, list) and sz:
                imgsz = int(sz[0])
            elif isinstance(sz, int):
                imgsz = sz
            names = loaded.get("names")
            if isinstance(names, dict) and names:
                classes = [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
            elif isinstance(names, list) and names:
                classes = [str(x) for x in names]
        except Exception as exc:
            logger.warning("Could not parse metadata.yaml in %s: %s", folder, exc)
    return imgsz, classes


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_")


class ModelRegistry:
    """Quét tất cả model NCNN/ONNX trong 1_model_development và 2_edge_device."""

    def __init__(self) -> None:
        self._models: Dict[str, ModelSpec] = {}
        self.refresh()

    def refresh(self) -> None:
        models: Dict[str, ModelSpec] = {}
        has_ncnn = check_runtime_available("ncnn")
        has_onnx = check_runtime_available("onnx")

        # 1) NCNN ROD models in 1_model_development/weights/ncnn/*/
        ncnn_dir = MODEL_DEV_DIR / "weights" / "ncnn"
        if ncnn_dir.exists():
            for sub in sorted(ncnn_dir.iterdir()):
                if not sub.is_dir():
                    continue
                param = sub / "model.ncnn.param"
                binf = sub / "model.ncnn.bin"
                if not (param.exists() and binf.exists()):
                    continue
                imgsz, classes = _read_ncnn_metadata(sub)
                family = _infer_family(sub.name)
                dataset = "ROD-25" if len(classes) == 25 else f"COCO-{len(classes)}"
                mid = _slugify(f"ncnn_{family}_{'rod' if len(classes) == 25 else 'coco'}_{imgsz}_fp32")
                if mid in models:
                    mid = _slugify(f"ncnn_{sub.name}")
                is_rec = (family == "YOLOv8n" and imgsz == 320 and len(classes) == 25)
                models[mid] = ModelSpec(
                    id=mid,
                    name=f"{family} · {dataset} · NCNN FP32 ({imgsz})",
                    family=family,
                    runtime="ncnn",
                    precision="fp32",
                    dataset=dataset,
                    imgsz=imgsz,
                    num_classes=len(classes),
                    classes=classes,
                    path=str(sub),
                    param_path=str(param),
                    bin_path=str(binf),
                    size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                    available=has_ncnn,
                    recommended=is_rec,
                    note="Tối ưu ARM NEON cho Raspberry Pi 4" if imgsz == 320 else "Độ nét cao 640px (chậm hơn trên Pi 4)",
                )

        # 2) NCNN COCO DFL models in 2_edge_device/modules/vision_local/models/
        edge_models_dir = EDGE_DEVICE_DIR / "modules" / "vision_local" / "models"
        if edge_models_dir.exists():
            for param in sorted(edge_models_dir.glob("*.param")):
                binf = param.with_suffix(".bin")
                if not binf.exists():
                    continue
                family = _infer_family(param.stem)
                mid = _slugify(f"ncnn_{param.stem}_coco_edge")
                models[mid] = ModelSpec(
                    id=mid,
                    name=f"{family} · COCO-80 · NCNN Edge (320)",
                    family=family,
                    runtime="ncnn",
                    precision="fp32",
                    dataset="COCO-80",
                    imgsz=320,
                    num_classes=len(COCO_CLASSES),
                    classes=list(COCO_CLASSES),
                    path=str(param.parent),
                    param_path=str(param),
                    bin_path=str(binf),
                    size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                    available=has_ncnn,
                    recommended=False,
                    note="Model COCO-80 gốc trên nhánh edge_device (DFL)",
                )

        # 3) ONNX FP32 & INT8 models in 1_model_development/weights/{onnx,int8}
        for folder_name, precision in (("onnx", "fp32"), ("int8", "int8")):
            onnx_dir = MODEL_DEV_DIR / "weights" / folder_name
            if not onnx_dir.exists():
                continue
            for fp in sorted(onnx_dir.glob("*.onnx")):
                stem = fp.stem
                family = _infer_family(stem)
                imgsz = _infer_imgsz(stem, 320)
                # yolo11n_320_fp32.onnx / yolo12n_320_fp32.onnx / yolo26n_320_fp32.onnx are COCO-80
                is_pretrained_coco = bool(re.match(r"^yolo(11|12|26)n_320_fp32$", stem.lower()))
                if is_pretrained_coco:
                    dataset = "COCO-80"
                    classes = list(COCO_CLASSES)
                    tag = "coco"
                else:
                    dataset = "ROD-25"
                    classes = list(ROD_CLASSES)
                    tag = "rod"
                mid = _slugify(f"onnx_{family}_{tag}_{imgsz}_{precision}")
                if mid in models:
                    mid = _slugify(f"onnx_{stem}")
                models[mid] = ModelSpec(
                    id=mid,
                    name=f"{family} · {dataset} · ONNX {precision.upper()} ({imgsz})",
                    family=family,
                    runtime="onnx",
                    precision=precision,
                    dataset=dataset,
                    imgsz=imgsz,
                    num_classes=len(classes),
                    classes=classes,
                    path=str(fp),
                    size_mb=_file_mb(fp),
                    available=has_onnx,
                    recommended=(family == "YOLO26n" and precision == "int8" and imgsz == 320 and not has_ncnn),
                    note=(
                        "Lượng tử hóa INT8, nhẹ và nhanh" if precision == "int8"
                        else ("Pretrained COCO-80" if is_pretrained_coco else "Fine-tuned ROD-25 FP32")
                    ),
                )

        # 4) Edge ONNX COCO-80
        edge_onnx = edge_models_dir / "yolov8n.onnx"
        if edge_onnx.exists():
            mid = "onnx_yolov8n_coco_640_edge"
            models[mid] = ModelSpec(
                id=mid,
                name="YOLOv8n · COCO-80 · ONNX FP32 (640)",
                family="YOLOv8n",
                runtime="onnx",
                precision="fp32",
                dataset="COCO-80",
                imgsz=640,
                num_classes=len(COCO_CLASSES),
                classes=list(COCO_CLASSES),
                path=str(edge_onnx),
                size_mb=_file_mb(edge_onnx),
                available=has_onnx,
                recommended=False,
                note="Model COCO-80 gốc 640px (edge_device)",
            )

        # 5) Improved KD+SAT models (optional)
        improved_dir = MODEL_DEV_DIR / "weights" / "improved"
        if improved_dir.exists():
            for fp in sorted(improved_dir.rglob("*.onnx")):
                stem = fp.stem.lower()
                precision = "int8" if "int8" in stem else "fp32"
                imgsz = _infer_imgsz(stem, 320)
                family = _infer_family(stem)
                mid = _slugify(f"onnx_{family}_kdsat_{imgsz}_{precision}")
                models[mid] = ModelSpec(
                    id=mid,
                    name=f"{family} (KD+SAT) · ROD-25 · ONNX {precision.upper()} ({imgsz})",
                    family=family,
                    runtime="onnx",
                    precision=precision,
                    dataset="ROD-25",
                    imgsz=imgsz,
                    num_classes=len(ROD_CLASSES),
                    classes=list(ROD_CLASSES),
                    path=str(fp),
                    size_mb=_file_mb(fp),
                    available=has_onnx,
                    recommended=False,
                    note="Mô hình cải tiến KD + Safety-Aware Training",
                )

        # 6) Models created from the dashboard fine-tuning workflow.
        fine_tuning_dir = FINETUNING_DATA_DIR / "models"
        if fine_tuning_dir.exists():
            for version_dir in sorted(fine_tuning_dir.iterdir()):
                meta_path = version_dir / "metadata.json"
                try:
                    metadata = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
                except (OSError, yaml.YAMLError):
                    continue
                raw_names = metadata.get("display_names") or metadata.get("names") or []
                classes = [str(name) for name in raw_names] if isinstance(raw_names, list) else []
                if not classes:
                    continue
                family = str(metadata.get("family") or "YOLOv8n")
                imgsz = int(metadata.get("imgsz", 320))
                name = str(metadata.get("name") or f"BlindNav fine-tune {version_dir.name}")
                danger_weights = {str(k).lower(): float(v) for k, v in (metadata.get("danger_weights") or {}).items()}
                onnx_path = version_dir / "model.onnx"
                if onnx_path.is_file():
                    mid = _slugify(f"finetune_{version_dir.name}_onnx_fp32_{imgsz}")
                    models[mid] = ModelSpec(
                        id=mid, name=f"{name} · ONNX FP32 ({imgsz})", family=family,
                        runtime="onnx", precision="fp32", dataset=f"Custom-{len(classes)}",
                        imgsz=imgsz, num_classes=len(classes), classes=classes,
                        path=str(onnx_path), size_mb=_file_mb(onnx_path), available=has_onnx,
                        recommended=False, note="Fine-tuned từ dashboard; chọn thủ công trong Cài đặt.",
                        danger_weights=danger_weights,
                    )
                ncnn_dir = version_dir / "ncnn"
                param, binf = ncnn_dir / "model.ncnn.param", ncnn_dir / "model.ncnn.bin"
                if param.is_file() and binf.is_file():
                    mid = _slugify(f"finetune_{version_dir.name}_ncnn_fp32_{imgsz}")
                    models[mid] = ModelSpec(
                        id=mid, name=f"{name} · NCNN FP32 ({imgsz})", family=family,
                        runtime="ncnn", precision="fp32", dataset=f"Custom-{len(classes)}",
                        imgsz=imgsz, num_classes=len(classes), classes=classes,
                        path=str(ncnn_dir), param_path=str(param), bin_path=str(binf),
                        size_mb=round(_file_mb(param) + _file_mb(binf), 2), available=has_ncnn,
                        recommended=False, note="Fine-tuned từ dashboard; chọn thủ công trong Cài đặt.",
                        danger_weights=danger_weights,
                    )

        self._models = models

    def list_models(self) -> List[Dict]:
        items = sorted(
            self._models.values(),
            key=lambda m: (
                not m.available,
                not m.recommended,
                0 if m.runtime == "ncnn" else 1,
                m.imgsz,
                0 if m.dataset == "ROD-25" else 1,
                m.name,
            ),
        )
        return [m.to_public_dict() for m in items]

    def get(self, model_id: str) -> Optional[ModelSpec]:
        return self._models.get(model_id)

    def pick_default(self, preferred_id: str = "") -> Optional[ModelSpec]:
        if preferred_id and preferred_id in self._models and self._models[preferred_id].available:
            return self._models[preferred_id]
        # Prefer recommended available model, then any available NCNN 320, then ONNX 320
        candidates = [m for m in self._models.values() if m.available]
        if not candidates:
            return None
        for pred in (
            lambda m: m.recommended,
            lambda m: m.runtime == "ncnn" and m.imgsz == 320 and m.dataset == "ROD-25",
            lambda m: m.runtime == "ncnn" and m.imgsz == 320,
            lambda m: m.runtime == "onnx" and m.imgsz == 320 and m.dataset == "ROD-25",
            lambda m: m.imgsz == 320,
        ):
            for m in candidates:
                if pred(m):
                    return m
        return candidates[0]
