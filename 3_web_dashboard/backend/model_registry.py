"""
model_registry.py - Tự động phát hiện ĐẦY ĐỦ toàn bộ model YOLO trong workspace
===============================================================================
Quét tất cả các nguồn model thực tế:
- `1_model_development/new_fine_tuning/best_models/*` (ROD-29 mới nhất: NCNN / ONNX INT8 / ONNX FP32 / PT)
- `1_model_development/weights/ncnn` (ROD-25 NCNN 320 & 640)
- `1_model_development/weights/improved` (KD+SAT NCNN, ONNX FP32 & INT8)
- `1_model_development/weights/int8` & `weights/onnx` (ROD-25 & COCO-80 320/640)
- `1_model_development/weights/pytorch` (PyTorch .pt)
- `1_model_development/artifacts/pi_phase_a/weights/onnx` (Phase A COCO-80 320)
- `1_model_development/runs/improvement/*/weights` (KD / SAT / KD+SAT / Winner runs)
- `1_model_development/runs/dashboard_finetuning/*/weights` (NCNN / ONNX / PyTorch)
- `2_edge_device/modules/vision_local/models` (Edge COCO-80 NCNN/ONNX/PT)
- `rod-paper/*` (Best NCNN / INT8 ONNX / PT từ thực nghiệm bài báo ROD)
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .config import (
    COCO_CLASSES,
    EDGE_DEVICE_DIR,
    MODEL_DEV_DIR,
    ROD_29_CLASSES,
    ROD_CLASSES,
    WORKSPACE_ROOT,
)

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
    if runtime == "pytorch":
        try:
            import ultralytics  # noqa: F401
            return True
        except Exception:
            return False
    return False


@dataclass
class ModelSpec:
    id: str
    name: str
    family: str
    runtime: str        # "ncnn" | "onnx" | "pytorch"
    precision: str      # "fp32" | "int8"
    dataset: str        # "ROD-29" | "ROD-25" | "COCO-80"
    imgsz: int
    num_classes: int
    classes: List[str]
    path: str
    group: str = "Khác"
    param_path: str = ""
    bin_path: str = ""
    size_mb: float = 0.0
    available: bool = True
    recommended: bool = False
    note: str = ""

    def to_public_dict(self) -> Dict:
        data = asdict(self)
        data.pop("classes", None)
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


GROUP_ORDER = {
    "Fine-tuned ROD-29 (Mới nhất · Khuyên dùng Pi 4)": 0,
    "NCNN · ROD-25 (Khuyên dùng Pi 4)": 1,
    "Improved KD+SAT (ROD-25)": 2,
    "ONNX INT8 · ROD-25": 3,
    "ONNX FP32 · ROD-25": 4,
    "COCO-80 (NCNN / ONNX)": 5,
    "ROD Paper (NCNN / ONNX)": 6,
    "PyTorch (.pt)": 7,
    "Fine-tuned trên Dashboard": 8,
}


class ModelRegistry:
    """Quét đầy đủ tất cả model NCNN / ONNX / PyTorch trong workspace."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._models: Dict[str, ModelSpec] = {}
        self.refresh()

    def refresh(self) -> None:
        with self._lock:
            self._refresh_unlocked()

    def _refresh_unlocked(self) -> None:
        models: Dict[str, ModelSpec] = {}
        seen_real_paths = set()
        has_ncnn = check_runtime_available("ncnn")
        has_onnx = check_runtime_available("onnx")
        has_pt = check_runtime_available("pytorch")

        def register(spec: ModelSpec) -> None:
            real_key = str(Path(spec.param_path or spec.path).resolve())
            if real_key in seen_real_paths:
                return
            seen_real_paths.add(real_key)
            mid = spec.id
            n = 2
            while mid in models:
                mid = f"{spec.id}_{n}"
                n += 1
            spec.id = mid
            models[mid] = spec

        # 0) New fine-tuning ROD-29 models in 1_model_development/new_fine_tuning/best_models/*/
        new_ft_dir = MODEL_DEV_DIR / "new_fine_tuning" / "best_models"
        if new_ft_dir.exists():
            grp_29 = "Fine-tuned ROD-29 (Mới nhất · Khuyên dùng Pi 4)"
            for model_dir in sorted(new_ft_dir.iterdir()):
                if not model_dir.is_dir():
                    continue
                family = _infer_family(model_dir.name)
                imgsz = 320
                classes = list(ROD_29_CLASSES)

                # Prefer metadata from NCNN folder if present
                ncnn_sub = model_dir / "best_ncnn_fp32"
                if not ncnn_sub.is_dir():
                    ncnn_candidates = sorted(model_dir.glob("*ncnn*"))
                    ncnn_sub = next((p for p in ncnn_candidates if p.is_dir()), ncnn_sub)

                if ncnn_sub.is_dir():
                    param = ncnn_sub / "model.ncnn.param"
                    binf = ncnn_sub / "model.ncnn.bin"
                    if param.is_file() and binf.is_file():
                        imgsz, meta_classes = _read_ncnn_metadata(ncnn_sub)
                        if meta_classes:
                            classes = meta_classes
                        ds_tag = f"ROD-{len(classes)}"
                        register(ModelSpec(
                            id=_slugify(f"ncnn_{family}_rod{len(classes)}_{imgsz}_fp32"),
                            name=f"{family} · {ds_tag} · NCNN FP32 ({imgsz})",
                            family=family,
                            runtime="ncnn",
                            precision="fp32",
                            dataset=ds_tag,
                            imgsz=imgsz,
                            num_classes=len(classes),
                            classes=list(classes),
                            path=str(ncnn_sub),
                            group=grp_29,
                            param_path=str(param),
                            bin_path=str(binf),
                            size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                            available=has_ncnn,
                            recommended=(family == "YOLO26n" and imgsz == 320),
                            note="Fine-tune 29 lớp (+Board, Door, Road Barrier, Table) · NCNN tối ưu Pi 4",
                        ))

                ds_tag = f"ROD-{len(classes)}"
                onnx_int8 = model_dir / "best_int8.onnx"
                if onnx_int8.is_file():
                    register(ModelSpec(
                        id=_slugify(f"onnx_{family}_rod{len(classes)}_{imgsz}_int8"),
                        name=f"{family} · {ds_tag} · ONNX INT8 ({imgsz})",
                        family=family,
                        runtime="onnx",
                        precision="int8",
                        dataset=ds_tag,
                        imgsz=imgsz,
                        num_classes=len(classes),
                        classes=list(classes),
                        path=str(onnx_int8),
                        group=grp_29,
                        size_mb=_file_mb(onnx_int8),
                        available=has_onnx,
                        recommended=(family == "YOLO26n" and imgsz == 320 and not has_ncnn),
                        note="Fine-tune 29 lớp · Static QDQ INT8 nhẹ & nhanh",
                    ))

                onnx_fp32 = model_dir / "best.onnx"
                if onnx_fp32.is_file():
                    register(ModelSpec(
                        id=_slugify(f"onnx_{family}_rod{len(classes)}_{imgsz}_fp32"),
                        name=f"{family} · {ds_tag} · ONNX FP32 ({imgsz})",
                        family=family,
                        runtime="onnx",
                        precision="fp32",
                        dataset=ds_tag,
                        imgsz=imgsz,
                        num_classes=len(classes),
                        classes=list(classes),
                        path=str(onnx_fp32),
                        group=grp_29,
                        size_mb=_file_mb(onnx_fp32),
                        available=has_onnx,
                        recommended=False,
                        note="Fine-tune 29 lớp · ONNX FP32",
                    ))

                pt_fp = model_dir / "best.pt"
                if pt_fp.is_file():
                    register(ModelSpec(
                        id=_slugify(f"pt_{family}_rod{len(classes)}_{imgsz}_fp32"),
                        name=f"{family} · {ds_tag} · PyTorch (.pt)",
                        family=family,
                        runtime="pytorch",
                        precision="fp32",
                        dataset=ds_tag,
                        imgsz=imgsz,
                        num_classes=len(classes),
                        classes=list(classes),
                        path=str(pt_fp),
                        group="PyTorch (.pt)",
                        size_mb=_file_mb(pt_fp),
                        available=has_pt,
                        note="Fine-tune 29 lớp (.pt)" + ("" if has_pt else " (cần ultralytics)"),
                    ))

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
                is_rec = False
                register(ModelSpec(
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
                    group="NCNN · ROD-25 (Khuyên dùng Pi 4)",
                    param_path=str(param),
                    bin_path=str(binf),
                    size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                    available=has_ncnn,
                    recommended=is_rec,
                    note="Tối ưu ARM NEON cho Raspberry Pi 4" if imgsz == 320 else "Độ nét cao 640px",
                ))

        # 2) Improved KD+SAT models (BOTH NCNN AND ONNX!) in 1_model_development/weights/improved
        improved_dir = MODEL_DEV_DIR / "weights" / "improved"
        if improved_dir.exists():
            for param in sorted(improved_dir.rglob("model.ncnn.param")):
                sub = param.parent
                binf = sub / "model.ncnn.bin"
                if not binf.exists():
                    continue
                imgsz, classes = _read_ncnn_metadata(sub)
                family = _infer_family(sub.name)
                mid = _slugify(f"ncnn_{family}_kdsat_{imgsz}_fp32")
                register(ModelSpec(
                    id=mid,
                    name=f"{family} (KD+SAT) · ROD-25 · NCNN FP32 ({imgsz})",
                    family=family,
                    runtime="ncnn",
                    precision="fp32",
                    dataset="ROD-25",
                    imgsz=imgsz,
                    num_classes=len(classes),
                    classes=classes,
                    path=str(sub),
                    group="Improved KD+SAT (ROD-25)",
                    param_path=str(param),
                    bin_path=str(binf),
                    size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                    available=has_ncnn,
                    recommended=False,
                    note="Cải tiến Knowledge Distillation + Safety-Aware (NCNN Pi 4)",
                ))
            for fp in sorted(improved_dir.rglob("*.onnx")):
                stem = fp.stem.lower()
                precision = "int8" if "int8" in stem else "fp32"
                imgsz = _infer_imgsz(stem, 320)
                family = _infer_family(stem)
                mid = _slugify(f"onnx_{family}_kdsat_{imgsz}_{precision}")
                register(ModelSpec(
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
                    group="Improved KD+SAT (ROD-25)",
                    size_mb=_file_mb(fp),
                    available=has_onnx,
                    recommended=False,
                    note="Mô hình cải tiến KD + Safety-Aware Training",
                ))

        # 3) ONNX FP32 & INT8 models in 1_model_development/weights/{onnx,int8}
        for folder_name, precision in (("int8", "int8"), ("onnx", "fp32")):
            onnx_dir = MODEL_DEV_DIR / "weights" / folder_name
            if not onnx_dir.exists():
                continue
            for fp in sorted(onnx_dir.glob("*.onnx")):
                stem = fp.stem
                family = _infer_family(stem)
                imgsz = _infer_imgsz(stem, 320)
                is_pretrained_coco = bool(re.match(r"^yolo(11|12|26)n_320_fp32$", stem.lower()))
                if is_pretrained_coco:
                    dataset = "COCO-80"
                    classes = list(COCO_CLASSES)
                    tag = "coco"
                    grp = "COCO-80 (NCNN / ONNX)"
                else:
                    dataset = "ROD-25"
                    classes = list(ROD_CLASSES)
                    tag = "rod"
                    grp = "ONNX INT8 · ROD-25" if precision == "int8" else "ONNX FP32 · ROD-25"
                mid = _slugify(f"onnx_{family}_{tag}_{imgsz}_{precision}")
                register(ModelSpec(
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
                    group=grp,
                    size_mb=_file_mb(fp),
                    available=has_onnx,
                    recommended=False,
                    note=(
                        "Lượng tử hóa INT8, nhẹ và nhanh" if precision == "int8"
                        else ("Pretrained COCO-80" if is_pretrained_coco else "Fine-tuned ROD-25 FP32")
                    ),
                ))

        # 4) Phase A COCO-80 320 ONNX (includes yolov8n_320_fp32 COCO-80!)
        phase_a_onnx = MODEL_DEV_DIR / "artifacts" / "pi_phase_a" / "weights" / "onnx"
        if phase_a_onnx.exists():
            for fp in sorted(phase_a_onnx.glob("*.onnx")):
                family = _infer_family(fp.stem)
                imgsz = _infer_imgsz(fp.stem, 320)
                mid = _slugify(f"onnx_{family}_coco_{imgsz}_phase_a")
                # Skip if already have COCO-80 320 for this family
                if _slugify(f"onnx_{family}_coco_{imgsz}_fp32") in models:
                    continue
                register(ModelSpec(
                    id=mid,
                    name=f"{family} · COCO-80 · ONNX FP32 ({imgsz} Phase-A)",
                    family=family,
                    runtime="onnx",
                    precision="fp32",
                    dataset="COCO-80",
                    imgsz=imgsz,
                    num_classes=len(COCO_CLASSES),
                    classes=list(COCO_CLASSES),
                    path=str(fp),
                    group="COCO-80 (NCNN / ONNX)",
                    size_mb=_file_mb(fp),
                    available=has_onnx,
                    note="Pretrained COCO-80 (Phase A)",
                ))

        # 5) Edge Device COCO-80 models (NCNN DFL, ONNX, PT)
        edge_models_dir = EDGE_DEVICE_DIR / "modules" / "vision_local" / "models"
        if edge_models_dir.exists():
            for param in sorted(edge_models_dir.glob("*.param")):
                binf = param.with_suffix(".bin")
                if not binf.exists():
                    continue
                family = _infer_family(param.stem)
                register(ModelSpec(
                    id=_slugify(f"ncnn_{param.stem}_coco_edge"),
                    name=f"{family} · COCO-80 · NCNN Edge (320)",
                    family=family,
                    runtime="ncnn",
                    precision="fp32",
                    dataset="COCO-80",
                    imgsz=320,
                    num_classes=len(COCO_CLASSES),
                    classes=list(COCO_CLASSES),
                    path=str(param.parent),
                    group="COCO-80 (NCNN / ONNX)",
                    param_path=str(param),
                    bin_path=str(binf),
                    size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                    available=has_ncnn,
                    note="Model COCO-80 gốc nhánh edge_device (DFL)",
                ))
            for fp in sorted(edge_models_dir.glob("*.onnx")):
                family = _infer_family(fp.stem)
                register(ModelSpec(
                    id=_slugify(f"onnx_{fp.stem}_coco_640_edge"),
                    name=f"{family} · COCO-80 · ONNX FP32 (640 Edge)",
                    family=family,
                    runtime="onnx",
                    precision="fp32",
                    dataset="COCO-80",
                    imgsz=640,
                    num_classes=len(COCO_CLASSES),
                    classes=list(COCO_CLASSES),
                    path=str(fp),
                    group="COCO-80 (NCNN / ONNX)",
                    size_mb=_file_mb(fp),
                    available=has_onnx,
                    note="Model COCO-80 gốc 640px (edge_device)",
                ))

        # 6) ROD Paper exports (rod-paper/*/)
        rod_paper_dir = WORKSPACE_ROOT / "rod-paper"
        if rod_paper_dir.exists():
            for sub in sorted(rod_paper_dir.iterdir()):
                if not sub.is_dir():
                    continue
                for ncnn_sub in sorted(sub.glob("*_ncnn_model")):
                    param = ncnn_sub / "model.ncnn.param"
                    binf = ncnn_sub / "model.ncnn.bin"
                    if not (param.exists() and binf.exists()):
                        continue
                    imgsz, classes = _read_ncnn_metadata(ncnn_sub)
                    family = _infer_family(sub.name)
                    register(ModelSpec(
                        id=_slugify(f"ncnn_{family}_rodpaper_{imgsz}"),
                        name=f"{family} · ROD-25 · NCNN ({imgsz} · rod-paper)",
                        family=family,
                        runtime="ncnn",
                        precision="fp32",
                        dataset="ROD-25",
                        imgsz=imgsz,
                        num_classes=len(classes),
                        classes=classes,
                        path=str(ncnn_sub),
                        group="ROD Paper (NCNN / ONNX)",
                        param_path=str(param),
                        bin_path=str(binf),
                        size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                        available=has_ncnn,
                        note="Export từ thư mục rod-paper",
                    ))
                for fp in sorted(sub.glob("*_best_int8.onnx")):
                    family = _infer_family(sub.name)
                    register(ModelSpec(
                        id=_slugify(f"onnx_{family}_rodpaper_int8"),
                        name=f"{family} · ROD-25 · ONNX INT8 (rod-paper)",
                        family=family,
                        runtime="onnx",
                        precision="int8",
                        dataset="ROD-25",
                        imgsz=_infer_imgsz(fp.stem, 320),
                        num_classes=len(ROD_CLASSES),
                        classes=list(ROD_CLASSES),
                        path=str(fp),
                        group="ROD Paper (NCNN / ONNX)",
                        size_mb=_file_mb(fp),
                        available=has_onnx,
                        note="INT8 ONNX từ thư mục rod-paper",
                    ))

        # 7) PyTorch (.pt) checkpoints (pretrained COCO-80 + ROD-25 trained + improvement runs)
        pt_sources: List[tuple[Path, str, str, List[str], str]] = []
        pt_dir = MODEL_DEV_DIR / "weights" / "pytorch"
        if pt_dir.exists():
            for fp in sorted(pt_dir.glob("*.pt")):
                pt_sources.append((fp, f"{_infer_family(fp.stem)} · COCO-80 · PyTorch (.pt)", "COCO-80", list(COCO_CLASSES), "Pretrained PyTorch COCO-80"))
        if rod_paper_dir.exists():
            for fp in sorted(rod_paper_dir.glob("*/*_best.pt")):
                fam = _infer_family(fp.parent.name)
                pt_sources.append((fp, f"{fam} · ROD-25 · PyTorch best.pt (rod-paper)", "ROD-25", list(ROD_CLASSES), "Fine-tuned ROD-25 (.pt)"))
        runs_imp = MODEL_DEV_DIR / "runs" / "improvement"
        if runs_imp.exists():
            for run_dir in sorted(runs_imp.iterdir()):
                wdir = run_dir / "weights"
                if not wdir.is_dir():
                    continue
                short_tag = re.sub(r"_\d{8}T\d{6}Z$", "", run_dir.name)
                for cand in ("best_by_safety_score.pt", "best.pt"):
                    fp = wdir / cand
                    if fp.exists():
                        fam = _infer_family(run_dir.name)
                        suffix = "safety" if "safety" in cand else "best"
                        pt_sources.append((
                            fp,
                            f"{fam} ({short_tag} · {suffix}) · ROD-25 · PyTorch (.pt)",
                            "ROD-25",
                            list(ROD_CLASSES),
                            f"Improvement run: {run_dir.name}",
                        ))
                        break

        for fp, label, dataset, classes, note in pt_sources:
            fam = _infer_family(fp.stem if fp.stem not in ("best", "best_by_safety_score") else fp.parent.parent.name)
            mid = _slugify(f"pt_{fam}_{dataset}_{fp.parent.parent.name if fp.stem.startswith('best') else fp.stem}")
            register(ModelSpec(
                id=mid,
                name=label,
                family=fam,
                runtime="pytorch",
                precision="fp32",
                dataset=dataset,
                imgsz=640 if dataset == "COCO-80" else 320,
                num_classes=len(classes),
                classes=classes,
                path=str(fp),
                group="PyTorch (.pt)",
                size_mb=_file_mb(fp),
                available=has_pt,
                note=note + ("" if has_pt else " (cần ultralytics)"),
            ))

        # 8) Dashboard fine-tuned runs: priority order NCNN -> ONNX -> PyTorch
        dashboard_runs = MODEL_DEV_DIR / "runs" / "dashboard_finetuning"
        if dashboard_runs.exists():
            for run_dir in sorted(dashboard_runs.iterdir()):
                if not run_dir.is_dir():
                    continue
                metadata_path = run_dir / "training_metadata.json"
                if not metadata_path.is_file():
                    continue
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if not isinstance(metadata, dict):
                        raise ValueError("metadata must be a JSON object")
                    classes = metadata.get("class_names")
                    if not isinstance(classes, list) or not classes or not all(isinstance(item, str) for item in classes):
                        raise ValueError("class_names must be a non-empty list of strings")
                    family = str(metadata.get("model_family") or "YOLO")
                    imgsz = int(metadata.get("imgsz", 320))
                    base_name = str(metadata.get("model_name") or f"{family} · Fine-tuned · Dashboard")
                except (OSError, ValueError, TypeError) as exc:
                    logger.warning("Could not read dashboard model metadata in %s: %s", run_dir, exc)
                    continue

                weights_dir = run_dir / "weights"

                # Priority 1: NCNN FP32 (best_ncnn_model/*.param + *.bin)
                ncnn_sub = weights_dir / "best_ncnn_model"
                if ncnn_sub.is_dir():
                    param = ncnn_sub / "model.ncnn.param"
                    binf = ncnn_sub / "model.ncnn.bin"
                    if not (param.is_file() and binf.is_file()):
                        params = sorted(ncnn_sub.glob("*.param"))
                        bins = sorted(ncnn_sub.glob("*.bin"))
                        param = params[0] if params else param
                        binf = bins[0] if bins else binf
                    if param.is_file() and binf.is_file():
                        display_name = base_name if "ncnn" in base_name.lower() else f"{base_name} · NCNN ({imgsz})"
                        register(ModelSpec(
                            id=_slugify(f"ncnn_dashboard_finetuned_{run_dir.name}"),
                            name=display_name,
                            family=family,
                            runtime="ncnn",
                            precision="fp32",
                            dataset=f"Custom-{len(classes)}",
                            imgsz=imgsz,
                            num_classes=len(classes),
                            classes=list(classes),
                            path=str(ncnn_sub),
                            group="Fine-tuned trên Dashboard",
                            param_path=str(param),
                            bin_path=str(binf),
                            size_mb=round(_file_mb(param) + _file_mb(binf), 2),
                            available=has_ncnn,
                            note=f"Fine-tuned từ dashboard (NCNN) · {len(classes)} class",
                        ))

                # Priority 2: ONNX FP32 (best.onnx)
                onnx_fp = weights_dir / "best.onnx"
                if onnx_fp.is_file():
                    display_name = base_name if "onnx" in base_name.lower() else f"{base_name} · ONNX ({imgsz})"
                    register(ModelSpec(
                        id=_slugify(f"onnx_dashboard_finetuned_{run_dir.name}"),
                        name=display_name,
                        family=family,
                        runtime="onnx",
                        precision="fp32",
                        dataset=f"Custom-{len(classes)}",
                        imgsz=imgsz,
                        num_classes=len(classes),
                        classes=list(classes),
                        path=str(onnx_fp),
                        group="Fine-tuned trên Dashboard",
                        size_mb=_file_mb(onnx_fp),
                        available=has_onnx,
                        note=f"Fine-tuned từ dashboard (ONNX) · {len(classes)} class",
                    ))

                # Priority 3: PyTorch (.pt)
                pt_fp = weights_dir / "best.pt"
                if pt_fp.is_file():
                    register(ModelSpec(
                        id=_slugify(f"pt_dashboard_finetuned_{run_dir.name}"),
                        name=base_name,
                        family=family,
                        runtime="pytorch",
                        precision="fp32",
                        dataset=f"Custom-{len(classes)}",
                        imgsz=imgsz,
                        num_classes=len(classes),
                        classes=list(classes),
                        path=str(pt_fp),
                        group="Fine-tuned trên Dashboard",
                        size_mb=_file_mb(pt_fp),
                        available=has_pt,
                        note=f"Fine-tuned từ dashboard (.pt) · {len(classes)} class",
                    ))

        self._models = models

    def list_models(self) -> List[Dict]:
        with self._lock:
            items = sorted(
                self._models.values(),
                key=lambda m: (
                    not m.available,
                    GROUP_ORDER.get(m.group, 99),
                    not m.recommended,
                    m.imgsz,
                    m.name,
                ),
            )
            return [m.to_public_dict() for m in items]

    def get(self, model_id: str) -> Optional[ModelSpec]:
        with self._lock:
            return self._models.get(model_id)

    def pick_default(self, preferred_id: str = "") -> Optional[ModelSpec]:
        with self._lock:
            if preferred_id and preferred_id in self._models and self._models[preferred_id].available:
                return self._models[preferred_id]
            candidates = [m for m in self._models.values() if m.available]
        if not candidates:
            return None
        for pred in (
            lambda m: m.recommended,
            lambda m: m.runtime == "ncnn" and m.imgsz == 320 and m.dataset == "ROD-29",
            lambda m: m.runtime == "onnx" and m.imgsz == 320 and m.dataset == "ROD-29",
            lambda m: m.runtime == "ncnn" and m.imgsz == 320 and m.dataset == "ROD-25",
            lambda m: m.runtime == "ncnn" and m.imgsz == 320,
            lambda m: m.runtime == "onnx" and m.imgsz == 320 and m.dataset == "ROD-25",
            lambda m: m.imgsz == 320,
        ):
            for m in candidates:
                if pred(m):
                    return m
        return candidates[0]
