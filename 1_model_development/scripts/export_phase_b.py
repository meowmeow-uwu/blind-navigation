#!/usr/bin/env python3
"""Export only validation-locked Phase-B checkpoints to deployment runtimes."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DEV_ROOT = SCRIPT_DIR.parent
DATASET_DIR = MODEL_DEV_ROOT / "datasets" / "processed" / "rod_clean_v1"
REPORT_DIR = MODEL_DEV_ROOT / "reports" / "improvement"
OUTPUT_ROOT = MODEL_DEV_ROOT / "weights" / "improved"
IMAGE_SIZE = 320


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_artifact(path: Path, runtime: str) -> dict[str, Any]:
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    return {
        "runtime": runtime,
        "path": str(path.resolve()),
        "files": [
            {"path": str(item.relative_to(path if path.is_dir() else path.parent)), "size_bytes": item.stat().st_size, "sha256": sha256_file(item)}
            for item in files
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a validation-locked Phase-B checkpoint")
    parser.add_argument("--selection-lock", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(args.selection_lock.read_text())
    checkpoint = Path(lock["winner"]["checkpoint"]).resolve()
    if sha256_file(checkpoint) != lock["winner"]["sha256"]:
        raise ValueError("Selected checkpoint hash changed after validation lock")
    threshold = lock["winner"].get("operational_threshold")
    if not threshold or threshold["precision"] < 0.70:
        raise ValueError("Checkpoint lock does not include an operational threshold meeting precision >= 0.70")

    model_name = lock["model"]
    variant = lock.get("variant", "selected")
    output_dir = OUTPUT_ROOT / model_name / variant
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}

    fp32_model = YOLO(str(checkpoint))
    exported_onnx = Path(fp32_model.export(
        format="onnx", imgsz=IMAGE_SIZE, batch=1, dynamic=False,
        simplify=True, opset=12, half=False, int8=False, nms=False, device="cpu",
    ))
    onnx_fp32_path = output_dir / f"{model_name}_{variant}_320_fp32.onnx"
    shutil.copy2(exported_onnx, onnx_fp32_path)
    artifacts["onnx_fp32"] = record_artifact(onnx_fp32_path, "onnx_fp32")

    if model_name == "yolov26n":
        int8_path = output_dir / f"{model_name}_{variant}_320_int8.onnx"
        try:
            int8_export = Path(YOLO(str(checkpoint)).export(
                format="onnx", imgsz=IMAGE_SIZE, int8=True,
                data=str((DATASET_DIR / "data.yaml").resolve()), device="cpu",
            ))
            shutil.copy2(int8_export, int8_path)
        except Exception as error:
            print(f"Ultralytics INT8 export fallback to ORT dynamic quantization: {error}", flush=True)
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(str(onnx_fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        artifacts["onnx_int8"] = record_artifact(int8_path, "onnx_int8_ptq")

        ncnn_export = Path(YOLO(str(checkpoint)).export(format="ncnn", imgsz=IMAGE_SIZE, half=False, device="cpu"))
        if not ncnn_export.is_dir():
            raise RuntimeError(f"Ultralytics NCNN export did not return a model directory: {ncnn_export}")
        ncnn_path = output_dir / f"{model_name}_{variant}_320_ncnn_fp32"
        if ncnn_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing improved NCNN artifact: {ncnn_path}")
        shutil.copytree(ncnn_export, ncnn_path)
        artifacts["ncnn_fp32"] = record_artifact(ncnn_path, "ncnn_fp32")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "variant": variant,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": lock["winner"]["sha256"],
        "dataset_selection": "rod_clean_v1/valid",
        "test_used_for_tuning": False,
        "imgsz": IMAGE_SIZE,
        "operational_threshold": threshold,
        "nms_iou_threshold": lock["nms_iou_threshold"],
        "artifacts": artifacts,
        "accuracy_status": "exported_pending_native_full_test",
        "pi_benchmark_status": "not_run_on_gpu_host",
    }
    manifest_path = output_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"export_{model_name}_{variant}.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"output_dir": str(output_dir), "runtimes": sorted(artifacts), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
