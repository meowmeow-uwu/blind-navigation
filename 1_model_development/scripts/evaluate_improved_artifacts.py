#!/usr/bin/env python3
"""Run native full-test accuracy for validation-locked improved artifacts."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DEV_ROOT = SCRIPT_DIR.parent
WEIGHTS_DIR = MODEL_DEV_ROOT / "weights" / "improved"
DATASET_DIR = MODEL_DEV_ROOT / "datasets" / "processed" / "rod_clean_v1"
REPORT_DIR = MODEL_DEV_ROOT / "reports" / "improvement"
PROFILE_SCRIPT = SCRIPT_DIR / "run_640_profile.py"
NCNN_SCRIPT = SCRIPT_DIR / "evaluate_ncnn_320.py"
IMAGE_SIZE = 320
EXPECTED_TEST_IMAGES = 1615


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load evaluation helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ncnn_eval_module():
    module = load_module("phase_b_ncnn_eval", NCNN_SCRIPT)
    module.IMAGE_SIZE = IMAGE_SIZE
    module.SPLIT = "test"
    module.TEST_IMAGES_DIR = DATASET_DIR / "test" / "images"
    module.TEST_LABELS_DIR = DATASET_DIR / "test" / "labels"
    return module


def evaluate_onnx(path: Path, int8: bool, profile: Any) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    model = YOLO(str(path))
    eval_yaml = profile._eval_yaml(DATASET_DIR)
    device = "cpu" if int8 or not torch.cuda.is_available() else "0"
    metrics = profile._run_ultralytics_val(model, eval_yaml, IMAGE_SIZE, 16, device)
    metrics.update({"runtime": "onnx", "dtype": "int8" if int8 else "fp32", "artifact": str(path)})
    return metrics


def evaluate_lock(selection_path: Path) -> dict:
    lock = json.loads(selection_path.read_text())
    model_name = lock["model"]
    winner = lock["winner"]
    checkpoint = Path(winner["checkpoint"])
    if lock["dataset"] != "rod_clean_v1/valid" or not checkpoint.is_file():
        raise ValueError("Invalid validation selection lock")
    import hashlib
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != winner["sha256"]:
        raise ValueError("Selected checkpoint hash changed")

    variant = lock.get("variant", "selected")
    artifact_dir = WEIGHTS_DIR / model_name / variant
    fp32_path = artifact_dir / f"{model_name}_{variant}_320_fp32.onnx"
    int8_path = artifact_dir / f"{model_name}_{variant}_320_int8.onnx"
    ncnn_dir = artifact_dir / f"{model_name}_{variant}_320_ncnn_fp32"

    profile = load_module("phase_b_profile", PROFILE_SCRIPT)
    critical_classes = set(
        (yaml.safe_load((MODEL_DEV_ROOT / "configs" / "danger_classes.yaml").read_text()) or {})
        .get("groups", {}).get("critical", {}).get("classes", [])
    )
    images = ncnn_eval_module().list_test_images()
    if len(images) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_TEST_IMAGES} test images; found {len(images)}")

    results = {"onnx_fp32": evaluate_onnx(fp32_path, False, profile)}
    if model_name == "yolov26n":
        results["onnx_int8"] = evaluate_onnx(int8_path, True, profile)
        ncnn_module = ncnn_eval_module()
        results["ncnn_fp32"] = ncnn_module.evaluate_model(
            model_name, images, critical_classes, model_dir_override=ncnn_dir
        )

    reference = results["onnx_fp32"]
    comparison_keys = ("mAP50", "mAP50_95", "recall", "precision")
    for key, metrics in results.items():
        if metrics.get("critical_min_recall") is None and isinstance(metrics.get("per_class_recall"), dict):
            crit_vals = [
                v for name, v in metrics["per_class_recall"].items()
                if name in critical_classes and v is not None
            ]
            if crit_vals:
                metrics["critical_min_recall"] = round(float(min(crit_vals)), 6)
        metrics["test_images"] = EXPECTED_TEST_IMAGES
        metrics["accuracy_status"] = "full_test_completed"
        metrics["deltas_vs_onnx_fp32"] = {
            name: round(metrics[name] - reference[name], 6) for name in comparison_keys
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "rod_clean_v1/test",
        "test_images": EXPECTED_TEST_IMAGES,
        "imgsz": IMAGE_SIZE,
        "selection_lock": str(selection_path.resolve()),
        "selected_checkpoint": str(checkpoint),
        "selected_checkpoint_sha256": digest,
        "operational_threshold_from_valid": winner["operational_threshold"],
        "nms_iou_threshold": 0.7,
        "metrics": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Native full-test evaluation for locked Phase-B artifacts")
    parser.add_argument("--selection-lock", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_lock(args.selection_lock)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_name = json.loads(args.selection_lock.read_text())["model"]
    variant = json.loads(args.selection_lock.read_text()).get("variant", "selected")
    output = REPORT_DIR / f"artifact_accuracy_{model_name}_{variant}.json"
    output.write_text(json.dumps(report, indent=2))
    (REPORT_DIR / f"export_equivalence_{model_name}_{variant}.json").write_text(json.dumps(report, indent=2))
    combined = {}
    for eq_path in sorted(REPORT_DIR.glob("export_equivalence_*.json")):
        key = eq_path.stem.replace("export_equivalence_", "", 1)
        combined[key] = json.loads(eq_path.read_text())
    (REPORT_DIR / "export_equivalence.json").write_text(json.dumps(combined, indent=2))

    lines = [
        f"# Native Artifact Test: {model_name} {variant}", "",
        "- Dataset: `rod_clean_v1/test` (1,615 images)",
        "- Resolution: 320x320; NMS IoU: 0.7; threshold was locked on validation.",
        "- ONNX FP32 and INT8 are evaluated with ONNX Runtime via Ultralytics; NCNN uses direct `ncnn.Net()` `.param/.bin`.",
        "- Test metrics do not feed threshold or checkpoint selection.", "",
        "| Runtime | mAP50 | mAP50-95 | Precision | Recall | Dangerous Recall | Critical Min | FN | ΔmAP50 vs FP32 | ΔmAP50-95 vs FP32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for runtime, metrics in report["metrics"].items():
        delta = metrics["deltas_vs_onnx_fp32"]
        lines.append(
            f"| {runtime} | {metrics['mAP50']:.4f} | {metrics['mAP50_95']:.4f} | "
            f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics.get('dangerous_class_macro_recall', 'n/a')} | {metrics.get('critical_min_recall', 'n/a')} | "
            f"{metrics.get('false_negatives', 'n/a')} | {delta['mAP50']:+.4f} | {delta['mAP50_95']:+.4f} |"
        )
    lines.extend(["", "Per-class recall, per-class false negatives, and artifact hashes are in the JSON report.", ""])
    (REPORT_DIR / f"artifact_accuracy_{model_name}_{variant}.md").write_text("\n".join(lines))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
