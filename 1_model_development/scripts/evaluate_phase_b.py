#!/usr/bin/env python3
"""Validation-only checkpoint selection and locked final-test evaluation."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import box_iou

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DEV_ROOT = SCRIPT_DIR.parent
DATASET_DIR = MODEL_DEV_ROOT / "datasets" / "processed" / "rod_clean_v1"
REPORT_DIR = MODEL_DEV_ROOT / "reports" / "improvement"
DANGER_CONFIG = MODEL_DEV_ROOT / "configs" / "danger_classes.yaml"
IMAGE_SIZE = 320
NMS_IOU = 0.7
MIN_CONF = 0.001
THRESHOLDS = np.arange(5, 91, 5, dtype=np.int32) / 100
IOU_MATCH = torch.tensor([0.5])
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_metadata() -> tuple[list[str], list[int]]:
    data = yaml.safe_load((DATASET_DIR / "data.yaml").read_text())
    names = data["names"]
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names)]
    critical = set((yaml.safe_load(DANGER_CONFIG.read_text()) or {}).get("groups", {}).get("critical", {}).get("classes", []))
    missing = critical - set(names)
    if missing:
        raise ValueError(f"Critical classes missing from dataset: {sorted(missing)}")
    return names, [names.index(name) for name in critical]


def images_for_split(split: str) -> list[Path]:
    directory = DATASET_DIR / split / "images"
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def gt_boxes_for(path: Path, image_shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    labels_path = DATASET_DIR / "valid" / "labels" / f"{path.stem}.txt"
    if not labels_path.is_file() or not labels_path.stat().st_size:
        return torch.zeros((0,), dtype=torch.float32), torch.zeros((0, 4), dtype=torch.float32)
    rows = np.loadtxt(labels_path, dtype=np.float32, ndmin=2)
    height, width = image_shape
    boxes = rows[:, 1:5].copy()
    boxes[:, [0, 2]] *= width
    boxes[:, [1, 3]] *= height
    boxes[:, 0] -= boxes[:, 2] / 2
    boxes[:, 1] -= boxes[:, 3] / 2
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    return torch.from_numpy(rows[:, 0].copy()), torch.from_numpy(boxes)


def operational_sweep(model: YOLO, split: str, class_names: list[str], critical_ids: list[int]) -> list[dict[str, Any]]:
    images = images_for_split(split)
    labels_dir = DATASET_DIR / split / "labels"
    gt_by_image = {}
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Unreadable image: {path}")
        gt_by_image[path.name] = gt_boxes_for_split(labels_dir / f"{path.stem}.txt", image.shape[:2])

    detections = []
    device = 0 if torch.cuda.is_available() else "cpu"
    chunk_size = 16
    for start in range(0, len(images), chunk_size):
        chunk = images[start:start + chunk_size]
        predictions = model.predict(
            source=[str(path) for path in chunk],
            imgsz=IMAGE_SIZE,
            batch=len(chunk),
            conf=MIN_CONF,
            iou=NMS_IOU,
            max_det=300,
            stream=True,
            verbose=False,
            device=device,
        )
        for result in predictions:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                detections.append((result.path, torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,))))
            else:
                detections.append((
                    result.path,
                    boxes.xyxy.detach().cpu(),
                    boxes.conf.detach().cpu(),
                    boxes.cls.detach().cpu(),
                ))
    if len(detections) != len(images):
        raise RuntimeError(f"Prediction count {len(detections)} did not match {len(images)} validation images")

    sweep = []
    for threshold in THRESHOLDS:
        gt_counts = np.zeros(len(class_names), dtype=np.int64)
        tp_counts = np.zeros(len(class_names), dtype=np.int64)
        prediction_counts = np.zeros(len(class_names), dtype=np.int64)
        for image_path, pred_boxes, confs, pred_classes in detections:
            target_classes, target_boxes = gt_by_image[Path(image_path).name]
            if target_classes.numel():
                gt_counts += np.bincount(target_classes.numpy().astype(int), minlength=len(class_names))
            keep = confs >= float(threshold)
            pred_boxes, confs, pred_classes = pred_boxes[keep], confs[keep], pred_classes[keep]
            if pred_classes.numel():
                order = torch.argsort(confs, descending=True)
                pred_boxes, confs, pred_classes = pred_boxes[order], confs[order], pred_classes[order]
                pred_ids = pred_classes.numpy().astype(int)
                prediction_counts += np.bincount(pred_ids, minlength=len(class_names))
            if target_classes.numel() and pred_classes.numel():
                correct = BaseValidator.match_predictions(
                    _Matching(), pred_classes, target_classes, box_iou(target_boxes, pred_boxes)
                ).numpy()[:, 0]
                tp_counts += np.bincount(pred_classes.numpy().astype(int)[correct], minlength=len(class_names))

        present = np.flatnonzero(gt_counts)
        per_class_recall = {name: None for name in class_names}
        per_class_fn = {}
        class_precision, class_recall = [], []
        for class_id in present:
            true_positive = int(tp_counts[class_id])
            false_positive = int(prediction_counts[class_id] - true_positive)
            recall = true_positive / int(gt_counts[class_id])
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            per_class_recall[class_names[class_id]] = round(recall, 6)
            per_class_fn[class_names[class_id]] = int(gt_counts[class_id] - true_positive)
            class_precision.append(precision)
            class_recall.append(recall)
        dangerous = [per_class_recall[class_names[index]] for index in critical_ids if per_class_recall[class_names[index]] is not None]
        total_tp = int(tp_counts.sum())
        total_predictions = int(prediction_counts.sum())
        sweep.append({
            "confidence_threshold": round(float(threshold), 2),
            "precision": round(float(np.mean(class_precision)), 6) if class_precision else 0.0,
            "recall": round(float(np.mean(class_recall)), 6) if class_recall else 0.0,
            "dangerous_class_recall": round(float(np.mean(dangerous)), 6) if dangerous else None,
            "critical_min_recall": round(float(min(dangerous)), 6) if dangerous else None,
            "false_negatives": int(sum(per_class_fn.values())),
            "false_positives": total_predictions - total_tp,
            "false_positives_per_image": round((total_predictions - total_tp) / len(images), 6),
            "per_class_recall": per_class_recall,
            "per_class_false_negatives": per_class_fn,
        })
    return sweep


def gt_boxes_for_split(label_path: Path, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    if not label_path.is_file() or not label_path.stat().st_size:
        return torch.zeros((0,), dtype=torch.float32), torch.zeros((0, 4), dtype=torch.float32)
    rows = np.loadtxt(label_path, dtype=np.float32, ndmin=2)
    height, width = shape
    boxes = rows[:, 1:5].copy()
    boxes[:, [0, 2]] *= width
    boxes[:, [1, 3]] *= height
    boxes[:, 0] -= boxes[:, 2] / 2
    boxes[:, 1] -= boxes[:, 3] / 2
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    return torch.from_numpy(rows[:, 0].copy()), torch.from_numpy(boxes)


class _Matching:
    iouv = IOU_MATCH


def val_summary(model_path: Path, split: str, class_names: list[str], critical_ids: list[int]) -> dict[str, Any]:
    model = YOLO(str(model_path))
    result = model.val(
        data=str(DATASET_DIR / "data.yaml"),
        split=split,
        imgsz=IMAGE_SIZE,
        batch=16,
        device=0 if torch.cuda.is_available() else "cpu",
        conf=MIN_CONF,
        iou=NMS_IOU,
        max_det=300,
        plots=False,
        save_json=False,
        verbose=False,
    )
    box = result.box
    per_class_recall = {name: None for name in class_names}
    for index, class_id in enumerate(box.ap_class_index):
        per_class_recall[class_names[int(class_id)]] = round(float(box.r[index]), 6)
    critical_recalls = [per_class_recall[class_names[index]] for index in critical_ids if per_class_recall[class_names[index]] is not None]
    del model, result
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "mAP50": round(float(box.map50), 6),
        "mAP50_95": round(float(box.map), 6),
        "precision_at_f1": round(float(box.mp), 6),
        "recall_at_f1": round(float(box.mr), 6),
        "per_class_recall_at_f1": per_class_recall,
        "dangerous_class_macro_recall_at_f1": round(float(np.mean(critical_recalls)), 6) if critical_recalls else None,
        "critical_min_recall_at_f1": round(float(min(critical_recalls)), 6) if critical_recalls else None,
    }


def select_checkpoint(model_name: str, candidate_paths: list[Path]) -> dict[str, Any]:
    class_names, critical_ids = class_metadata()
    candidates = []
    for checkpoint in candidate_paths:
        if not checkpoint.is_file():
            continue
        print(f"Validation selection: {checkpoint}", flush=True)
        metrics = val_summary(checkpoint, "val", class_names, critical_ids)
        score = 0.5 * (metrics["dangerous_class_macro_recall_at_f1"] or 0) + 0.3 * (metrics["critical_min_recall_at_f1"] or 0) + 0.2 * metrics["mAP50_95"]
        candidates.append({"checkpoint": str(checkpoint.resolve()), "sha256": sha256_file(checkpoint), "validation": metrics, "selection_score_proxy": round(score, 6)})
    if not candidates:
        raise FileNotFoundError("No valid candidate checkpoints found")
    candidates.sort(key=lambda item: item["selection_score_proxy"], reverse=True)

    eligible = []
    for candidate in candidates:
        model = YOLO(candidate["checkpoint"])
        sweep = operational_sweep(model, "valid", class_names, critical_ids)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        threshold_candidates = [row for row in sweep if row["precision"] >= 0.70]
        selected_threshold = max(
            threshold_candidates,
            key=lambda row: (row["dangerous_class_recall"], row["critical_min_recall"], row["recall"], row["confidence_threshold"]),
            default=None,
        )
        candidate["threshold_sweep"] = sweep
        candidate["operational_threshold"] = selected_threshold
        candidate["selection_score"] = None
        if selected_threshold is not None:
            candidate["selection_score"] = round(
                0.5 * selected_threshold["dangerous_class_recall"]
                + 0.3 * selected_threshold["critical_min_recall"]
                + 0.2 * candidate["validation"]["mAP50_95"], 6
            )
            eligible.append(candidate)
    if not eligible:
        raise RuntimeError("No candidate checkpoint met macro precision >= 0.70 on rod_clean_v1/valid")
    eligible.sort(key=lambda item: (item["selection_score"], item["operational_threshold"]["dangerous_class_recall"], item["operational_threshold"]["critical_min_recall"]), reverse=True)
    winner = eligible[0]
    lock = {
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "variant": winner.get("variant"),
        "dataset": "rod_clean_v1/valid",
        "validation_images": len(images_for_split("valid")),
        "imgsz": IMAGE_SIZE,
        "nms_iou_threshold": NMS_IOU,
        "selection_score_formula": "0.50*dangerous_macro_recall + 0.30*critical_min_recall + 0.20*mAP50_95",
        "precision_constraint": 0.70,
        "winner": winner,
        "candidates": candidates,
    }
    return lock


def final_test(selection_path: Path) -> dict[str, Any]:
    lock = json.loads(selection_path.read_text())
    winner = lock["winner"]
    checkpoint = Path(winner["checkpoint"])
    if sha256_file(checkpoint) != winner["sha256"]:
        raise ValueError("Selected checkpoint SHA256 changed after validation lock")
    if winner["operational_threshold"] is None or winner["operational_threshold"]["precision"] < 0.70:
        raise ValueError("Selection lock does not contain a valid operational threshold")
    class_names, critical_ids = class_metadata()
    metrics = val_summary(checkpoint, "test", class_names, critical_ids)
    model = YOLO(str(checkpoint))
    test_sweep = operational_sweep(model, "test", class_names, critical_ids)
    locked_threshold = winner["operational_threshold"]["confidence_threshold"]
    test_operational_metrics = next(
        (row for row in test_sweep if row["confidence_threshold"] == locked_threshold),
        None,
    )
    if test_operational_metrics is None:
        raise ValueError(f"Locked threshold {locked_threshold} is not in the tested threshold grid")
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "rod_clean_v1/test",
        "test_images": len(images_for_split("test")),
        "model": lock["model"],
        "selected_variant": lock.get("variant"),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": winner["sha256"],
        "operational_threshold_from_valid": winner["operational_threshold"],
        "test_metrics": metrics,
        "test_operational_metrics_at_locked_threshold": test_operational_metrics,
        "note": "Final test was run after validation selection and lock.",
    }
    output = REPORT_DIR / f"final_test_{lock['model']}.json"
    output.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Select Phase-B checkpoints on validation and evaluate locked checkpoint on test")
    parser.add_argument("--mode", choices=("select", "final-test"), required=True)
    parser.add_argument("--model", choices=("yolov26n", "yolov12n"))
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--selection-lock", type=Path)
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "select":
        if not args.model or not args.candidate:
            parser.error("--model and at least one --candidate are required for --mode select")
        lock = select_checkpoint(args.model, args.candidate)
        lock["variant"] = Path(lock["winner"]["checkpoint"]).parent.parent.name
        output = REPORT_DIR / f"selection_lock_{args.model}.json"
        output.write_text(json.dumps(lock, indent=2))
        print(json.dumps({"selected": lock["winner"]["checkpoint"], "score": lock["winner"]["selection_score"], "threshold": lock["winner"]["operational_threshold"]["confidence_threshold"], "report": str(output)}, indent=2))
    else:
        if not args.selection_lock or not args.selection_lock.is_file():
            parser.error("--selection-lock must point to a validation lock; test evaluation cannot tune")
        print(json.dumps(final_test(args.selection_lock), indent=2))


if __name__ == "__main__":
    main()
