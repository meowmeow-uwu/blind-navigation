#!/usr/bin/env python3
"""Generate Phase-B ablation, threshold, training, qualitative video, and final reports."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import resource
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

try:
    from scripts.evaluate_phase_b import (
        DANGER_CONFIG,
        DATASET_DIR,
        IMAGE_SIZE,
        NMS_IOU,
        REPORT_DIR,
        class_metadata,
        images_for_split,
        operational_sweep,
        select_checkpoint,
        sha256_file,
        val_summary,
    )
except ModuleNotFoundError:
    from evaluate_phase_b import (
        DANGER_CONFIG,
        DATASET_DIR,
        IMAGE_SIZE,
        NMS_IOU,
        REPORT_DIR,
        class_metadata,
        images_for_split,
        operational_sweep,
        select_checkpoint,
        sha256_file,
        val_summary,
    )

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DEV_ROOT = SCRIPT_DIR.parent
REPO_ROOT = MODEL_DEV_ROOT.parent.parent
RUNS_DIR = MODEL_DEV_ROOT / "runs" / "improvement"
DEFAULT_VIDEO = REPO_ROOT / "example.mp4"


def discover_latest_run(prefix: str, require_completed: bool = True) -> Path | None:
    registry_path = REPORT_DIR / "experiment_registry.json"
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text())
        matches = []
        for entry in registry.get("experiments", []):
            run_name = entry.get("run_name") or ""
            if not run_name.startswith(prefix):
                continue
            if require_completed and entry.get("status") != "completed":
                continue
            run_dir = Path(entry.get("run_dir") or (RUNS_DIR / run_name))
            if (run_dir / "weights").is_dir():
                matches.append((entry.get("completed_at") or entry.get("started_at") or "", run_dir))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            return matches[0][1]
    candidates = sorted(
        (p for p in RUNS_DIR.glob(f"{prefix}*") if p.is_dir() and (p / "weights").is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def candidate_checkpoints_for_run(run_dir: Path) -> list[Path]:
    weights_dir = run_dir / "weights"
    paths = []
    for name in ("best_by_safety_score.pt", "best.pt", "last.pt"):
        candidate = weights_dir / name
        if candidate.is_file():
            paths.append(candidate)
    return paths


def evaluate_locked_test(lock: dict[str, Any], class_names: list[str], critical_ids: list[int]) -> dict[str, Any]:
    winner = lock["winner"]
    checkpoint = Path(winner["checkpoint"])
    if sha256_file(checkpoint) != winner["sha256"]:
        raise ValueError(f"Checkpoint SHA256 changed after validation lock: {checkpoint}")
    valid_op = winner["operational_threshold"]
    if valid_op is None or valid_op["precision"] < 0.70:
        raise ValueError(f"Invalid validation operational threshold for {checkpoint}")

    metrics = val_summary(checkpoint, "test", class_names, critical_ids)
    model = YOLO(str(checkpoint))
    test_sweep = operational_sweep(model, "test", class_names, critical_ids)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    locked_threshold = valid_op["confidence_threshold"]
    test_op = next((row for row in test_sweep if row["confidence_threshold"] == locked_threshold), None)
    if test_op is None:
        raise ValueError(f"Locked threshold {locked_threshold} not found in test sweep")

    critical_names = [class_names[cid] for cid in critical_ids]
    critical_fn = sum(
        int(test_op["per_class_false_negatives"].get(name, 0))
        for name in critical_names
    )
    test_op["critical_false_negatives"] = critical_fn
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": winner["sha256"],
        "selection_score_valid": winner["selection_score"],
        "operational_threshold": locked_threshold,
        "valid_operational": valid_op,
        "test_summary": metrics,
        "test_operational": test_op,
    }


def analyze_video_qualitative(
    variants: list[dict[str, Any]],
    video_path: Path,
    class_names: list[str],
    critical_ids: set[int],
    max_frames: int = 120,
) -> dict[str, Any]:
    if not video_path.is_file():
        return {"status": "skipped", "reason": f"Video not found: {video_path}", "variants": []}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"status": "failed", "reason": f"Cannot open video: {video_path}", "variants": []}
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or len(frames))
    cap.release()

    device = 0 if torch.cuda.is_available() else "cpu"
    variant_reports = []
    for item in variants:
        ckpt = item["checkpoint"]
        conf = float(item["operational_threshold"])
        model = YOLO(ckpt)
        empty_frames = 0
        total_dets = 0
        critical_dets = 0
        consecutive_crit_loss = 0
        max_consecutive_crit_loss = 0
        class_switches = 0
        nan_or_inf = False
        prev_crit_classes: set[int] | None = None

        for frame in frames:
            results = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=conf,
                iou=NMS_IOU,
                max_det=300,
                verbose=False,
                device=device,
            )
            boxes = results[0].boxes if results else None
            if boxes is None or len(boxes) == 0:
                empty_frames += 1
                consecutive_crit_loss += 1
                max_consecutive_crit_loss = max(max_consecutive_crit_loss, consecutive_crit_loss)
                curr_crit: set[int] = set()
            else:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
                if not (np.isfinite(xyxy).all() and np.isfinite(confs).all()):
                    nan_or_inf = True
                total_dets += len(cls_ids)
                curr_crit = {int(c) for c in cls_ids if int(c) in critical_ids}
                crit_count = sum(1 for c in cls_ids if int(c) in critical_ids)
                critical_dets += crit_count
                if crit_count == 0:
                    consecutive_crit_loss += 1
                    max_consecutive_crit_loss = max(max_consecutive_crit_loss, consecutive_crit_loss)
                else:
                    consecutive_crit_loss = 0
            if prev_crit_classes is not None and curr_crit != prev_crit_classes:
                class_switches += 1
            prev_crit_classes = curr_crit

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        n_frames = len(frames) or 1
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        variant_reports.append({
            "id": item["id"],
            "model": item["model"],
            "variant": item["variant"],
            "threshold": conf,
            "frames_analyzed": len(frames),
            "empty_prediction_frames": empty_frames,
            "empty_frame_rate": round(empty_frames / n_frames, 4),
            "mean_detections_per_frame": round(total_dets / n_frames, 3),
            "mean_critical_detections_per_frame": round(critical_dets / n_frames, 3),
            "max_consecutive_critical_loss_frames": max_consecutive_crit_loss,
            "critical_class_set_switches": class_switches,
            "nan_or_inf_detected": nan_or_inf,
            "process_peak_rss_mb": peak_rss_mb,
        })

    return {
        "status": "completed",
        "note": "Qualitative robustness analysis on unlabeled video only; NOT quantitative mAP/Recall.",
        "video": str(video_path),
        "total_video_frames": total_frames,
        "fps": round(fps, 2),
        "frames_evaluated": len(frames),
        "variants": variant_reports,
    }


def write_training_summary() -> None:
    registry_path = REPORT_DIR / "experiment_registry.json"
    if not registry_path.is_file():
        return
    registry = json.loads(registry_path.read_text())
    lines = [
        "# Phase-B Training Summary",
        "",
        "| Experiment | Model | Variant | Status | Epochs | Batch | Best Safety Score | Last mAP50 | Last mAP50-95 | Last Recall |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for exp in registry.get("experiments", []):
        cfg = exp.get("config", {})
        last_m = exp.get("last_validation_metrics", {})
        run_dir = Path(exp["run_dir"]) if exp.get("run_dir") else None
        best_safety = "n/a"
        if run_dir and (run_dir / "metrics.csv").is_file():
            with (run_dir / "metrics.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            if rows:
                scores = [float(r["valid/safety_score"]) for r in rows if r.get("valid/safety_score")]
                if scores:
                    best_safety = f"{max(scores):.4f}"
        lines.append(
            f"| {exp.get('experiment')} | {exp.get('model')} | {exp.get('variant')} | {exp.get('status')} | "
            f"{cfg.get('epochs', 'n/a')} | {cfg.get('batch', 'n/a')} | {best_safety} | "
            f"{last_m.get('metrics/mAP50(B)', 'n/a')} | {last_m.get('metrics/mAP50-95(B)', 'n/a')} | {last_m.get('metrics/recall(B)', 'n/a')} |"
        )
    lines.append("")
    (REPORT_DIR / "training_summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase-B ablation and final reports")
    parser.add_argument("--suffix", default="full", choices=("full", "pilot"), help="Run suffix to discover if explicit run dirs are omitted")
    parser.add_argument("--yolov26n-kd-run", type=Path)
    parser.add_argument("--yolov26n-sat-run", type=Path)
    parser.add_argument("--yolov26n-kd-sat-run", type=Path)
    parser.add_argument("--yolov12n-confirm-run", type=Path)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    class_names, critical_ids = class_metadata()
    critical_names = [class_names[cid] for cid in critical_ids]

    y26_base = REPO_ROOT / "rod-paper" / "yolov26n" / "yolo26n_best.pt"
    y12_base = REPO_ROOT / "rod-paper" / "yolov12n" / "yolov12n_best.pt"
    kd_run = args.yolov26n_kd_run or discover_latest_run(f"yolov26n_kd_{args.suffix}_")
    sat_run = args.yolov26n_sat_run or discover_latest_run(f"yolov26n_sat_{args.suffix}_")
    kd_sat_run = args.yolov26n_kd_sat_run or discover_latest_run(f"yolov26n_kd_sat_{args.suffix}_")
    y12_confirm_run = args.yolov12n_confirm_run or discover_latest_run(f"yolov12n_winner_confirm_{args.suffix}_")

    variant_specs = [
        ("E0", "yolov26n", "Baseline", [y26_base]),
        ("E1", "yolov26n", "KD", candidate_checkpoints_for_run(kd_run) if kd_run else []),
        ("E2", "yolov26n", "SAT", candidate_checkpoints_for_run(sat_run) if sat_run else []),
        ("E3", "yolov26n", "KD+SAT", candidate_checkpoints_for_run(kd_sat_run) if kd_sat_run else []),
        ("C0", "yolov12n", "Baseline", [y12_base]),
        ("C1", "yolov12n", "Winner", candidate_checkpoints_for_run(y12_confirm_run) if y12_confirm_run else []),
    ]

    valid_locks: dict[str, dict[str, Any]] = {}
    for exp_id, model_name, variant_label, cands in variant_specs:
        if not cands:
            continue
        lock = select_checkpoint(model_name, cands)
        lock["experiment_id"] = exp_id
        lock["variant_label"] = variant_label
        valid_locks[exp_id] = lock

    threshold_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "rod_clean_v1/valid",
        "selection_formula": "0.50*dangerous_macro_recall + 0.30*critical_min_recall + 0.20*mAP50_95",
        "precision_constraint": 0.70,
        "variants": {
            exp_id: {
                "model": lock["model"],
                "variant": lock["variant_label"],
                "selected_checkpoint": lock["winner"]["checkpoint"],
                "selection_score": lock["winner"]["selection_score"],
                "operational_threshold": lock["winner"]["operational_threshold"],
            }
            for exp_id, lock in valid_locks.items()
        },
    }
    (REPORT_DIR / "threshold_report.json").write_text(json.dumps(threshold_report, indent=2))

    ablation_rows = []
    per_class_rows = []
    fn_rows = []
    test_results: dict[str, dict[str, Any]] = {}
    for exp_id, lock in valid_locks.items():
        res = evaluate_locked_test(lock, class_names, critical_ids)
        test_results[exp_id] = res
        ts = res["test_summary"]
        to = res["test_operational"]
        row = {
            "id": exp_id,
            "model": lock["model"],
            "variant": lock["variant_label"],
            "checkpoint": res["checkpoint"],
            "threshold": res["operational_threshold"],
            "mAP50": ts["mAP50"],
            "mAP50_95": ts["mAP50_95"],
            "precision_op": to["precision"],
            "recall_op": to["recall"],
            "dangerous_recall_op": to["dangerous_class_recall"],
            "critical_min_op": to["critical_min_recall"],
            "critical_fn_op": to["critical_false_negatives"],
            "fp_per_image_op": to["false_positives_per_image"],
            "dangerous_recall_f1": ts["dangerous_class_macro_recall_at_f1"],
            "critical_min_f1": ts["critical_min_recall_at_f1"],
        }
        ablation_rows.append(row)
        for cls_name in class_names:
            per_class_rows.append({
                "id": exp_id,
                "model": lock["model"],
                "variant": lock["variant_label"],
                "class_name": cls_name,
                "is_critical": cls_name in critical_names,
                "recall_op": to["per_class_recall"].get(cls_name),
                "false_negatives_op": to["per_class_false_negatives"].get(cls_name),
                "recall_f1": ts["per_class_recall_at_f1"].get(cls_name),
            })
        fn_row = {"id": exp_id, "model": lock["model"], "variant": lock["variant_label"], "critical_fn_total": to["critical_false_negatives"]}
        for cname in sorted(critical_names):
            fn_row[cname] = to["per_class_false_negatives"].get(cname, 0)
        fn_rows.append(fn_row)

    deltas = {}
    if "E0" in test_results:
        base_y26 = next(r for r in ablation_rows if r["id"] == "E0")
        for eid in ("E1", "E2", "E3"):
            if eid in test_results:
                cur = next(r for r in ablation_rows if r["id"] == eid)
                deltas[f"delta_{cur['variant']}"] = {
                    "mAP50_pp": round((cur["mAP50"] - base_y26["mAP50"]) * 100, 3),
                    "mAP50_95_pp": round((cur["mAP50_95"] - base_y26["mAP50_95"]) * 100, 3),
                    "dangerous_recall_op_pp": round((cur["dangerous_recall_op"] - base_y26["dangerous_recall_op"]) * 100, 3),
                    "critical_min_op_pp": round((cur["critical_min_op"] - base_y26["critical_min_op"]) * 100, 3),
                    "critical_fn_op": cur["critical_fn_op"] - base_y26["critical_fn_op"],
                    "precision_op_pp": round((cur["precision_op"] - base_y26["precision_op"]) * 100, 3),
                }
    if "C0" in test_results and "C1" in test_results:
        base_y12 = next(r for r in ablation_rows if r["id"] == "C0")
        cur_y12 = next(r for r in ablation_rows if r["id"] == "C1")
        deltas["delta_yolov12n_confirm"] = {
            "mAP50_pp": round((cur_y12["mAP50"] - base_y12["mAP50"]) * 100, 3),
            "mAP50_95_pp": round((cur_y12["mAP50_95"] - base_y12["mAP50_95"]) * 100, 3),
            "dangerous_recall_op_pp": round((cur_y12["dangerous_recall_op"] - base_y12["dangerous_recall_op"]) * 100, 3),
            "critical_min_op_pp": round((cur_y12["critical_min_op"] - base_y12["critical_min_op"]) * 100, 3),
            "critical_fn_op": cur_y12["critical_fn_op"] - base_y12["critical_fn_op"],
            "precision_op_pp": round((cur_y12["precision_op"] - base_y12["precision_op"]) * 100, 3),
        }

    ablation_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_selection": "rod_clean_v1/valid",
        "dataset_test": "rod_clean_v1/test",
        "test_images": len(images_for_split("test")),
        "rows": ablation_rows,
        "deltas_vs_baseline": deltas,
    }
    (REPORT_DIR / "ablation_results.json").write_text(json.dumps(ablation_payload, indent=2))
    if ablation_rows:
        with (REPORT_DIR / "ablation_results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
            w.writeheader()
            w.writerows(ablation_rows)
    if per_class_rows:
        with (REPORT_DIR / "per_class_recall.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
            w.writeheader()
            w.writerows(per_class_rows)
    if fn_rows:
        with (REPORT_DIR / "critical_false_negatives.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fn_rows[0].keys()))
            w.writeheader()
            w.writerows(fn_rows)

    write_training_summary()

    if not args.skip_video:
        video_report = analyze_video_qualitative(
            [
                {
                    "id": r["id"],
                    "model": r["model"],
                    "variant": r["variant"],
                    "checkpoint": r["checkpoint"],
                    "operational_threshold": r["threshold"],
                }
                for r in ablation_rows
            ],
            args.video,
            class_names,
            set(critical_ids),
        )
        (REPORT_DIR / "qualitative_video_review.json").write_text(json.dumps(video_report, indent=2))
        vlines = [
            "# Qualitative Video Robustness Analysis",
            "",
            f"- Video: `{args.video}` (unlabeled video; NOT used for mAP/Recall/Precision).",
            f"- Frames evaluated: {video_report.get('frames_evaluated', 0)} at 320x320 using each variant's validation-locked threshold.",
            "",
            "| ID | Model | Variant | Conf | Empty Frames | Mean Dets/Frame | Mean Critical/Frame | Max Consecutive Critical Loss | Critical Class Switches | NaN/Inf |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for vr in video_report.get("variants", []):
            vlines.append(
                f"| {vr['id']} | {vr['model']} | {vr['variant']} | {vr['threshold']:.2f} | "
                f"{vr['empty_prediction_frames']} | {vr['mean_detections_per_frame']:.3f} | "
                f"{vr['mean_critical_detections_per_frame']:.3f} | {vr['max_consecutive_critical_loss_frames']} | "
                f"{vr['critical_class_set_switches']} | {vr['nan_or_inf_detected']} |"
            )
        vlines.append("")
        (REPORT_DIR / "qualitative_video_review.md").write_text("\n".join(vlines))

    flines = [
        "# Phase-B Final Improvement Report (KD vs Safety-Aware Training)",
        "",
        f"- Generated at: `{ablation_payload['generated_at']}`",
        "- Protocol: 320x320 detector improvement; checkpoints and operational confidence thresholds locked strictly on `rod_clean_v1/valid` (precision >= 0.70), evaluated once on `rod_clean_v1/test` (1,615 images).",
        "",
        "## Ablation Results (Test Set at Validation-Locked Threshold)",
        "",
        "| ID | Model | Variant | Conf | mAP50 | mAP50-95 | Danger Recall | Critical Min | Critical FN | Precision |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        flines.append(
            f"| {r['id']} | {r['model']} | {r['variant']} | {r['threshold']:.2f} | "
            f"{r['mAP50']:.4f} | {r['mAP50_95']:.4f} | {r['dangerous_recall_op']:.4f} | "
            f"{r['critical_min_op']:.4f} | {r['critical_fn_op']} | {r['precision_op']:.4f} |"
        )
    if deltas:
        flines.extend(["", "## Deltas vs Baseline", ""])
        for name, d in deltas.items():
            flines.append(
                f"- **{name}**: Danger Recall `{d['dangerous_recall_op_pp']:+.2f} pp`, "
                f"Critical Min `{d['critical_min_op_pp']:+.2f} pp`, Critical FN `{d['critical_fn_op']:+d}`, "
                f"mAP50-95 `{d['mAP50_95_pp']:+.2f} pp`, Precision `{d['precision_op_pp']:+.2f} pp`"
            )
    flines.extend(["", "## Generalization & Hardware Status", ""])
    if "C1" not in test_results:
        flines.append(
            "- **YOLO12n confirmation (`C1`)**: Deferred from this sprint per Section 6.3 due to GPU time constraint; "
            "cross-architecture generalization to YOLO12n has not yet been tested."
        )
    flines.append("- **Raspberry Pi benchmark**: `pending_pi_hardware_run` (not executed on GPU host).")
    flines.append("")
    (REPORT_DIR / "final_improvement_report.md").write_text("\n".join(flines))
    print(json.dumps({"ablation_rows": len(ablation_rows), "deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
