#!/usr/bin/env python3
"""Phase-B training entrypoint for baseline, KD, SAT, and KD+SAT experiments."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import subprocess
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import WeightedRandomSampler
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DEV_ROOT = SCRIPT_DIR.parent
DATASET_DIR = MODEL_DEV_ROOT / "datasets" / "processed" / "rod_clean_v1"
CONFIG_DIR = MODEL_DEV_ROOT / "configs" / "improvement"
REPORT_DIR = MODEL_DEV_ROOT / "reports" / "improvement"
RUN_DIR = MODEL_DEV_ROOT / "runs" / "improvement"
DANGER_CONFIG = MODEL_DEV_ROOT / "configs" / "danger_classes.yaml"


class PairedScaleYOLODataset(YOLODataset):
    """Apply one 640px augmentation, then create aligned teacher/student views."""

    def __getitem__(self, index: int) -> dict:
        sample = super().__getitem__(index)
        teacher_image = sample["img"]
        student_image = F.interpolate(
            teacher_image.unsqueeze(0).float(),
            size=(self.student_size, self.student_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).round().clamp_(0, 255).to(teacher_image.dtype)
        sample["teacher_img"] = teacher_image
        sample["img"] = student_image
        return sample

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        teacher_images = torch.stack([item.pop("teacher_img") for item in batch], 0)
        collated = YOLODataset.collate_fn(batch)
        collated["teacher_img"] = teacher_images
        return collated


class PairedResolutionDistillationModel(DistillationModel):
    """Distill from the aligned 640px teacher view into the 320px student."""

    def loss(self, batch, preds=None):
        if not self.training or "teacher_img" not in batch:
            return super().loss(batch, preds)

        loss_distill = torch.zeros(1, device=batch["img"].device)
        self._teacher_feats.clear()
        self._student_feats.clear()
        with torch.no_grad():
            self.teacher_model(batch["teacher_img"])
        student_preds = self.student_model(batch["img"])
        regular_loss, loss_items = self.student_model.loss(batch, student_preds)

        neck_count = len(self.feats_idx) - 1
        teacher_head = self._teacher_feats[neck_count]
        teacher_scores = (
            self.decouple_outputs(teacher_head, branch="one2many")["scores"]
            + self.decouple_outputs(teacher_head, branch="one2one")["scores"]
        ) / 2
        teacher_neck_feats = [self._teacher_feats[index] for index in range(neck_count)]
        parts = torch.split(
            teacher_scores,
            [feature.shape[-2] * feature.shape[-1] for feature in teacher_neck_feats],
            dim=-1,
        )
        teacher_scores = tuple(part.sigmoid().max(dim=1, keepdim=True).values for part in parts)

        for index in range(neck_count):
            teacher_feature = self.decouple_outputs(self._teacher_feats[index])
            student_feature = self.projector[index](self.decouple_outputs(self._student_feats[index]))
            student_size = student_feature.shape[-2:]
            teacher_feature = F.interpolate(teacher_feature, size=student_size, mode="bilinear", align_corners=False)
            teacher_score = teacher_scores[index].reshape(
                teacher_scores[index].shape[0], 1, *self._teacher_feats[index].shape[-2:]
            )
            teacher_score = F.interpolate(teacher_score, size=student_size, mode="bilinear", align_corners=False)
            teacher_score = teacher_score.flatten(2)
            loss_distill += self.loss_sl2(
                student_feature,
                teacher_feature,
                feat_idx=0,
                teacher_scores=(teacher_score,),
            ) * self.dis

        loss_items["dis_loss"] = loss_distill.detach()
        return torch.cat([regular_loss, loss_distill * batch["img"].shape[0]]), loss_items


class PhaseBDetectionTrainer(DetectionTrainer):
    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        self.variant = overrides.pop("variant", "baseline")
        self.critical_class_weight = float(overrides.pop("critical_class_weight", 2.0))
        self.max_sampling_multiplier = float(overrides.pop("max_sampling_multiplier", 3.0))
        self.safety_sampling = bool(overrides.pop("safety_sampling", False))
        self.teacher_size = int(overrides.pop("teacher_size", 640))
        base_cfg = DEFAULT_CFG_DICT.copy() if cfg is None else cfg
        super().__init__(cfg=base_cfg, overrides=overrides, _callbacks=_callbacks)

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = -1, mode: str = "train"):
        if mode != "train" or self.variant not in {"kd", "sat", "kd_sat", "winner_confirm"}:
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        with torch_distributed_zero_first(rank):
            dataset_args = copy.deepcopy(self.args)
            dataset_args.imgsz = self.teacher_size
            dataset = build_yolo_dataset(
                dataset_args,
                dataset_path,
                batch_size,
                self.data,
                mode=mode,
                rect=False,
                stride=max(int(unwrap_model(self.model).stride.max()), 32),
            )
        dataset.__class__ = PairedScaleYOLODataset
        dataset.student_size = int(self.args.imgsz)
        dataset.collate_fn = PairedScaleYOLODataset.collate_fn

        if not self.safety_sampling:
            return build_dataloader(
                dataset,
                batch=batch_size,
                workers=self.args.workers,
                shuffle=True,
                rank=rank,
                drop_last=self.args.compile,
                device=self.device,
            )

        critical_names = set(
            (yaml.safe_load(DANGER_CONFIG.read_text()) or {})
            .get("groups", {}).get("critical", {}).get("classes", [])
        )
        names = {int(k): str(v) for k, v in self.data["names"].items()}
        critical_ids = {class_id for class_id, name in names.items() if name in critical_names}
        weights = []
        critical_weight = self.critical_class_weight
        max_multiplier = self.max_sampling_multiplier
        critical_weight = min(max(critical_weight, 1.0), max_multiplier)
        orig_img_counts = {name: 0 for name in names.values()}
        weighted_img_sums = {name: 0.0 for name in names.values()}
        critical_images = 0
        for label in dataset.labels:
            class_ids = set(np.asarray(label.get("cls", [])).astype(int).reshape(-1).tolist())
            has_critical = any(class_id in critical_ids for class_id in class_ids)
            weight = critical_weight if has_critical else 1.0
            weights.append(weight)
            if has_critical:
                critical_images += 1
            for class_id in class_ids:
                if class_id in names:
                    orig_img_counts[names[class_id]] += 1
                    weighted_img_sums[names[class_id]] += weight
        total_weight = float(sum(weights)) or 1.0
        n_images = len(weights)
        sampling_stats = {
            "total_images": n_images,
            "critical_images": critical_images,
            "non_critical_images": n_images - critical_images,
            "critical_class_weight": critical_weight,
            "max_sampling_multiplier": max_multiplier,
            "per_class_original_images": orig_img_counts,
            "per_class_expected_sampled_images": {
                cls_name: round(n_images * weighted_img_sums[cls_name] / total_weight, 2)
                for cls_name in names.values()
            },
            "per_class_effective_multiplier": {
                cls_name: round((n_images * weighted_img_sums[cls_name] / total_weight) / orig_img_counts[cls_name], 4)
                if orig_img_counts[cls_name] > 0 else None
                for cls_name in names.values()
            },
        }
        save_dir = Path(getattr(self, "save_dir", RUN_DIR))
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "sat_sampling_stats.json").write_text(json.dumps(sampling_stats, indent=2))
        generator = torch.Generator()
        generator.manual_seed(int(getattr(self.args, "seed", 42)) + 6148914691236517205)
        sampler = WeightedRandomSampler(weights=torch.tensor(weights, dtype=torch.float64),
                                         num_samples=len(dataset), replacement=True,
                                         generator=generator)
        nd = torch.cuda.device_count() if self.device.type == "cuda" else 0
        batches = max(1, (len(dataset) + batch_size - 1) // batch_size)
        nw = min(os.cpu_count() // max(nd, 1), int(getattr(self.args, "workers", 8)), batches)
        pin_memory = nd > 0
        return InfiniteDataLoader(dataset=dataset, batch_size=min(batch_size, len(dataset)),
                                  shuffle=False, num_workers=nw, sampler=sampler,
                                  pin_memory=pin_memory,
                                  collate_fn=dataset.collate_fn,
                                  prefetch_factor=(4 if nw > 0 else None),
                                  worker_init_fn=None)

    def preprocess_batch(self, batch: dict) -> dict:
        teacher_images = batch.pop("teacher_img", None)
        batch = super().preprocess_batch(batch)
        if teacher_images is not None:
            batch["teacher_img"] = teacher_images.to(self.device, non_blocking=self.device.type not in {"cpu", "mps"}).float() / 255
        return batch

    def _setup_train(self):
        super()._setup_train()
        if self.args.distill_model is not None:
            student_teacher = unwrap_model(self.model)
            if not isinstance(student_teacher, DistillationModel):
                raise TypeError("Expected Ultralytics DistillationModel after trainer setup")
            student_teacher.__class__ = PairedResolutionDistillationModel


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(name: str) -> dict:
    common = yaml.safe_load((CONFIG_DIR / "common.yaml").read_text())
    variant = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
    common.update(variant)
    return common


def freeze_dataset_manifest(output: Path) -> dict:
    splits = {}
    for split in ("train", "valid", "test"):
        image_dir = DATASET_DIR / split / "images"
        label_dir = DATASET_DIR / split / "labels"
        files = sorted(p for folder in (image_dir, label_dir) if folder.is_dir() for p in folder.iterdir() if p.is_file())
        digest = hashlib.sha256()
        for path in files:
            relative = path.relative_to(DATASET_DIR).as_posix().encode()
            digest.update(relative)
            digest.update(bytes.fromhex(sha256_file(path)))
        splits[split] = {
            "image_count": sum(path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"} for path in image_dir.iterdir()) if image_dir.is_dir() else 0,
            "label_count": sum(1 for _ in label_dir.glob("*.txt")) if label_dir.is_dir() else 0,
            "files_sha256": digest.hexdigest(),
        }
    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(), "dataset": str(DATASET_DIR), "splits": splits}
    output.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_danger_class_metadata() -> tuple[list[str], list[int]]:
    data = yaml.safe_load((DATASET_DIR / "data.yaml").read_text())
    names = data["names"]
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names)]
    critical = set(
        (yaml.safe_load(DANGER_CONFIG.read_text()) or {})
        .get("groups", {})
        .get("critical", {})
        .get("classes", [])
    )
    missing = critical - set(names)
    if missing:
        raise ValueError(f"Critical classes missing from dataset: {sorted(missing)}")
    return names, [names.index(name) for name in critical]


def resolve_winner_lock(winner_lock_path: Path, config: dict) -> dict:
    winner_lock = json.loads(winner_lock_path.read_text())
    selected_checkpoint = Path(winner_lock["winner"]["checkpoint"])
    winner_run_dir = selected_checkpoint.parent.parent
    winner_cfg_path = winner_run_dir / "config.yaml"
    winner_cfg = yaml.safe_load(winner_cfg_path.read_text()) if winner_cfg_path.is_file() else {}
    winner_technique = winner_cfg.get("variant")
    if winner_technique not in {"kd", "sat", "kd_sat", "baseline"}:
        tag = f"_{winner_lock.get('variant') or winner_run_dir.name}_"
        if "_kd_sat_" in tag:
            winner_technique = "kd_sat"
        elif "_kd_" in tag:
            winner_technique = "kd"
        elif "_sat_" in tag:
            winner_technique = "sat"
        else:
            winner_technique = "baseline"
    config = dict(config)
    config["distill"] = winner_technique in {"kd", "kd_sat"}
    config["safety_sampling"] = winner_technique in {"sat", "kd_sat"}
    if config["distill"]:
        inherited_dis = float(winner_cfg.get("dis", 6.0) or 6.0)
        config["dis"] = inherited_dis if inherited_dis > 0 else 6.0
    else:
        config["dis"] = 0.0
    if config["safety_sampling"]:
        inherited_weight = float(winner_cfg.get("critical_class_weight", 2.0) or 2.0)
        config["critical_class_weight"] = inherited_weight if inherited_weight > 1.0 else 2.0
        if "max_sampling_multiplier" in winner_cfg:
            config["max_sampling_multiplier"] = float(winner_cfg["max_sampling_multiplier"])
    else:
        config["critical_class_weight"] = 1.0
    config["winner_technique"] = winner_technique
    config["winner_lock"] = str(winner_lock_path.resolve())
    return config


class SafetyMetricsTracker:
    """Log per-epoch safety metrics to metrics.csv and save best_by_safety_score.pt."""

    CSV_FIELDS = [
        "epoch",
        "train/detection_loss",
        "train/box_loss",
        "train/cls_loss",
        "train/l1_loss",
        "train/dis_loss",
        "valid/mAP50",
        "valid/mAP50_95",
        "valid/precision",
        "valid/recall",
        "valid/dangerous_recall",
        "valid/critical_min_recall",
        "valid/safety_score",
    ]

    def __init__(self, run_dir: Path, class_names: list[str], critical_ids: list[int], precision_floor: float = 0.70):
        self.run_dir = run_dir
        self.metrics_csv = run_dir / "metrics.csv"
        self.class_names = class_names
        self.critical_ids = critical_ids
        self.precision_floor = precision_floor
        self.best_qualified_score = -1.0
        self.best_fallback_score = -1.0
        self.best_epoch = None
        self.best_safety_score = None
        if self.metrics_csv.is_file():
            with self.metrics_csv.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    score = float(row.get("valid/safety_score") or 0.0)
                    prec = float(row.get("valid/precision") or 0.0)
                    ep = int(float(row.get("epoch") or 0))
                    if prec >= self.precision_floor and score > self.best_qualified_score:
                        self.best_qualified_score = score
                        self.best_safety_score = round(score, 6)
                        self.best_epoch = ep
                    elif self.best_qualified_score < 0 and score > self.best_fallback_score:
                        self.best_fallback_score = score
                        self.best_safety_score = round(score, 6)
                        self.best_epoch = ep

    def on_fit_epoch_end(self, trainer) -> None:
        validator = getattr(trainer, "validator", None)
        metrics_obj = getattr(validator, "metrics", None)
        box = getattr(metrics_obj, "box", None)
        if box is None:
            return
        per_class_recall: dict[int, float] = {}
        for idx, cls_id in enumerate(getattr(box, "ap_class_index", [])):
            if idx < len(box.r):
                per_class_recall[int(cls_id)] = float(box.r[idx])
        critical_recalls = [per_class_recall[cid] for cid in self.critical_ids if cid in per_class_recall]
        dangerous_recall = float(np.mean(critical_recalls)) if critical_recalls else 0.0
        critical_min_recall = float(min(critical_recalls)) if critical_recalls else 0.0
        map50 = float(getattr(box, "map50", 0.0))
        map50_95 = float(getattr(box, "map", 0.0))
        precision = float(getattr(box, "mp", 0.0))
        recall = float(getattr(box, "mr", 0.0))
        safety_score = 0.50 * dangerous_recall + 0.30 * critical_min_recall + 0.20 * map50_95

        tloss = getattr(trainer, "tloss", None) or {}
        if isinstance(tloss, dict):
            box_loss = float(tloss.get("box_loss", 0.0))
            cls_loss = float(tloss.get("cls_loss", 0.0))
            l1_loss = float(tloss.get("l1_loss", 0.0))
            dis_loss = float(tloss.get("dis_loss", 0.0))
        else:
            box_loss = cls_loss = l1_loss = dis_loss = 0.0
        det_loss = box_loss + cls_loss + l1_loss
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1

        write_header = not self.metrics_csv.exists()
        with self.metrics_csv.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "epoch": epoch_num,
                "train/detection_loss": round(det_loss, 6),
                "train/box_loss": round(box_loss, 6),
                "train/cls_loss": round(cls_loss, 6),
                "train/l1_loss": round(l1_loss, 6),
                "train/dis_loss": round(dis_loss, 6),
                "valid/mAP50": round(map50, 6),
                "valid/mAP50_95": round(map50_95, 6),
                "valid/precision": round(precision, 6),
                "valid/recall": round(recall, 6),
                "valid/dangerous_recall": round(dangerous_recall, 6),
                "valid/critical_min_recall": round(critical_min_recall, 6),
                "valid/safety_score": round(safety_score, 6),
            })

        last_ckpt = Path(getattr(trainer, "last", self.run_dir / "weights" / "last.pt"))
        if not last_ckpt.is_file():
            return
        best_safety_ckpt = last_ckpt.parent / "best_by_safety_score.pt"
        if precision >= self.precision_floor:
            if safety_score > self.best_qualified_score:
                self.best_qualified_score = safety_score
                self.best_safety_score = round(safety_score, 6)
                self.best_epoch = epoch_num
                shutil.copy2(last_ckpt, best_safety_ckpt)
        elif self.best_qualified_score < 0 and safety_score > self.best_fallback_score:
            self.best_fallback_score = safety_score
            self.best_safety_score = round(safety_score, 6)
            self.best_epoch = epoch_num
            shutil.copy2(last_ckpt, best_safety_ckpt)


def main():
    parser = argparse.ArgumentParser(description="Run Phase-B improvement experiment")
    parser.add_argument("--config", required=True, choices=[p.stem for p in CONFIG_DIR.glob("yolo*.yaml")])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--winner-lock", type=Path)
    parser.add_argument("--resume-run", type=Path, help="Existing run directory to resume from weights/last.pt")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.config == "yolov12n_confirm" and not args.winner_lock and not args.pilot and not args.resume_run:
        parser.error("--winner-lock is required for a full YOLO12n confirmation run")
    if args.winner_lock:
        config = resolve_winner_lock(args.winner_lock, config)
    if args.pilot:
        config["epochs"] = 2
        config["patience"] = 2
        config["batch"] = 8
    if args.epochs:
        config["epochs"] = args.epochs
    if args.batch:
        config["batch"] = args.batch

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    registry_path = REPORT_DIR / "experiment_registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {"experiments": []}

    model_path = (MODEL_DEV_ROOT / config["model"]).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    teacher_path = (MODEL_DEV_ROOT / config["teacher"]).resolve() if config.get("teacher") else None
    if teacher_path and not teacher_path.is_file():
        raise FileNotFoundError(teacher_path)

    if args.resume_run:
        run_dir = args.resume_run.resolve()
        resume_ckpt = run_dir / "weights" / "last.pt"
        if not resume_ckpt.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")
        saved_cfg_path = run_dir / "config.yaml"
        if saved_cfg_path.is_file():
            config = yaml.safe_load(saved_cfg_path.read_text())
            teacher_path = (MODEL_DEV_ROOT / config["teacher"]).resolve() if config.get("teacher") else None
        run_name = run_dir.name
        experiment_id = run_name
        dataset_manifest = json.loads((run_dir / "dataset_manifest_hash.json").read_text()) if (run_dir / "dataset_manifest_hash.json").is_file() else freeze_dataset_manifest(REPORT_DIR / f"{experiment_id}_dataset_manifest.json")
        model = YOLO(str(resume_ckpt))
    else:
        run_suffix = "pilot" if args.pilot else "full"
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_name = f"{config['model_name']}_{config['variant']}_{run_suffix}_{run_id}"
        experiment_id = f"{args.config}_{run_suffix}_{run_id}"
        dataset_manifest = freeze_dataset_manifest(REPORT_DIR / f"{experiment_id}_dataset_manifest.json")
        model = YOLO(str(model_path))
        run_dir = RUN_DIR / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
    class_names, critical_ids = load_danger_class_metadata()
    safety_tracker = SafetyMetricsTracker(
        run_dir,
        class_names,
        critical_ids,
        precision_floor=float(config.get("selection", {}).get("precision_constraint", 0.70)),
    )
    model.add_callback("on_fit_epoch_end", safety_tracker.on_fit_epoch_end)
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(MODEL_DEV_ROOT.parent.parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = "unavailable"
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2))
    (run_dir / "git_commit.txt").write_text(git_commit + "\n")
    (run_dir / "dataset_manifest_hash.json").write_text(json.dumps(dataset_manifest, indent=2))
    (run_dir / "dataset_manifest_hash.txt").write_text(
        "\n".join(f"{split}: {info['files_sha256']}" for split, info in dataset_manifest["splits"].items()) + "\n"
    )
    (run_dir / "student_init_sha256.txt").write_text(sha256_file(model_path) + "\n")
    if teacher_path:
        (run_dir / "teacher_sha256.txt").write_text(sha256_file(teacher_path) + "\n")
    train_kwargs = {
        "data": str((DATASET_DIR / "data.yaml").resolve()),
        "imgsz": config["imgsz"],
        "epochs": config["epochs"],
        "patience": config["patience"],
        "batch": config["batch"],
        "optimizer": config["optimizer"],
        "lr0": config["lr0"],
        "weight_decay": config["weight_decay"],
        "cos_lr": config["cos_lr"],
        "amp": config["amp"],
        "workers": config["workers"],
        "seed": config["seed"],
        "deterministic": True,
        "project": str(RUN_DIR),
        "name": run_name,
        "exist_ok": True,
        "trainer": PhaseBDetectionTrainer,
        "variant": config["variant"],
        "critical_class_weight": config["critical_class_weight"],
        "max_sampling_multiplier": config["max_sampling_multiplier"],
        "safety_sampling": config["safety_sampling"],
        "teacher_size": 640,
        "save_period": -1 if args.pilot else 5,
    }
    if config["distill"]:
        train_kwargs.update({"distill_model": str(teacher_path), "dis": config["dis"]})
    if not args.pilot:
        train_kwargs["save_period"] = 5
    if args.resume_run:
        train_kwargs["resume"] = str((run_dir / "weights" / "last.pt").resolve())

    record = {
        "experiment": experiment_id,
        "config_name": args.config,
        "model": config["model_name"],
        "variant": config["variant"],
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATASET_DIR),
        "student_init_sha256": sha256_file(model_path),
        "teacher_sha256": sha256_file(teacher_path) if teacher_path else None,
        "config": config,
        "train_kwargs": {k: v for k, v in train_kwargs.items() if k not in {"trainer"}},
    }
    registry["experiments"] = [r for r in registry["experiments"] if r.get("experiment") != experiment_id]
    registry["experiments"].append(record)
    registry_path.write_text(json.dumps(registry, indent=2))

    try:
        model.train(**train_kwargs)
    except Exception as error:
        record["status"] = "failed"
        record["failed_at"] = datetime.now(timezone.utc).isoformat()
        record["error"] = f"{type(error).__name__}: {error}"
        registry["experiments"] = [r for r in registry["experiments"] if r.get("experiment") != experiment_id]
        registry["experiments"].append(record)
        registry_path.write_text(json.dumps(registry, indent=2))
        raise
    record["status"] = "completed"
    record["completed_at"] = datetime.now(timezone.utc).isoformat()
    record["run_name"] = run_name
    record["run_dir"] = str(run_dir)
    record["last_validation_metrics"] = getattr(model.trainer, "metrics", {})
    registry["experiments"] = [r for r in registry["experiments"] if r.get("experiment") != experiment_id]
    registry["experiments"].append(record)
    registry_path.write_text(json.dumps(registry, indent=2))
    print(json.dumps({"experiment": args.config, "run_name": run_name, "status": "completed"}, indent=2))


if __name__ == "__main__":
    main()
