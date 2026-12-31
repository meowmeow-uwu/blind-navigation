import torch

from scripts.train_phase_b import PairedScaleYOLODataset


def test_paired_dataset_produces_aligned_teacher_and_student_views(monkeypatch):
    teacher_image = torch.arange(3 * 640 * 640, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(3, 640, 640)
    sample = {"img": teacher_image.clone(), "cls": torch.tensor([[2.0]]), "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]), "batch_idx": torch.tensor([0])}
    dataset = PairedScaleYOLODataset.__new__(PairedScaleYOLODataset)
    dataset.student_size = 320
    monkeypatch.setattr("ultralytics.data.dataset.YOLODataset.__getitem__", lambda self, index: sample.copy())

    item = dataset[0]

    assert item["teacher_img"].shape == (3, 640, 640)
    assert item["img"].shape == (3, 320, 320)
    assert item["teacher_img"].dtype == torch.uint8
    assert item["img"].dtype == torch.uint8
    assert torch.equal(item["cls"], sample["cls"])
    assert torch.equal(item["bboxes"], sample["bboxes"])


def test_paired_collator_stacks_teacher_views_and_keeps_target_batch_indices():
    samples = []
    for index in range(2):
        samples.append({
            "img": torch.full((3, 320, 320), index, dtype=torch.uint8),
            "teacher_img": torch.full((3, 640, 640), index, dtype=torch.uint8),
            "cls": torch.tensor([[float(index)]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
            "batch_idx": torch.tensor([0]),
        })

    batch = PairedScaleYOLODataset.collate_fn(samples)

    assert batch["img"].shape == (2, 3, 320, 320)
    assert batch["teacher_img"].shape == (2, 3, 640, 640)
    assert batch["batch_idx"].tolist() == [0, 1]
    assert batch["cls"].shape == (2, 1)


def test_yolov12n_confirm_paths_resolve_to_existing_checkpoints():
    from scripts.train_phase_b import MODEL_DEV_ROOT, load_config

    cfg = load_config("yolov12n_confirm")
    assert (MODEL_DEV_ROOT / cfg["model"]).resolve().is_file()
    assert (MODEL_DEV_ROOT / cfg["teacher"]).resolve().is_file()


def test_resolve_winner_lock_inherits_kd_sat_parameters(tmp_path):
    import json
    import yaml
    from scripts.train_phase_b import load_config, resolve_winner_lock

    winner_run = tmp_path / "yolov26n_kd_sat_full_20261126T000000Z"
    (winner_run / "weights").mkdir(parents=True)
    (winner_run / "config.yaml").write_text(yaml.safe_dump({
        "variant": "kd_sat",
        "dis": 6.0,
        "critical_class_weight": 2.0,
        "max_sampling_multiplier": 3.0,
    }))
    ckpt = winner_run / "weights" / "best_by_safety_score.pt"
    ckpt.write_bytes(b"stub")
    lock_file = tmp_path / "selection_lock_yolov26n.json"
    lock_file.write_text(json.dumps({"winner": {"checkpoint": str(ckpt)}}))

    cfg = resolve_winner_lock(lock_file, load_config("yolov12n_confirm"))

    assert cfg["winner_technique"] == "kd_sat"
    assert cfg["distill"] is True
    assert cfg["dis"] == 6.0
    assert cfg["safety_sampling"] is True
    assert cfg["critical_class_weight"] == 2.0


def test_safety_metrics_tracker_records_csv_and_best_checkpoint(tmp_path):
    import csv
    from types import SimpleNamespace
    import numpy as np
    from scripts.train_phase_b import SafetyMetricsTracker

    (tmp_path / "weights").mkdir()
    last_ckpt = tmp_path / "weights" / "last.pt"
    last_ckpt.write_bytes(b"epoch-weights")
    tracker = SafetyMetricsTracker(tmp_path, ["Bike", "Car", "Chair"], [0, 1], precision_floor=0.70)
    trainer = SimpleNamespace(
        epoch=0,
        last=last_ckpt,
        tloss={"box_loss": 1.0, "cls_loss": 0.5, "l1_loss": 0.1, "dis_loss": 2.0},
        validator=SimpleNamespace(
            metrics=SimpleNamespace(
                box=SimpleNamespace(
                    ap_class_index=np.array([0, 1, 2]),
                    r=np.array([0.80, 0.60, 0.90]),
                    map50=0.82,
                    map=0.65,
                    mp=0.75,
                    mr=0.77,
                )
            )
        ),
    )

    tracker.on_fit_epoch_end(trainer)

    assert (tmp_path / "weights" / "best_by_safety_score.pt").read_bytes() == b"epoch-weights"
    rows = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert len(rows) == 1
    assert rows[0]["epoch"] == "1"
    expected_score = round(0.50 * 0.70 + 0.30 * 0.60 + 0.20 * 0.65, 6)
    assert float(rows[0]["valid/safety_score"]) == expected_score


def test_candidate_checkpoints_for_run_prefers_safety_best_and_last(tmp_path):
    from scripts.generate_phase_b_reports import candidate_checkpoints_for_run

    weights = tmp_path / "weights"
    weights.mkdir()
    for name in ("last.pt", "best.pt", "best_by_safety_score.pt"):
        (weights / name).write_bytes(b"stub")

    found = [p.name for p in candidate_checkpoints_for_run(tmp_path)]
    assert found == ["best_by_safety_score.pt", "best.pt", "last.pt"]
