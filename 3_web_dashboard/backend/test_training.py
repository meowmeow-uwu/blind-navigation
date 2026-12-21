import zipfile
import json

import pytest
import yaml

from backend.training import _extract_dataset, parse_class_names
from backend.model_registry import ModelRegistry
import backend.model_registry as model_registry


def test_extract_dataset_rewrites_paths_and_class_names(tmp_path):
    archive_path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "data.yaml",
            "path: /old/machine/dataset\ntrain: train/images\nval: valid/images\nnc: 2\nnames: [old_a, old_b]\n",
        )
        archive.writestr("train/images/sample.jpg", b"image")
        archive.writestr("valid/images/sample.jpg", b"image")

    data_yaml = _extract_dataset(archive_path, tmp_path / "expanded", ["new_a", "new_b"])
    result = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))

    assert result["nc"] == 2
    assert result["names"] == {0: "new_a", 1: "new_b"}
    assert result["train"] == str((tmp_path / "expanded" / "train" / "images").resolve())
    assert result["val"] == str((tmp_path / "expanded" / "valid" / "images").resolve())


def test_extract_dataset_rejects_zip_path_traversal(tmp_path):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escaped.txt", "not allowed")

    with pytest.raises(ValueError, match="không an toàn"):
        _extract_dataset(archive_path, tmp_path / "expanded", ["object"])

    assert not (tmp_path / "escaped.txt").exists()


def test_parse_class_names_accepts_lines_and_commas_but_rejects_duplicates():
    assert parse_class_names("person, car\nstairs") == ["person", "car", "stairs"]
    with pytest.raises(ValueError, match="trùng nhau"):
        parse_class_names("Person\nperson")


def test_registry_discovers_dashboard_finetuned_classes(tmp_path, monkeypatch):
    model_dev = tmp_path / "model-development"
    run_dir = model_dev / "runs" / "dashboard_finetuning" / "job123"
    (run_dir / "weights").mkdir(parents=True)
    checkpoint = run_dir / "weights" / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    (run_dir / "training_metadata.json").write_text(
        json.dumps({"model_family": "YOLOv8n", "class_names": ["curb", "stairs"], "imgsz": 320}),
        encoding="utf-8",
    )
    monkeypatch.setattr(model_registry, "MODEL_DEV_DIR", model_dev)
    monkeypatch.setattr(model_registry, "EDGE_DEVICE_DIR", tmp_path / "edge")
    monkeypatch.setattr(model_registry, "WORKSPACE_ROOT", tmp_path)

    registry = ModelRegistry()
    model = next(item for item in registry.list_models() if item["id"] == "pt_dashboard_finetuned_job123")

    assert model["dataset"] == "Custom-2"
    assert registry.get(model["id"]).classes == ["curb", "stairs"]
