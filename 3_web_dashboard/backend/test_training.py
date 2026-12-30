"""Unit tests for BlindNav remote Kaggle fine-tuning, webhook security, and ModelRegistry."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from fastapi.testclient import TestClient

_THIS_DIR = Path(__file__).resolve().parent
_DASHBOARD_DIR = _THIS_DIR.parent
if _DASHBOARD_DIR.parent.name == "refactored_drafts":
    _ORIG_DASHBOARD_DIR = _DASHBOARD_DIR.parent.parent / "3_web_dashboard"
    if str(_ORIG_DASHBOARD_DIR) not in sys.path:
        sys.path.insert(0, str(_ORIG_DASHBOARD_DIR))
    import backend as _backend_pkg

    if str(_THIS_DIR) not in _backend_pkg.__path__:
        _backend_pkg.__path__.insert(0, str(_THIS_DIR))
elif str(_DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_DIR))

from backend import app as app_module
from backend import model_registry
from backend import training as training_module
from backend.config import ROD_CLASSES
from backend.model_registry import ModelRegistry
from backend.training import (
    KaggleTrainingBackend,
    TrainingManager,
    _extract_dataset,
    parse_class_names,
)


# ------------------------------------------------------------------
# Helpers & Fixtures
# ------------------------------------------------------------------
def _make_zip_bytes(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buf.getvalue()


def _wait_for_status(
    manager: TrainingManager,
    job_id: str,
    expected: set[str],
    timeout: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_job: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        last_job = job
        if job is not None and job["status"] in expected:
            return job
        time.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach {expected} in {timeout}s; last={last_job}")


def _make_workers_dir(tmp_path: Path) -> Path:
    workers_dir = tmp_path / "kaggle_workers"
    (workers_dir / "cpu_autolabel").mkdir(parents=True)
    (workers_dir / "gpu_train").mkdir(parents=True)
    (workers_dir / "cpu_autolabel" / "autolabel_worker.py").write_text("# cpu worker\n", encoding="utf-8")
    (workers_dir / "gpu_train" / "train_worker.py").write_text("# gpu worker\n", encoding="utf-8")
    return workers_dir


@pytest.fixture()
def kaggle_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Isolated Kaggle-mode TrainingManager + FastAPI TestClient environment."""
    model_dev = tmp_path / "1_model_development"
    model_dev.mkdir(parents=True)
    edge_dir = tmp_path / "2_edge_device"

    monkeypatch.setattr(model_registry, "MODEL_DEV_DIR", model_dev)
    monkeypatch.setattr(model_registry, "EDGE_DEVICE_DIR", edge_dir)
    monkeypatch.setattr(model_registry, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(training_module, "MODEL_DEV_DIR", model_dev)
    monkeypatch.setattr(app_module, "MODEL_DEV_DIR", model_dev)

    # Simulate Raspberry Pi 4 without PyTorch installed, with NCNN & ONNX available
    def fake_runtime_check(runtime: str) -> bool:
        return runtime in {"ncnn", "onnx"}

    monkeypatch.setattr(model_registry, "check_runtime_available", fake_runtime_check)
    monkeypatch.setattr(training_module, "check_runtime_available", fake_runtime_check)

    monkeypatch.setenv("BLINDNAV_TRAINING_BACKEND", "kaggle")
    monkeypatch.setenv("BLINDNAV_PUBLIC_URL", "https://blindnav.test.trycloudflare.com")
    monkeypatch.setenv("BLINDNAV_KAGGLE_USERNAME", "blindnav_tester")
    monkeypatch.setenv("KAGGLE_USERNAME", "blindnav_tester")
    monkeypatch.setenv("KAGGLE_KEY", "dummy_kaggle_api_key")
    monkeypatch.setenv("BLINDNAV_EXPORT_FORMAT", "ncnn")

    registry = ModelRegistry()
    activated_models: list[str] = []

    def fake_activate(model_id: str) -> dict[str, Any]:
        activated_models.append(model_id)
        return {"id": model_id, "name": model_id}

    workers_dir = _make_workers_dir(tmp_path)
    kaggle_backend = KaggleTrainingBackend(workers_dir=workers_dir)
    manager = TrainingManager(
        registry=registry,
        activate_model=fake_activate,
        kaggle_backend=kaggle_backend,
    )

    # Record polling starts without spawning sleeping background threads
    polling_calls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        manager,
        "_start_polling_thread",
        lambda slug, job_id, stage: polling_calls.append((slug, job_id, stage)),
    )
    monkeypatch.setattr(app_module, "training_manager", manager)

    client = TestClient(app_module.app)
    login_resp = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    assert login_resp.status_code == 200
    yield {
        "client": client,
        "manager": manager,
        "registry": registry,
        "model_dev": model_dev,
        "activated": activated_models,
        "polling_calls": polling_calls,
    }

    manager._executor.shutdown(wait=True)
    for timer in list(manager._review_timers.values()):
        timer.cancel()


def _create_fake_subprocess_recorder() -> tuple[list[list[str]], Any]:
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="OK", stderr="")

    return recorded_cmds, fake_run


# ------------------------------------------------------------------
# Baseline / Existing Unit Tests (Regression Coverage)
# ------------------------------------------------------------------
def test_extract_dataset_rewrites_paths_and_class_names(tmp_path: Path) -> None:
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


def test_extract_dataset_rejects_zip_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escaped.txt", "not allowed")

    with pytest.raises(ValueError, match="không an toàn"):
        _extract_dataset(archive_path, tmp_path / "expanded", ["object"])

    assert not (tmp_path / "escaped.txt").exists()


def test_parse_class_names_accepts_lines_and_commas_but_rejects_duplicates() -> None:
    assert parse_class_names("person, car\nstairs") == ["person", "car", "stairs"]
    with pytest.raises(ValueError, match="trùng nhau"):
        parse_class_names("Person\nperson")


# ------------------------------------------------------------------
# Group 1: Flow A (manual_boxes -> Direct GPU Kernel -> .onnx & _ncnn.zip)
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("artifact_format", "expected_runtime", "expected_prefix"),
    [
        ("onnx", "onnx", "onnx_dashboard_finetuned_"),
        ("ncnn", "ncnn", "ncnn_dashboard_finetuned_"),
    ],
)
def test_flow_a_manual_boxes_direct_gpu_and_artifact_completion(
    kaggle_env: dict[str, Any],
    artifact_format: str,
    expected_runtime: str,
    expected_prefix: str,
) -> None:
    client: TestClient = kaggle_env["client"]
    manager: TrainingManager = kaggle_env["manager"]
    registry: ModelRegistry = kaggle_env["registry"]
    model_dev: Path = kaggle_env["model_dev"]
    activated: list[str] = kaggle_env["activated"]
    polling_calls: list[tuple[str, str, str]] = kaggle_env["polling_calls"]

    recorded_cmds, fake_run = _create_fake_subprocess_recorder()

    with patch("backend.training.subprocess.run", side_effect=fake_run):
        resp = client.post(
            "/api/training/jobs",
            files=[("images", ("road_01.jpg", b"\xff\xd8\xff\xe0fake-jpeg-data", "image/jpeg"))],
            data={
                "model_id": "kaggle_pt_yolo26n_rod",
                "epochs": "10",
                "imgsz": "320",
                "new_classes": json.dumps(["pothole"]),
                "annotations": json.dumps([{"image": 0, "class": 0, "xywh": [0.5, 0.5, 0.25, 0.2]}]),
                "text_prompts": json.dumps([]),
            },
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job"]["id"]

        job = _wait_for_status(manager, job_id, {"kaggle_gpu_queued"})
        assert job["backend"] == "kaggle"

        # Verify CLI invocations: dataset pushed + GPU kernel pushed, NO CPU kernel pushed
        dataset_cmds = [cmd for cmd in recorded_cmds if cmd[:3] == ["kaggle", "datasets", "version"]]
        kernel_cmds = [cmd for cmd in recorded_cmds if cmd[:3] == ["kaggle", "kernels", "push"]]
        assert len(dataset_cmds) == 1
        assert len(kernel_cmds) == 1

        pushed_kernel_dir = Path(kernel_cmds[0][4])
        kernel_meta = json.loads((pushed_kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert kernel_meta["id"] == "blindnav_tester/blindnav-finetune-gpu"
        assert kernel_meta["enable_gpu"] == "true"
        assert kernel_meta["is_private"] == "true"
        assert polling_calls == [("blindnav_tester/blindnav-finetune-gpu", job_id, "gpu")]
        assert not any("cpu" in " ".join(cmd).lower() for cmd in kernel_cmds)

        # Verify job_config.json has mode="manual" and matches issued token
        staging_cfg = json.loads(
            (manager._upload_root / job_id / "kaggle_dataset_staging" / "job_config.json").read_text(
                encoding="utf-8"
            )
        )
        assert staging_cfg["mode"] == "manual"
        gpu_token = staging_cfg["job_token"]
        assert manager.verify_job_token(job_id, gpu_token)

        # Simulate GPU epoch progress callback
        cb_resp = client.post(
            f"/api/training/jobs/{job_id}/callback",
            headers={"X-Job-Token": gpu_token},
            json={
                "stage": "gpu",
                "status": "training",
                "epoch": 6,
                "epochs": 10,
                "progress": 65,
                "metrics": {"metrics/mAP50(B)": 0.87},
                "message": "Đang huấn luyện epoch 6/10",
            },
        )
        assert cb_resp.status_code == 200, cb_resp.text
        cb_job = cb_resp.json()["job"]
        assert cb_job["status"] == "training"
        assert cb_job["epoch"] == 6
        assert cb_job["progress"] == 65
        assert cb_job["metrics"]["metrics/mAP50(B)"] == pytest.approx(0.87)

        # Simulate GPU artifact upload (.onnx or best_ncnn.zip)
        expected_classes = [*ROD_CLASSES, "pothole"]
        metadata_payload = json.dumps(
            {
                "model_name": "YOLO26n · Fine-tuned · Dashboard",
                "model_family": "YOLO26n",
                "class_names": expected_classes,
                "imgsz": 320,
                "export_format": artifact_format,
                "metrics": {"metrics/mAP50(B)": 0.91},
            }
        )
        if artifact_format == "onnx":
            artifact_files = {"artifact_file": ("best.onnx", b"fake-onnx-model-bytes", "application/octet-stream")}
        else:
            ncnn_zip = _make_zip_bytes(
                {
                    "best_ncnn_model/model.ncnn.param": "7767517\n1 1\n",
                    "best_ncnn_model/model.ncnn.bin": b"\x00\x01\x02\x03ncnn-weights",
                }
            )
            artifact_files = {"artifact_file": ("best_ncnn.zip", ncnn_zip, "application/zip")}

        art_resp = client.post(
            f"/api/training/jobs/{job_id}/artifact",
            headers={"X-Job-Token": gpu_token},
            files=artifact_files,
            data={"metadata_json": metadata_payload},
        )
        assert art_resp.status_code == 200, art_resp.text
        final_job = art_resp.json()["job"]
        assert final_job["status"] == "completed"
        assert final_job["progress"] == 100
        assert final_job["activation"] == "activated"

        # Verify files extracted safely into runs/dashboard_finetuning/<job_id>/
        run_dir = model_dev / "runs" / "dashboard_finetuning" / job_id
        assert (run_dir / "training_metadata.json").is_file()
        if artifact_format == "onnx":
            assert (run_dir / "weights" / "best.onnx").is_file()
        else:
            assert (run_dir / "weights" / "best_ncnn_model" / "model.ncnn.param").is_file()
            assert (run_dir / "weights" / "best_ncnn_model" / "model.ncnn.bin").is_file()

        expected_model_id = f"{expected_prefix}{job_id}"
        assert activated == [expected_model_id]
        spec = registry.get(expected_model_id)
        assert spec is not None
        assert spec.runtime == expected_runtime
        assert spec.classes == expected_classes

        # Token must be revoked and temporary upload directory cleaned up
        assert not manager.verify_job_token(job_id, gpu_token)
        assert not (manager._upload_root / job_id).exists()
        assert manager._active_job_id is None


# ------------------------------------------------------------------
# Group 2: Flow B (text_prompts -> CPU -> awaiting_review -> Cancel & Approve)
# ------------------------------------------------------------------
def _start_flow_b_and_reach_review(
    kaggle_env: dict[str, Any],
    recorded_cmds: list[list[str]],
) -> tuple[str, str]:
    client: TestClient = kaggle_env["client"]
    manager: TrainingManager = kaggle_env["manager"]

    resp = client.post(
        "/api/training/jobs",
        files=[("images", ("street_01.jpg", b"\xff\xd8\xff\xe0street-jpeg", "image/jpeg"))],
        data={
            "model_id": "kaggle_pt_yolo26n_rod",
            "epochs": "8",
            "imgsz": "320",
            "new_classes": json.dumps(["pothole"]),
            "annotations": json.dumps([]),
            "text_prompts": json.dumps(["a pothole on asphalt road"]),
        },
    )
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job"]["id"]

    job = _wait_for_status(manager, job_id, {"kaggle_cpu_autolabel"})
    assert job["status"] == "kaggle_cpu_autolabel"

    kernel_cmds = [cmd for cmd in recorded_cmds if cmd[:3] == ["kaggle", "kernels", "push"]]
    assert len(kernel_cmds) == 1
    cpu_meta = json.loads((Path(kernel_cmds[0][4]) / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert cpu_meta["id"] == "blindnav_tester/blindnav-autolabel-cpu"
    assert cpu_meta["enable_gpu"] == "false"

    cpu_cfg = json.loads(
        (manager._upload_root / job_id / "kaggle_dataset_staging" / "job_config.json").read_text(encoding="utf-8")
    )
    cpu_token = cpu_cfg["job_token"]

    labels_zip = _make_zip_bytes(
        {
            "image_0000.txt": "25 0.500000 0.500000 0.200000 0.200000\n",
            "label_summary.json": json.dumps({"total_boxes": 1, "by_class": {"pothole": 1}}),
        }
    )
    previews_zip = _make_zip_bytes({"preview_0000.jpg": b"\xff\xd8\xff\xe0preview-jpeg"})

    al_resp = client.post(
        f"/api/training/jobs/{job_id}/autolabel_result",
        headers={"X-Job-Token": cpu_token},
        files={
            "labels_zip": ("labels_bundle.zip", labels_zip, "application/zip"),
            "previews_zip": ("previews_bundle.zip", previews_zip, "application/zip"),
        },
        data={"summary_json": json.dumps({"total_boxes": 1})},
    )
    assert al_resp.status_code == 200, al_resp.text
    assert al_resp.json()["job"]["status"] == "awaiting_review"

    # Pre-rendered preview is immediately served by Pi without OpenCV
    preview_resp = client.get(f"/api/training/jobs/{job_id}/preview/0")
    assert preview_resp.status_code == 200
    assert preview_resp.content == b"\xff\xd8\xff\xe0preview-jpeg"

    # CPU token must be revoked after Process 1 finishes
    assert not manager.verify_job_token(job_id, cpu_token)
    return job_id, cpu_token


def test_flow_b_text_prompts_cancel_cleans_up_without_gpu(kaggle_env: dict[str, Any]) -> None:
    client: TestClient = kaggle_env["client"]
    manager: TrainingManager = kaggle_env["manager"]
    polling_calls: list[tuple[str, str, str]] = kaggle_env["polling_calls"]
    recorded_cmds, fake_run = _create_fake_subprocess_recorder()

    with patch("backend.training.subprocess.run", side_effect=fake_run):
        job_id, _cpu_token = _start_flow_b_and_reach_review(kaggle_env, recorded_cmds)
        incoming_dir = Path(manager._job_contexts[job_id]["incoming_dir"])
        job_temp_dir = manager._upload_root / job_id
        assert job_temp_dir.exists()

        # User rejects auto-labels
        review_resp = client.post(f"/api/training/jobs/{job_id}/review", json={"approved": False})
        assert review_resp.status_code == 200, review_resp.text

        job = manager.get(job_id)
        assert job is not None
        assert job["status"] == "cancelled"
        assert not job_temp_dir.exists()
        assert not incoming_dir.exists()
        assert manager._active_job_id is None

        # Ensure GPU kernel was NEVER pushed
        kernel_cmds = [cmd for cmd in recorded_cmds if cmd[:3] == ["kaggle", "kernels", "push"]]
        assert len(kernel_cmds) == 1
        assert polling_calls == [("blindnav_tester/blindnav-autolabel-cpu", job_id, "cpu")]


def test_flow_b_text_prompts_approve_launches_gpu_and_completes(kaggle_env: dict[str, Any]) -> None:
    client: TestClient = kaggle_env["client"]
    manager: TrainingManager = kaggle_env["manager"]
    activated: list[str] = kaggle_env["activated"]
    polling_calls: list[tuple[str, str, str]] = kaggle_env["polling_calls"]
    recorded_cmds, fake_run = _create_fake_subprocess_recorder()

    with patch("backend.training.subprocess.run", side_effect=fake_run):
        job_id, cpu_token = _start_flow_b_and_reach_review(kaggle_env, recorded_cmds)

        # User approves auto-labels -> triggers Process 2 (GPU kernel)
        review_resp = client.post(f"/api/training/jobs/{job_id}/review", json={"approved": True})
        assert review_resp.status_code == 200, review_resp.text

        job = _wait_for_status(manager, job_id, {"kaggle_gpu_queued"})
        assert job["status"] == "kaggle_gpu_queued"

        kernel_cmds = [cmd for cmd in recorded_cmds if cmd[:3] == ["kaggle", "kernels", "push"]]
        assert len(kernel_cmds) == 2
        gpu_meta = json.loads((Path(kernel_cmds[1][4]) / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert gpu_meta["id"] == "blindnav_tester/blindnav-finetune-gpu"
        assert gpu_meta["enable_gpu"] == "true"
        assert polling_calls == [
            ("blindnav_tester/blindnav-autolabel-cpu", job_id, "cpu"),
            ("blindnav_tester/blindnav-finetune-gpu", job_id, "gpu"),
        ]

        # Verify Process 2 dataset includes reviewed labels_bundle.zip and fresh GPU token
        gpu_staging = manager._upload_root / job_id / "kaggle_dataset_staging"
        assert (gpu_staging / "labels_bundle.zip").is_file()
        gpu_cfg = json.loads((gpu_staging / "job_config.json").read_text(encoding="utf-8"))
        assert gpu_cfg["mode"] == "reviewed_autolabel"
        gpu_token = gpu_cfg["job_token"]
        assert gpu_token != cpu_token

        # Complete Process 2 via /artifact
        ncnn_zip = _make_zip_bytes(
            {
                "best_ncnn_model/model.ncnn.param": "7767517\n1 1\n",
                "best_ncnn_model/model.ncnn.bin": b"\x01\x02\x03",
            }
        )
        metadata_payload = json.dumps(
            {
                "model_family": "YOLO26n",
                "class_names": [*ROD_CLASSES, "pothole"],
                "imgsz": 320,
            }
        )
        art_resp = client.post(
            f"/api/training/jobs/{job_id}/artifact",
            headers={"X-Job-Token": gpu_token},
            files={"artifact_file": ("best_ncnn.zip", ncnn_zip, "application/zip")},
            data={"metadata_json": metadata_payload},
        )
        assert art_resp.status_code == 200, art_resp.text
        final_job = art_resp.json()["job"]
        assert final_job["status"] == "completed"
        assert final_job["activation"] == "activated"
        assert activated == [f"ncnn_dashboard_finetuned_{job_id}"]
        assert not (manager._upload_root / job_id).exists()


# ------------------------------------------------------------------
# Group 3: Security & Fault Tolerance (Token Auth 401/403 + Zip-Slip)
# ------------------------------------------------------------------
def test_webhook_endpoints_reject_missing_wrong_and_expired_tokens(kaggle_env: dict[str, Any]) -> None:
    client: TestClient = kaggle_env["client"]
    manager: TrainingManager = kaggle_env["manager"]
    _recorded_cmds, fake_run = _create_fake_subprocess_recorder()

    with patch("backend.training.subprocess.run", side_effect=fake_run):
        resp = client.post(
            "/api/training/jobs",
            files=[("images", ("img.jpg", b"\xff\xd8\xff\xe0jpeg", "image/jpeg"))],
            data={
                "model_id": "kaggle_pt_yolo26n_rod",
                "epochs": "5",
                "imgsz": "320",
                "new_classes": json.dumps(["pothole"]),
                "annotations": json.dumps([{"image": 0, "class": 0, "xywh": [0.5, 0.5, 0.2, 0.2]}]),
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job"]["id"]
        _wait_for_status(manager, job_id, {"kaggle_gpu_queued"})

        valid_token = manager._job_tokens[job_id]["token"]
        dummy_zip = _make_zip_bytes({"a.txt": "ok"})
        meta = json.dumps({"model_family": "YOLO26n", "class_names": [*ROD_CLASSES, "pothole"], "imgsz": 320})

        # 1) Missing X-Job-Token -> 401 on all 3 webhook endpoints
        assert client.post(f"/api/training/jobs/{job_id}/callback", json={"progress": 20}).status_code == 401
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/autolabel_result",
                files={
                    "labels_zip": ("labels.zip", dummy_zip, "application/zip"),
                    "previews_zip": ("previews.zip", dummy_zip, "application/zip"),
                },
            ).status_code
            == 401
        )
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/artifact",
                files={"artifact_file": ("best.onnx", b"onnx", "application/octet-stream")},
                data={"metadata_json": meta},
            ).status_code
            == 401
        )

        # 2) Wrong X-Job-Token -> 403 on all 3 webhook endpoints
        bad_headers = {"X-Job-Token": "wrong-token-value"}
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/callback",
                headers=bad_headers,
                json={"progress": 20},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/autolabel_result",
                headers=bad_headers,
                files={
                    "labels_zip": ("labels.zip", dummy_zip, "application/zip"),
                    "previews_zip": ("previews.zip", dummy_zip, "application/zip"),
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/artifact",
                headers=bad_headers,
                files={"artifact_file": ("best.onnx", b"onnx", "application/octet-stream")},
                data={"metadata_json": meta},
            ).status_code
            == 403
        )

        # 3) Expired X-Job-Token -> 403 on all 3 webhook endpoints
        manager._job_tokens[job_id]["expires_at"] = time.time() - 5.0
        expired_headers = {"X-Job-Token": valid_token}
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/callback",
                headers=expired_headers,
                json={"progress": 20},
            ).status_code
            == 403
        )
        # Re-seed expired token to verify /autolabel_result and /artifact individually
        manager._job_tokens[job_id] = {"token": valid_token, "expires_at": time.time() - 5.0, "stage": "cpu"}
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/autolabel_result",
                headers=expired_headers,
                files={
                    "labels_zip": ("labels.zip", dummy_zip, "application/zip"),
                    "previews_zip": ("previews.zip", dummy_zip, "application/zip"),
                },
            ).status_code
            == 403
        )
        manager._job_tokens[job_id] = {"token": valid_token, "expires_at": time.time() - 5.0, "stage": "gpu"}
        assert (
            client.post(
                f"/api/training/jobs/{job_id}/artifact",
                headers=expired_headers,
                files={"artifact_file": ("best.onnx", b"onnx", "application/octet-stream")},
                data={"metadata_json": meta},
            ).status_code
            == 403
        )


def test_artifact_and_autolabel_block_zip_slip_traversal(kaggle_env: dict[str, Any]) -> None:
    client: TestClient = kaggle_env["client"]
    manager: TrainingManager = kaggle_env["manager"]
    model_dev: Path = kaggle_env["model_dev"]
    _recorded_cmds, fake_run = _create_fake_subprocess_recorder()

    with patch("backend.training.subprocess.run", side_effect=fake_run):
        resp = client.post(
            "/api/training/jobs",
            files=[("images", ("img.jpg", b"\xff\xd8\xff\xe0jpeg", "image/jpeg"))],
            data={
                "model_id": "kaggle_pt_yolo26n_rod",
                "epochs": "5",
                "imgsz": "320",
                "new_classes": json.dumps(["pothole"]),
                "annotations": json.dumps([{"image": 0, "class": 0, "xywh": [0.5, 0.5, 0.2, 0.2]}]),
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job"]["id"]
        _wait_for_status(manager, job_id, {"kaggle_gpu_queued"})
        token = manager._job_tokens[job_id]["token"]

        # Malicious zip-slip payload for /artifact
        evil_artifact_zip = _make_zip_bytes(
            {
                "../../escaped_artifact.txt": "pwned",
                "best_ncnn_model/model.ncnn.param": "7767517\n",
                "best_ncnn_model/model.ncnn.bin": b"\x00",
            }
        )
        meta = json.dumps({"model_family": "YOLO26n", "class_names": [*ROD_CLASSES, "pothole"], "imgsz": 320})
        art_resp = client.post(
            f"/api/training/jobs/{job_id}/artifact",
            headers={"X-Job-Token": token},
            files={"artifact_file": ("best_ncnn.zip", evil_artifact_zip, "application/zip")},
            data={"metadata_json": meta},
        )
        assert art_resp.status_code == 400
        assert "không an toàn" in art_resp.json()["error"]
        assert not (model_dev / "runs" / "escaped_artifact.txt").exists()
        assert not (model_dev / "runs" / "dashboard_finetuning" / "escaped_artifact.txt").exists()

        # Malicious zip-slip payload for /autolabel_result
        evil_labels_zip = _make_zip_bytes({"../escaped_label.txt": "pwned"})
        safe_previews_zip = _make_zip_bytes({"preview_0000.jpg": b"\xff\xd8\xff\xe0ok"})
        al_resp = client.post(
            f"/api/training/jobs/{job_id}/autolabel_result",
            headers={"X-Job-Token": token},
            files={
                "labels_zip": ("labels_bundle.zip", evil_labels_zip, "application/zip"),
                "previews_zip": ("previews_bundle.zip", safe_previews_zip, "application/zip"),
            },
        )
        assert al_resp.status_code == 400
        assert "không an toàn" in al_resp.json()["error"]
        assert not (manager._upload_root / "escaped_label.txt").exists()


# ------------------------------------------------------------------
# Group 4: ModelRegistry without PyTorch (NCNN Priority 1 + ONNX + classes)
# ------------------------------------------------------------------
def test_registry_without_pytorch_loads_ncnn_priority_and_onnx_with_new_classes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dev = tmp_path / "1_model_development"
    run_dir = model_dev / "runs" / "dashboard_finetuning" / "job_pi4_edge"
    ncnn_dir = run_dir / "weights" / "best_ncnn_model"
    ncnn_dir.mkdir(parents=True)

    (ncnn_dir / "model.ncnn.param").write_text("7767517\n1 1\n", encoding="utf-8")
    (ncnn_dir / "model.ncnn.bin").write_bytes(b"\x01\x02\x03\x04")
    (run_dir / "weights" / "best.onnx").write_bytes(b"fake-onnx")
    (run_dir / "weights" / "best.pt").write_bytes(b"fake-pt")

    custom_classes = [*ROD_CLASSES, "pothole", "manhole"]
    (run_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "model_name": "YOLO26n · Fine-tuned · Dashboard",
                "model_family": "YOLO26n",
                "class_names": custom_classes,
                "imgsz": 320,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(model_registry, "MODEL_DEV_DIR", model_dev)
    monkeypatch.setattr(model_registry, "EDGE_DEVICE_DIR", tmp_path / "2_edge_device")
    monkeypatch.setattr(model_registry, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(
        model_registry,
        "check_runtime_available",
        lambda runtime: False if runtime == "pytorch" else runtime in {"ncnn", "onnx"},
    )

    registry = ModelRegistry()
    registry.refresh()

    ncnn_spec = registry.get("ncnn_dashboard_finetuned_job_pi4_edge")
    onnx_spec = registry.get("onnx_dashboard_finetuned_job_pi4_edge")
    pt_spec = registry.get("pt_dashboard_finetuned_job_pi4_edge")

    assert ncnn_spec is not None
    assert ncnn_spec.runtime == "ncnn"
    assert ncnn_spec.available is True
    assert ncnn_spec.dataset == f"Custom-{len(custom_classes)}"
    assert ncnn_spec.classes == custom_classes
    assert Path(ncnn_spec.param_path).name == "model.ncnn.param"
    assert Path(ncnn_spec.bin_path).name == "model.ncnn.bin"

    assert onnx_spec is not None
    assert onnx_spec.runtime == "onnx"
    assert onnx_spec.available is True
    assert onnx_spec.dataset == f"Custom-{len(custom_classes)}"
    assert onnx_spec.classes == custom_classes

    assert pt_spec is not None
    assert pt_spec.runtime == "pytorch"
    assert pt_spec.available is False

    # NCNN must be prioritized first by pick_default() and appear ahead of ONNX in list_models()
    picked = registry.pick_default()
    assert picked is not None
    assert picked.id == ncnn_spec.id

    listed_ids = [item["id"] for item in registry.list_models()]
    assert listed_ids.index(ncnn_spec.id) < listed_ids.index(onnx_spec.id)
    assert listed_ids.index(onnx_spec.id) < listed_ids.index(pt_spec.id)
