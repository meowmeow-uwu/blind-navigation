from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from backend.finetuning import FineTuningError, FineTuningService
import backend.model_registry as model_registry


def encoded_image(fmt: str = "PNG") -> str:
    output = io.BytesIO()
    Image.new("RGB", (48, 32), (20, 120, 60)).save(output, format=fmt)
    return base64.b64encode(output.getvalue()).decode("ascii")


class FineTuningServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = FineTuningService(Path(self.temp.name), pin="2468")

    def tearDown(self):
        self.temp.cleanup()

    def add(self, filename: str, status: str = "pending", negative: bool = False):
        sample = self.service.add_image(filename, encoded_image())
        annotation = [{"class_id": 0, "x1": .1, "y1": .2, "x2": .8, "y2": .9}] if not negative else []
        return self.service.update_sample(sample["id"], annotation, status, negative)

    def test_upload_formats_and_rejects_invalid_or_oversized(self):
        for fmt in ("JPEG", "PNG", "WEBP"):
            result = self.service.add_image(f"object.{fmt.lower()}", encoded_image(fmt))
            self.assertEqual(result["width"], 48)
            self.assertEqual(result["height"], 32)
            self.assertTrue(self.service.image_path(result["id"]).is_file())
        with self.assertRaises(FineTuningError):
            self.service.add_image("bad.png", "not-valid-base64!")
        huge = base64.b64encode(b"x" * (12 * 1024 * 1024 + 1)).decode("ascii")
        with self.assertRaisesRegex(FineTuningError, "12 MB"):
            self.service.add_image("large.png", huge)

    def test_heic_upload_when_optional_codec_is_installed(self):
        try:
            import pillow_heif
        except ImportError:
            self.skipTest("pillow-heif is not installed in this interpreter")
        pillow_heif.register_heif_opener()
        output = io.BytesIO()
        Image.new("RGB", (48, 32), (10, 20, 30)).save(output, format="HEIF")
        sample = self.service.add_image("phone.heic", base64.b64encode(output.getvalue()).decode("ascii"))
        self.assertEqual(sample["width"], 48)
        self.assertEqual(self.service.image_path(sample["id"]).suffix, ".jpg")

    def test_class_ids_append_and_annotations_background_rules(self):
        self.assertEqual(len(self.service.list_classes()), 25)
        created = self.service.add_class("wet_floor", "Sàn ướt")
        self.assertEqual(created["id"], 25)
        self.assertEqual(created["danger"], .5)
        self.assertEqual(self.service.list_classes()[3]["name"], "Person")
        sample = self.service.add_image("wall.png", encoded_image())
        with self.assertRaisesRegex(FineTuningError, "ảnh nền"):
            self.service.update_sample(sample["id"], [], "approved", False)
        approved = self.service.update_sample(sample["id"], [], "approved", True)
        self.assertTrue(approved["is_negative"])
        self.assertEqual(approved["status"], "approved")
        with self.assertRaises(FineTuningError):
            self.service.update_sample(sample["id"], [{"class_id": 0, "x1": 0, "y1": 0, "x2": 1, "y2": 1}], "approved", True)

    def test_approved_samples_are_replayed_in_seeded_dataset(self):
        first = self.add("box-1.png", "approved")
        self.add("background.png", "approved", True)
        classes = self.service.add_class("new_obstacle", "Vật cản mới")
        third = self.service.add_image("box-2.png", encoded_image())
        self.service.update_sample(third["id"], [{"class_id": classes["id"], "x1": .25, "y1": .1, "x2": .6, "y2": .7}], "approved", False)

        data_yaml, train, val, info = self.service._make_dataset("unit-job")
        self.assertEqual(len(train) + len(val), 3)
        self.assertTrue(data_yaml.is_file())
        self.assertIn("25: \"new_obstacle\"", data_yaml.read_text(encoding="utf-8"))
        self.assertEqual(info["counts"][0], 1)
        self.assertEqual(info["counts"][25], 1)
        self.assertIn(first["id"], {row["id"] for row in train + val})
        labels = list((Path(self.temp.name) / "runs" / "unit-job" / "dataset" / "labels").rglob("*.txt"))
        self.assertEqual(len(labels), 3)

    def test_only_one_training_job_can_run(self):
        self.add("box.png", "approved")
        self.add("background.png", "approved", True)
        release = threading.Event()

        def hold_job(job_id):
            release.wait(4)
            self.service._update_job(job_id, status="failed", phase="failed", progress=100, message="test complete")

        self.service._run_training = hold_job
        first = self.service.start_training(epochs=1)
        with self.assertRaisesRegex(FineTuningError, "một lượt train"):
            self.service.start_training(epochs=1)
        release.set()
        self.service._job_thread.join(5)
        self.assertEqual(self.service.current_job()["id"], first["id"])

    def test_training_errors_are_saved_for_the_dashboard(self):
        self.add("box.png", "approved")
        self.add("background.png", "approved", True)

        def fail_preparing(_job_id):
            raise FineTuningError("synthetic preparation error")

        self.service._make_dataset = fail_preparing
        job = self.service.start_training(epochs=1)
        self.service._job_thread.join(5)
        current = self.service.current_job()
        self.assertEqual(current["id"], job["id"])
        self.assertEqual(current["status"], "failed")
        self.assertIn("synthetic preparation error", current["error"])


class RegistryMetadataTests(unittest.TestCase):
    def test_custom_onnx_and_ncnn_load_sidecar_class_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            version = root_path / "models" / "yolo_test"
            ncnn = version / "ncnn"
            ncnn.mkdir(parents=True)
            (version / "model.onnx").write_bytes(b"onnx-placeholder")
            (ncnn / "model.ncnn.param").write_text("param")
            (ncnn / "model.ncnn.bin").write_bytes(b"bin")
            metadata = {"id": "yolo_test", "name": "Test model", "imgsz": 320,
                        "names": ["bike", "wet_floor"], "display_names": ["Xe đạp", "Sàn ướt"],
                        "danger_weights": {"Xe đạp": .8, "Sàn ướt": .5}}
            (version / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            with patch.object(model_registry, "FINETUNING_DATA_DIR", root_path):
                registry = model_registry.ModelRegistry()
            onnx = registry.get("finetune_yolo_test_onnx_fp32_320")
            ncnn_model = registry.get("finetune_yolo_test_ncnn_fp32_320")
            self.assertEqual(onnx.classes, ["Xe đạp", "Sàn ướt"])
            self.assertEqual(onnx.danger_weights["sàn ướt"], .5)
            self.assertEqual(ncnn_model.num_classes, 2)
            self.assertFalse(onnx.recommended)


if __name__ == "__main__":
    unittest.main()
