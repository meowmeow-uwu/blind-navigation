import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.training import _build_auto_labeled_dataset, parse_new_annotations


class Values:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class AnnotationTests(unittest.TestCase):
    def test_validation(self):
        boxes = [{"image": 0, "class": 0, "xywh": [0.5, 0.5, 0.2, 0.2]}]
        self.assertEqual(parse_new_annotations('["step"]', json.dumps(boxes), ["person"], 1),
                         (["step"], boxes))
        for names, annotations in [('["PERSON"]', "[]"), ('["step"]', "[]"),
                                   ('["step"]', '[{"image":1,"class":0,"xywh":[0.5,0.5,0.2,0.2]}]'),
                                   ('["step"]', '[{"image":0,"class":0,"xywh":[0.1,0.1,0.8,0.8]}]')]:
            with self.assertRaises(ValueError):
                parse_new_annotations(names, annotations, ["person"], 1)

    def test_dataset_keeps_old_ids_and_appends_new_ids(self):
        class Boxes:
            xywhn = Values([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2]])
            cls = Values([0, 0])

            def __len__(self):
                return 2

        model = SimpleNamespace(predict=lambda **kwargs: [SimpleNamespace(boxes=Boxes())])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "source.jpg"
            image.write_bytes(b"test")
            yaml_path, count = _build_auto_labeled_dataset(
                [image], root / "dataset", model, ["person", "step"], 320, 1,
                [{"image": 0, "class": 0, "xywh": [0.5, 0.5, 0.2, 0.2]}],
            )
            rows = (yaml_path.parent / "labels/train/image_0000.txt").read_text().splitlines()
            self.assertEqual(count, 2)
            self.assertEqual([row.split()[0] for row in rows], ["0", "1"])


if __name__ == "__main__":
    unittest.main()
