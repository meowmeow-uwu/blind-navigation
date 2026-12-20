"""Local dataset, review, and YOLO fine-tuning workflow for the dashboard."""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import logging
import os
import random
import re
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import EDGE_DEVICE_DIR, FINETUNING_DATA_DIR, ROD_CLASSES

logger = logging.getLogger("blindnav.finetuning")
MAX_IMAGE_BYTES = 12 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "HEIF", "HEIC"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    if not result or not result[0].isalpha():
        raise ValueError("Tên lớp phải bắt đầu bằng chữ cái và có ký tự a-z, 0-9 hoặc khoảng trắng.")
    return result[:48]


class FineTuningError(ValueError):
    pass


class FineTuningService:
    """SQLite-backed reviewed samples and a single background Ultralytics job."""

    def __init__(self, data_dir: Path | None = None, pin: str | None = None):
        self.data_dir = Path(data_dir or FINETUNING_DATA_DIR).resolve()
        self.images_dir = self.data_dir / "images"
        self.models_dir = self.data_dir / "models"
        self.runs_dir = self.data_dir / "runs"
        self.db_path = self.data_dir / "finetuning.sqlite3"
        self.pin = pin if pin is not None else os.getenv("BLINDNAV_ADMIN_PIN", "")
        self._lock = threading.RLock()
        self._job_thread: threading.Thread | None = None
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        with self._connect() as db:
            db.execute("UPDATE jobs SET status='failed',phase='failed',progress=100,message='Dashboard đã khởi động lại; job cũ bị dừng.',error='Dashboard restarted',updated_at=? WHERE status='running'", (_utc_now(),))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _init_db(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS classes (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL, danger REAL NOT NULL DEFAULT 0.50,
                    builtin INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS samples (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, image_path TEXT NOT NULL,
                    width INTEGER NOT NULL, height INTEGER NOT NULL,
                    annotations TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'pending',
                    is_negative INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, status TEXT NOT NULL, phase TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0, epoch INTEGER NOT NULL DEFAULT 0,
                    epochs INTEGER NOT NULL DEFAULT 50, metrics TEXT NOT NULL DEFAULT '{}',
                    message TEXT NOT NULL DEFAULT '', version_id TEXT, error TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS versions (
                    id TEXT PRIMARY KEY, job_id TEXT NOT NULL, path TEXT NOT NULL,
                    metadata TEXT NOT NULL, created_at TEXT NOT NULL
                );
            """)
            existing = db.execute("SELECT COUNT(*) FROM classes").fetchone()[0]
            if existing == 0:
                db.executemany(
                    "INSERT INTO classes(id,name,display_name,danger,builtin,created_at) VALUES(?,?,?,?,1,?)",
                    [(i, name, name, self._default_danger(name), _utc_now()) for i, name in enumerate(ROD_CLASSES)],
                )

    @staticmethod
    def _default_danger(name: str) -> float:
        values = {
            "stairs": .95, "car": .95, "bus": .95, "truck": .95,
            "motorcycle": .90, "bike": .80, "person": .75, "manhole": .88,
            "traffic cone": .65, "dog": .70, "default": .50,
        }
        return float(values.get(name.lower(), values["default"]))

    def verify_pin(self, provided: str) -> None:
        if not self.pin:
            raise FineTuningError("Fine-tuning chưa được bật: hãy cấu hình biến môi trường BLINDNAV_ADMIN_PIN rồi khởi động lại dashboard.")
        if not hmac.compare_digest(str(provided or ""), self.pin):
            raise FineTuningError("PIN quản trị không đúng.")

    def list_classes(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM classes ORDER BY id")]

    def add_class(self, name: str, display_name: str, danger: float = .50) -> dict[str, Any]:
        try:
            canonical = _slug(name)
        except ValueError as exc:
            raise FineTuningError(str(exc)) from exc
        display = (display_name or "").strip()
        if not display or len(display) > 80:
            raise FineTuningError("Tên hiển thị cần có từ 1 đến 80 ký tự.")
        if not 0 <= float(danger) <= 1:
            raise FineTuningError("Mức nguy hiểm phải nằm trong khoảng 0–1.")
        with self._connect() as db:
            try:
                next_id = db.execute("SELECT COALESCE(MAX(id),-1)+1 FROM classes").fetchone()[0]
                db.execute("INSERT INTO classes VALUES(?,?,?,?,0,?)", (next_id, canonical, display, float(danger), _utc_now()))
            except sqlite3.IntegrityError as exc:
                raise FineTuningError("Tên lớp đã tồn tại.") from exc
            row = db.execute("SELECT * FROM classes WHERE id=?", (next_id,)).fetchone()
        return dict(row)

    def _decode_image(self, encoded: str):
        if "," in encoded and encoded[:80].lower().startswith("data:"):
            encoded = encoded.split(",", 1)[1]
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise FineTuningError("Dữ liệu ảnh không hợp lệ.") from exc
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise FineTuningError("Ảnh phải có dung lượng tối đa 12 MB.")
        try:
            from PIL import Image, ImageOps
            try:
                import pillow_heif
                pillow_heif.register_heif_opener()
            except ImportError:
                pass
            import io
            with Image.open(io.BytesIO(raw)) as source:
                fmt = (source.format or "").upper()
                if fmt not in ALLOWED_IMAGE_FORMATS:
                    raise FineTuningError("Chỉ hỗ trợ JPEG, PNG, WebP và HEIC.")
                source = ImageOps.exif_transpose(source)
                if source.width > 8192 or source.height > 8192 or source.width * source.height > 40_000_000:
                    raise FineTuningError("Kích thước ảnh vượt giới hạn 8192 px hoặc 40 MP.")
                image = source.convert("RGB")
                width, height = image.size
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=92, optimize=True)
                return out.getvalue(), width, height
        except FineTuningError:
            raise
        except Exception as exc:
            raise FineTuningError("Không đọc được ảnh. Với HEIC hãy cài pillow-heif.") from exc

    def add_image(self, filename: str, encoded: str) -> dict[str, Any]:
        raw, width, height = self._decode_image(encoded)
        sample_id = uuid.uuid4().hex
        target = self.images_dir / f"{sample_id}.jpg"
        target.write_bytes(raw)
        now = _utc_now()
        safe_name = Path(filename or "image.jpg").name[:180]
        with self._connect() as db:
            db.execute("INSERT INTO samples(id,filename,image_path,width,height,annotations,status,is_negative,created_at,updated_at) VALUES(?,?,?,?,?,'[]','pending',0,?,?)",
                       (sample_id, safe_name, str(target), width, height, now, now))
        return self.get_sample(sample_id)

    def get_sample(self, sample_id: str) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM samples WHERE id=?", (sample_id,)).fetchone()
        if row is None:
            raise FineTuningError("Không tìm thấy ảnh.")
        item = dict(row)
        item["annotations"] = json.loads(item["annotations"])
        item["image_url"] = f"/api/finetuning/samples/{sample_id}/image"
        item.pop("image_path", None)
        return item

    def list_samples(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM samples ORDER BY created_at DESC")]
        return [self.get_sample(sample_id) for sample_id in ids]

    def image_path(self, sample_id: str) -> Path:
        with self._connect() as db:
            row = db.execute("SELECT image_path FROM samples WHERE id=?", (sample_id,)).fetchone()
        if row is None:
            raise FineTuningError("Không tìm thấy ảnh.")
        path = Path(row[0]).resolve()
        if self.images_dir not in path.parents or not path.is_file():
            raise FineTuningError("Tệp ảnh không tồn tại.")
        return path

    def update_sample(self, sample_id: str, annotations: list[dict[str, Any]], status: str, is_negative: bool) -> dict[str, Any]:
        if status not in {"pending", "approved", "rejected"}:
            raise FineTuningError("Trạng thái ảnh không hợp lệ.")
        classes = {item["id"] for item in self.list_classes()}
        clean = []
        for box in annotations:
            try:
                cid = int(box["class_id"])
                coords = [float(box[k]) for k in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError, ValueError) as exc:
                raise FineTuningError("Hộp nhãn bị sai định dạng.") from exc
            x1, y1, x2, y2 = coords
            if cid not in classes or any(not math.isfinite(v) or v < 0 or v > 1 for v in coords) or x2 <= x1 or y2 <= y1:
                raise FineTuningError("Hộp nhãn nằm ngoài ảnh hoặc dùng lớp không tồn tại.")
            clean.append({"class_id": cid, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if is_negative and clean:
            raise FineTuningError("Ảnh nền không được chứa bounding box.")
        if status == "approved" and not clean and not is_negative:
            raise FineTuningError("Ảnh không có hộp phải được xác nhận là ảnh nền.")
        with self._connect() as db:
            cur = db.execute("UPDATE samples SET annotations=?,status=?,is_negative=?,updated_at=? WHERE id=?",
                             (json.dumps(clean), status, int(is_negative), _utc_now(), sample_id))
            if not cur.rowcount:
                raise FineTuningError("Không tìm thấy ảnh.")
        return self.get_sample(sample_id)

    def delete_sample(self, sample_id: str) -> None:
        path = self.image_path(sample_id)
        with self._connect() as db:
            db.execute("DELETE FROM samples WHERE id=?", (sample_id,))
        path.unlink(missing_ok=True)

    def list_versions(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM versions ORDER BY created_at DESC").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item["metadata"])
            result.append(item)
        return result

    def current_job(self) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 1").fetchone()
        return self._job_dict(row) if row else None

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (max(1, min(500, int(limit))),)).fetchall()
        return [self._job_dict(row) for row in rows]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._job_dict(row) if row else None

    @staticmethod
    def _job_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["metrics"] = json.loads(item["metrics"])
        return item

    def start_training(self, epochs: int = 50) -> dict[str, Any]:
        if not 1 <= int(epochs) <= 300:
            raise FineTuningError("Số epoch phải nằm trong khoảng 1–300.")
        with self._lock, self._connect() as db:
            row = db.execute("SELECT id FROM jobs WHERE status='running' LIMIT 1").fetchone()
            if row or (self._job_thread and self._job_thread.is_alive()):
                raise FineTuningError("Đang có một lượt train chạy. Hãy đợi lượt đó hoàn tất.")
            approved = db.execute("SELECT COUNT(*) FROM samples WHERE status='approved'").fetchone()[0]
            if approved < 2:
                raise FineTuningError("Cần duyệt tối thiểu 2 ảnh (có hộp hoặc xác nhận ảnh nền) trước khi train.")
            box_count = db.execute("SELECT COUNT(*) FROM samples s, json_each(s.annotations) WHERE s.status='approved'").fetchone()[0]
            if box_count < 1:
                raise FineTuningError("Tập train cần ít nhất một bounding box. Có thể thêm ảnh hộp vật cản và giữ ảnh nền để dạy background.")
            job_id = uuid.uuid4().hex[:12]
            now = _utc_now()
            db.execute("INSERT INTO jobs(id,status,phase,progress,epoch,epochs,metrics,message,created_at,updated_at) VALUES(?,'running','preparing',0,0,?,'{}','Đang chuẩn bị dữ liệu YOLO.',?,?)",
                       (job_id, int(epochs), now, now))
            job = self._job_dict(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
            self._job_thread = threading.Thread(target=self._run_training, args=(job_id,), daemon=True, name=f"yolo-finetune-{job_id}")
            self._job_thread.start()
            return job

    def _update_job(self, job_id: str, **patch: Any) -> None:
        patch["updated_at"] = _utc_now()
        fields = ",".join(f"{key}=?" for key in patch)
        values = [json.dumps(v) if key == "metrics" else v for key, v in patch.items()]
        with self._connect() as db:
            db.execute(f"UPDATE jobs SET {fields} WHERE id=?", (*values, job_id))

    def _make_dataset(self, job_id: str) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        classes = self.list_classes()
        with self._connect() as db:
            rows = [dict(row) for row in db.execute("SELECT * FROM samples WHERE status='approved' ORDER BY id")]
        if len(rows) < 2:
            raise FineTuningError("Cần ít nhất hai ảnh đã duyệt để tạo tập train/validation.")
        random.Random(42).shuffle(rows)
        val_count = max(1, round(len(rows) * .20))
        val_rows, train_rows = rows[:val_count], rows[val_count:]
        if not train_rows:
            train_rows, val_rows = rows[:1], rows[1:]
        counts = {item["id"]: 0 for item in classes}
        val_counts = {item["id"]: 0 for item in classes}
        train_counts = {item["id"]: 0 for item in classes}
        val_ids = {row["id"] for row in val_rows}
        for row in rows:
            for box in json.loads(row["annotations"]):
                cid = int(box["class_id"])
                counts[cid] += 1
                (val_counts if row["id"] in val_ids else train_counts)[cid] += 1
        warnings = [f"Lớp '{item['display_name']}' chỉ có {counts[item['id']]} hộp đã duyệt." for item in classes if counts[item["id"]] == 1]
        warnings.extend(f"Lớp '{item['display_name']}' không có hộp trong validation." for item in classes if counts[item["id"]] and not val_counts[item["id"]])
        if any(counts.values()) and any(value == 0 for value in counts.values()):
            warnings.append("Một số lớp chưa có hộp; model có thể chưa học hoặc quên các lớp này.")
        dataset = self.runs_dir / job_id / "dataset"
        for split, split_rows in (("train", train_rows), ("val", val_rows)):
            image_dir = dataset / "images" / split
            label_dir = dataset / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for row in split_rows:
                source = Path(row["image_path"])
                shutil.copy2(source, image_dir / f"{row['id']}.jpg")
                labels = []
                for box in json.loads(row["annotations"]):
                    x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
                    labels.append(f"{int(box['class_id'])} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
                (label_dir / f"{row['id']}.txt").write_text("\n".join(labels), encoding="utf-8")
        yaml_path = dataset / "data.yaml"
        yaml_path.write_text(
            "path: " + json.dumps(str(dataset.resolve())) + "\n"
            "train: images/train\nval: images/val\n"
            "names:\n" + "\n".join(f"  {item['id']}: {json.dumps(item['name'], ensure_ascii=False)}" for item in classes) + "\n",
            encoding="utf-8",
        )
        return yaml_path, train_rows, val_rows, {"classes": classes, "warnings": warnings, "counts": counts,
                                                  "train_counts": train_counts, "validation_counts": val_counts}

    def _run_training(self, job_id: str) -> None:
        started = time.monotonic()
        run_dir = self.runs_dir / job_id
        try:
            data_yaml, train_rows, val_rows, class_info = self._make_dataset(job_id)
            self._update_job(job_id, phase="training", progress=2, message=f"Train {len(train_rows)} ảnh, validation {len(val_rows)} ảnh.")
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise FineTuningError("Máy host chưa cài ultralytics và PyTorch. Cài requirements của dashboard trên PC/GPU rồi thử lại.") from exc
            base = EDGE_DEVICE_DIR / "modules" / "vision_local" / "models" / "yolov8n.pt"
            configured_checkpoint = os.getenv("BLINDNAV_FINETUNE_CHECKPOINT", "").strip()
            if configured_checkpoint:
                base = Path(configured_checkpoint).expanduser().resolve()
                if not base.is_file():
                    raise FineTuningError(f"Checkpoint fine-tuning không tồn tại: {base}")
            checkpoint = str(base) if base.is_file() else "yolov8n.pt"
            model = YOLO(checkpoint)
            with self._connect() as db:
                epochs = int(db.execute("SELECT epochs FROM jobs WHERE id=?", (job_id,)).fetchone()[0])

            def on_epoch(trainer):
                epoch = max(1, int(getattr(trainer, "epoch", 0)))
                total = int(getattr(trainer, "epochs", epochs))
                epoch = min(total, epoch)
                metrics = {}
                for key, value in (getattr(trainer, "metrics", {}) or {}).items():
                    try:
                        metrics[str(key)] = round(float(value), 6)
                    except (TypeError, ValueError):
                        continue
                with self._connect() as db:
                    row = db.execute("SELECT metrics FROM jobs WHERE id=?", (job_id,)).fetchone()
                prior = json.loads(row[0]) if row else {}
                history = list(prior.get("history", [])) if isinstance(prior, dict) else []
                history.append({"epoch": epoch, "metrics": metrics})
                self._update_job(job_id, phase="training", epoch=epoch, epochs=total,
                                 progress=min(93, 3 + 88 * epoch / max(1, total)),
                                 metrics={"latest": metrics, "history": history},
                                 message=f"Đang train epoch {epoch}/{total}.")

            model.add_callback("on_fit_epoch_end", on_epoch)
            results = model.train(data=str(data_yaml), imgsz=320, epochs=epochs, patience=10,
                                  batch=-1, seed=42, workers=0, project=str(run_dir / "ultralytics"),
                                  name="train", exist_ok=True, plots=False, verbose=False)
            best = Path(getattr(model.trainer, "best", ""))
            if not best.is_file():
                best = Path(getattr(model.trainer, "last", ""))
            if not best.is_file():
                raise FineTuningError("YOLO kết thúc nhưng không tìm được checkpoint best.pt hoặc last.pt.")
            version_id = f"yolo_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{job_id[:5]}"
            version_dir = self.models_dir / version_id
            version_dir.mkdir(parents=True)
            shutil.copy2(best, version_dir / "model.pt")
            self._update_job(job_id, phase="exporting", progress=94, message="Đang export ONNX FP32 và NCNN FP32.")
            exported_onnx = Path(YOLO(str(best)).export(format="onnx", imgsz=320, batch=1, dynamic=False,
                                                        simplify=True, opset=12, half=False, device="cpu"))
            shutil.copy2(exported_onnx, version_dir / "model.onnx")
            try:
                ncnn_source = Path(YOLO(str(best)).export(format="ncnn", imgsz=320, half=False, device="cpu"))
                ncnn_dir = version_dir / "ncnn"
                shutil.copytree(ncnn_source, ncnn_dir)
            except Exception as exc:
                logger.exception("NCNN export failed for %s", version_id)
                raise FineTuningError(f"Export ONNX thành công nhưng NCNN thất bại: {exc}") from exc
            classes = class_info["classes"]
            metadata = {
                "id": version_id, "name": f"BlindNav fine-tune {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                "job_id": job_id, "created_at": _utc_now(), "imgsz": 320,
                "num_classes": len(classes), "names": [item["name"] for item in classes],
                "display_names": [item["display_name"] for item in classes],
                "danger_weights": {item["display_name"]: item["danger"] for item in classes},
                "class_metadata": classes, "epochs": epochs,
                "samples": {"train": len(train_rows), "validation": len(val_rows)},
                "class_counts": class_info["counts"], "warnings": class_info["warnings"],
                "metrics": dict(getattr(results, "results_dict", {}) or {}),
                "duration_seconds": round(time.monotonic() - started, 1),
                "base_checkpoint": str(base) if base.is_file() else "yolov8n.pt",
            }
            metadata_path = version_dir / "metadata.json"
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            with self._connect() as db:
                db.execute("INSERT INTO versions VALUES(?,?,?,?,?)", (version_id, job_id, str(version_dir), json.dumps(metadata, ensure_ascii=False), _utc_now()))
            self._update_job(job_id, status="completed", phase="complete", progress=100,
                             version_id=version_id, message="Train và export đã hoàn tất. Model chờ người dùng chọn trong Cài đặt.")
        except Exception as exc:
            logger.exception("Fine-tuning job %s failed", job_id)
            self._update_job(job_id, status="failed", phase="failed", progress=100,
                             error=str(exc), message=f"Lượt train thất bại: {exc}")


def model_metadata(path: Path) -> dict[str, Any] | None:
    """Load a sidecar metadata.json adjacent to an exported custom model."""
    candidate = path / "metadata.json" if path.is_dir() else path.parent / "metadata.json"
    if not candidate.is_file():
        return None
    try:
        return json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
