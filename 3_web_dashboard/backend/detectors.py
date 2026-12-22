"""
detectors.py - Bộ suy luận hợp nhất (ONNX FP32/INT8 + NCNN ROD/COCO-DFL + Fallback)
===================================================================================
Hỗ trợ đầy đủ mọi định dạng output thực tế trong repo:
- ONNX [1, 29, N]  -> ROD-25 chuẩn [cx, cy, w, h, cls0..cls24]
- ONNX [1, 84, N]  -> COCO-80 chuẩn [cx, cy, w, h, cls0..cls79]
- ONNX [1, 300, 6] -> YOLO26n end-to-end NMS-free [x1, y1, x2, y2, conf, cls_id]
- NCNN in0/out0   -> ROD-25 [29, N] hoặc [300, 6]
- NCNN images/out  -> COCO-80 DFL [N, 144] (từ 2_edge_device)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import COCO_CLASSES, ROD_CLASSES
from .exceptions import InferenceError, ModelLoadError
from .model_registry import ModelSpec

logger = logging.getLogger("blindnav.detectors")


def letterbox(
    img: np.ndarray,
    target_size: int = 320,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = img.shape[:2]
    r = min(target_size / float(h), target_size / float(w))
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw = (target_size - new_w) / 2.0
    dh = (target_size - new_h) / 2.0
    if (w, h) != (new_w, new_h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (dw, dh)


def _resolve_class_conf(class_name: str, default_conf: float, per_class_conf: Optional[Dict[str, float]]) -> float:
    if not per_class_conf:
        return float(default_conf)
    return float(per_class_conf.get(str(class_name).strip().lower(), default_conf))


def _class_aware_nms(
    boxes: List[List[float]],
    scores: List[float],
    class_ids: List[int],
    score_thresh: float,
    nms_thresh: float,
) -> List[int]:
    """
    Class-aware NMS (NMSBoxesBatched, with per-class NMSBoxes fallback):
    Prevents overlapping objects of different classes (e.g., person in front of car/chair)
    from suppressing each other.
    """
    if not boxes:
        return []
    if hasattr(cv2.dnn, "NMSBoxesBatched"):
        idxs = cv2.dnn.NMSBoxesBatched(
            boxes,
            scores,
            [int(c) for c in class_ids],
            float(score_thresh),
            float(nms_thresh),
        )
        return np.array(idxs).flatten().tolist() if len(idxs) > 0 else []

    kept: List[int] = []
    unique_cls = sorted({int(c) for c in class_ids})
    for cid in unique_cls:
        sub_idx = [i for i, c in enumerate(class_ids) if int(c) == cid]
        sub_boxes = [boxes[i] for i in sub_idx]
        sub_scores = [scores[i] for i in sub_idx]
        res = cv2.dnn.NMSBoxes(sub_boxes, sub_scores, float(score_thresh), float(nms_thresh))
        if len(res) > 0:
            for r in np.array(res).flatten():
                kept.append(sub_idx[int(r)])
    kept.sort(key=lambda i: scores[i], reverse=True)
    return kept


def _effective_conf_floor(default_conf: float, per_class_conf: Optional[Dict[str, float]]) -> float:
    if not per_class_conf:
        return float(default_conf)
    vals = [float(v) for v in per_class_conf.values() if v is not None]
    if not vals:
        return float(default_conf)
    return max(0.05, min(float(default_conf), min(vals)))


def _decode_standard_yolo(
    preds: np.ndarray,
    classes: List[str],
    img_w: int,
    img_h: int,
    ratio: float,
    pad: Tuple[float, float],
    conf_thresh: float,
    nms_thresh: float,
    scale_directly: bool = False,
    target_size: int = 320,
    per_class_conf: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    arr = np.squeeze(np.asarray(preds, dtype=np.float32))
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise InferenceError(f"Unsupported YOLO output shape: {arr.shape}")

    floor_conf = _effective_conf_floor(conf_thresh, per_class_conf)

    # End-to-end NMS-free output: [300, 6] => [x1, y1, x2, y2, conf, cls_id]
    if arr.shape[1] == 6 or (arr.shape[0] == 6 and arr.shape[1] > 6):
        rows = arr.T if (arr.shape[0] == 6 and arr.shape[1] > 6) else arr
        results: List[Dict[str, Any]] = []
        dw, dh = pad
        for x1, y1, x2, y2, conf, cls_val in rows:
            if not np.isfinite([x1, y1, x2, y2, conf, cls_val]).all():
                continue
            c = float(conf)
            if c < floor_conf:
                continue
            cid = int(round(float(cls_val)))
            cname = classes[cid] if 0 <= cid < len(classes) else f"class_{cid}"
            if c < _resolve_class_conf(cname, conf_thresh, per_class_conf):
                continue
            if scale_directly:
                sx = img_w / float(target_size)
                sy = img_h / float(target_size)
                bx1, by1, bx2, by2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
            else:
                bx1 = (x1 - dw) / ratio
                by1 = (y1 - dh) / ratio
                bx2 = (x2 - dw) / ratio
                by2 = (y2 - dh) / ratio
            bx1 = int(np.clip(round(bx1), 0, img_w))
            by1 = int(np.clip(round(by1), 0, img_h))
            bx2 = int(np.clip(round(bx2), 0, img_w))
            by2 = int(np.clip(round(by2), 0, img_h))
            if bx2 <= bx1 or by2 <= by1:
                continue
            results.append({
                "class_id": cid,
                "class_name": cname,
                "confidence": c,
                "bbox": [bx1, by1, bx2, by2],
            })
        return results

    # Standard [4 + num_classes, N] -> transpose to [N, 4 + num_classes]
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T

    raw_boxes = arr[:, :4]
    scores_mat = arr[:, 4:]
    if scores_mat.shape[1] == 0:
        return []

    max_scores = np.max(scores_mat, axis=1)
    class_ids = np.argmax(scores_mat, axis=1)

    mask = max_scores >= floor_conf
    if not np.any(mask):
        return []

    # Infer class palette if model output dim disagrees with metadata
    num_out_cls = scores_mat.shape[1]
    palette = classes
    if num_out_cls == 80 and len(classes) != 80:
        palette = COCO_CLASSES
    elif num_out_cls == 25 and len(classes) != 25:
        palette = ROD_CLASSES

    fb = raw_boxes[mask]
    fs = max_scores[mask]
    fc = class_ids[mask]

    if per_class_conf:
        keep_mask = np.array(
            [
                float(fs[i]) >= _resolve_class_conf(
                    palette[int(fc[i])] if 0 <= int(fc[i]) < len(palette) else f"class_{int(fc[i])}",
                    conf_thresh,
                    per_class_conf,
                )
                for i in range(len(fs))
            ],
            dtype=bool,
        )
        if not np.any(keep_mask):
            return []
        fb = fb[keep_mask]
        fs = fs[keep_mask]
        fc = fc[keep_mask]

    x1 = fb[:, 0] - fb[:, 2] / 2.0
    y1 = fb[:, 1] - fb[:, 3] / 2.0
    x2 = fb[:, 0] + fb[:, 2] / 2.0
    y2 = fb[:, 1] + fb[:, 3] / 2.0

    dw, dh = pad
    if scale_directly:
        sx = img_w / float(target_size)
        sy = img_h / float(target_size)
        x1, x2 = x1 * sx, x2 * sx
        y1, y2 = y1 * sy, y2 * sy
    else:
        x1 = (x1 - dw) / ratio
        y1 = (y1 - dh) / ratio
        x2 = (x2 - dw) / ratio
        y2 = (y2 - dh) / ratio

    x1 = np.clip(x1, 0, img_w)
    y1 = np.clip(y1, 0, img_h)
    x2 = np.clip(x2, 0, img_w)
    y2 = np.clip(y2, 0, img_h)

    nms_boxes = np.column_stack([x1, y1, x2 - x1, y2 - y1]).tolist()
    indices = _class_aware_nms(
        nms_boxes,
        fs.tolist(),
        [int(c) for c in fc],
        float(floor_conf),
        float(nms_thresh),
    )
    if len(indices) == 0:
        return []

    results = []
    for idx in indices:
        bx1, by1, bx2, by2 = int(round(x1[idx])), int(round(y1[idx])), int(round(x2[idx])), int(round(y2[idx]))
        if bx2 <= bx1 or by2 <= by1:
            continue
        cid = int(fc[idx])
        cname = palette[cid] if 0 <= cid < len(palette) else f"class_{cid}"
        results.append({
            "class_id": cid,
            "class_name": cname,
            "confidence": float(fs[idx]),
            "bbox": [bx1, by1, bx2, by2],
        })
    return results


class BaseEdgeDetector:
    def __init__(
        self,
        spec: ModelSpec,
        conf_thresh: float = 0.30,
        nms_thresh: float = 0.45,
        per_class_conf: Optional[Dict[str, float]] = None,
    ):
        self.spec = spec
        self.conf_thresh = float(conf_thresh)
        self.nms_thresh = float(nms_thresh)
        self.per_class_conf: Optional[Dict[str, float]] = (
            {str(k).strip().lower(): float(v) for k, v in per_class_conf.items()} if per_class_conf else None
        )
        self.last_inference_ms: float = 0.0

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class FallbackNoopDetector(BaseEdgeDetector):
    """Dùng khi chưa nạp được model nào — hệ thống vẫn chạy mà không crash."""

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        self.last_inference_ms = 0.0
        return []


class UniversalOnnxDetector(BaseEdgeDetector):
    def __init__(
        self,
        spec: ModelSpec,
        conf_thresh: float = 0.30,
        nms_thresh: float = 0.45,
        num_threads: int = 4,
        per_class_conf: Optional[Dict[str, float]] = None,
    ):
        super().__init__(spec, conf_thresh, nms_thresh, per_class_conf=per_class_conf)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelLoadError("Chưa cài onnxruntime để chạy model ONNX.", detail=str(exc)) from exc

        if not os.path.exists(spec.path):
            raise ModelLoadError(f"Không tìm thấy tệp model ONNX: {spec.path}")

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(num_threads))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                spec.path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
                self.target_size = int(shape[2])
            else:
                self.target_size = spec.imgsz
            self.output_names = [o.name for o in self.session.get_outputs()]
        except Exception as exc:
            raise ModelLoadError(f"Không thể khởi tạo ONNX model '{spec.name}'.", detail=str(exc)) from exc

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if frame is None or frame.size == 0:
            return []
        img_h, img_w = frame.shape[:2]
        padded, ratio, pad = letterbox(frame, self.target_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...].astype(np.float32) / 255.0)

        t0 = time.perf_counter()
        try:
            out = self.session.run(self.output_names, {self.input_name: blob})[0]
        except Exception as exc:
            raise InferenceError(f"Lỗi suy luận ONNX ({self.spec.id}): {exc}") from exc
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return _decode_standard_yolo(
            out,
            self.spec.classes,
            img_w,
            img_h,
            ratio,
            pad,
            self.conf_thresh,
            self.nms_thresh,
            scale_directly=False,
            target_size=self.target_size,
            per_class_conf=self.per_class_conf,
        )


class UniversalNcnnDetector(BaseEdgeDetector):
    """Hỗ trợ cả NCNN ROD-25 (in0/out0) lẫn NCNN Edge COCO-80 DFL (images/output)."""

    def __init__(
        self,
        spec: ModelSpec,
        conf_thresh: float = 0.30,
        nms_thresh: float = 0.45,
        num_threads: int = 4,
        per_class_conf: Optional[Dict[str, float]] = None,
    ):
        super().__init__(spec, conf_thresh, nms_thresh, per_class_conf=per_class_conf)
        try:
            import ncnn
        except ImportError as exc:
            raise ModelLoadError("Chưa cài ncnn để chạy model NCNN.", detail=str(exc)) from exc

        if not (os.path.exists(spec.param_path) and os.path.exists(spec.bin_path)):
            raise ModelLoadError(f"Thiếu file .param/.bin cho model NCNN: {spec.name}")

        self._ncnn = ncnn
        self.target_size = spec.imgsz
        self.dfl_weights = np.arange(16, dtype=np.float32)
        self.anchors, self.strides = self._build_anchors(self.target_size)

        try:
            net = ncnn.Net()
            net.opt.use_vulkan_compute = False
            net.opt.num_threads = max(1, int(num_threads))
            # Match FP32 benchmark accuracy (evaluate_ncnn_320.py) — disable FP16 packing/storage
            net.opt.use_fp16_packed = False
            net.opt.use_fp16_storage = False
            net.opt.use_fp16_arithmetic = False
            net.opt.use_packing_layout = True
            net.load_param(spec.param_path)
            net.load_model(spec.bin_path)
            self.net = net
            self.in_name = net.input_names()[0] if net.input_names() else "in0"
            self.out_name = net.output_names()[0] if net.output_names() else "out0"
        except Exception as exc:
            raise ModelLoadError(f"Không thể nạp NCNN model '{spec.name}'.", detail=str(exc)) from exc

    @staticmethod
    def _build_anchors(target_size: int) -> Tuple[np.ndarray, np.ndarray]:
        anchors_list, strides_list = [], []
        for stride in (8, 16, 32):
            gs = target_size // stride
            gy, gx = np.meshgrid(np.arange(gs), np.arange(gs), indexing="ij")
            grid = (np.stack((gx, gy), axis=-1).reshape(-1, 2) + 0.5) * stride
            anchors_list.append(grid)
            strides_list.append(np.full(grid.shape[0], stride))
        return np.concatenate(anchors_list, axis=0), np.concatenate(strides_list, axis=0)

    def _decode_dfl(self, out_data: np.ndarray, img_w: int, img_h: int) -> List[Dict[str, Any]]:
        if out_data.shape[1] != 144 and out_data.shape[0] == 144:
            out_data = out_data.T
        if out_data.shape[0] != self.anchors.shape[0]:
            self.anchors, self.strides = self._build_anchors(self.target_size)
            if out_data.shape[0] != self.anchors.shape[0]:
                return []

        box_dfl = out_data[:, :64]
        raw_scores = out_data[:, 64:]
        cls_scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -20.0, 20.0)))
        max_scores = np.max(cls_scores, axis=1)
        floor_conf = _effective_conf_floor(self.conf_thresh, self.per_class_conf)
        mask = max_scores >= floor_conf
        if not np.any(mask):
            return []

        fd = box_dfl[mask].reshape(-1, 4, 16)
        fd_exp = np.exp(fd - np.max(fd, axis=2, keepdims=True))
        dist = np.sum((fd_exp / np.sum(fd_exp, axis=2, keepdims=True)) * self.dfl_weights, axis=2)

        anc = self.anchors[mask]
        st = self.strides[mask]
        x1 = anc[:, 0] - dist[:, 0] * st
        y1 = anc[:, 1] - dist[:, 1] * st
        x2 = anc[:, 0] + dist[:, 2] * st
        y2 = anc[:, 1] + dist[:, 3] * st

        sx = img_w / float(self.target_size)
        sy = img_h / float(self.target_size)
        boxes = np.column_stack((x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)).astype(int).tolist()
        confs = max_scores[mask].tolist()
        cids = np.argmax(cls_scores[mask], axis=1).tolist()

        indices = _class_aware_nms(boxes, confs, cids, floor_conf, self.nms_thresh)
        results: List[Dict[str, Any]] = []
        if len(indices) > 0:
            for i in indices:
                cid = int(cids[i])
                cname = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"class_{cid}"
                cval = float(confs[i])
                if cval < _resolve_class_conf(cname, self.conf_thresh, self.per_class_conf):
                    continue
                b = boxes[i]
                bx1 = max(0, b[0])
                by1 = max(0, b[1])
                bx2 = min(img_w, b[0] + b[2])
                by2 = min(img_h, b[1] + b[3])
                if bx2 <= bx1 or by2 <= by1:
                    continue
                results.append({
                    "class_id": cid,
                    "class_name": cname,
                    "confidence": cval,
                    "bbox": [bx1, by1, bx2, by2],
                })
        return results

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if frame is None or frame.size == 0:
            return []
        ncnn = self._ncnn
        img_h, img_w = frame.shape[:2]

        is_dfl_edge = (self.in_name == "images")
        t0 = time.perf_counter()
        try:
            if is_dfl_edge:
                mat_in = ncnn.Mat.from_pixels_resize(
                    frame, ncnn.Mat.PixelType.PIXEL_BGR2RGB,
                    img_w, img_h, self.target_size, self.target_size,
                )
                mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
                ratio, pad = 1.0, (0.0, 0.0)
            else:
                padded, ratio, pad = letterbox(frame, self.target_size)
                rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
                chw = np.ascontiguousarray(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
                mat_in = ncnn.Mat(chw).clone()

            ex = self.net.create_extractor()
            ex.input(self.in_name, mat_in)
            ret, mat_out = ex.extract(self.out_name)
            if ret != 0:
                raise InferenceError(f"NCNN extractor returned code {ret}")
            out_data = np.array(mat_out, dtype=np.float32)
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(f"Lỗi suy luận NCNN ({self.spec.id}): {exc}") from exc

        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if is_dfl_edge and (out_data.shape[0] == 144 or (out_data.ndim == 2 and out_data.shape[1] == 144)):
            return self._decode_dfl(out_data, img_w, img_h)

        return _decode_standard_yolo(
            out_data,
            self.spec.classes,
            img_w,
            img_h,
            ratio,
            pad,
            self.conf_thresh,
            self.nms_thresh,
            scale_directly=False,
            target_size=self.target_size,
            per_class_conf=self.per_class_conf,
        )


class UniversalPyTorchDetector(BaseEdgeDetector):
    """Hỗ trợ chạy trực tiếp checkpoint `.pt` qua Ultralytics YOLO (tiện test trên laptop/PC)."""

    def __init__(
        self,
        spec: ModelSpec,
        conf_thresh: float = 0.30,
        nms_thresh: float = 0.45,
        num_threads: int = 4,
        per_class_conf: Optional[Dict[str, float]] = None,
    ):
        super().__init__(spec, conf_thresh, nms_thresh, per_class_conf=per_class_conf)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError("Chưa cài ultralytics để chạy model PyTorch (.pt).", detail=str(exc)) from exc

        if not os.path.exists(spec.path):
            raise ModelLoadError(f"Không tìm thấy tệp model PyTorch: {spec.path}")

        try:
            self.model = YOLO(spec.path)
            self.target_size = spec.imgsz
        except Exception as exc:
            raise ModelLoadError(f"Không thể nạp PyTorch model '{spec.name}'.", detail=str(exc)) from exc

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if frame is None or frame.size == 0:
            return []
        t0 = time.perf_counter()
        floor_conf = _effective_conf_floor(self.conf_thresh, self.per_class_conf)
        try:
            preds = self.model.predict(
                frame,
                imgsz=self.target_size,
                conf=floor_conf,
                iou=self.nms_thresh,
                verbose=False,
            )
        except Exception as exc:
            raise InferenceError(f"Lỗi suy luận PyTorch ({self.spec.id}): {exc}") from exc
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: List[Dict[str, Any]] = []
        if not preds:
            return results
        r0 = preds[0]
        boxes = getattr(r0, "boxes", None)
        names = getattr(r0, "names", None) or {}
        if boxes is None or len(boxes) == 0:
            return results
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for b, c, cid in zip(xyxy, confs, clss):
            cname = str(names.get(int(cid), self.spec.classes[int(cid)] if 0 <= int(cid) < len(self.spec.classes) else f"class_{cid}"))
            if float(c) < _resolve_class_conf(cname, self.conf_thresh, self.per_class_conf):
                continue
            results.append({
                "class_id": int(cid),
                "class_name": cname,
                "confidence": float(c),
                "bbox": [int(round(v)) for v in b],
            })
        return results


def build_detector(
    spec: ModelSpec,
    conf_thresh: float = 0.30,
    nms_thresh: float = 0.45,
    num_threads: int = 4,
    per_class_conf: Optional[Dict[str, float]] = None,
) -> BaseEdgeDetector:
    if spec.runtime == "ncnn":
        return UniversalNcnnDetector(spec, conf_thresh=conf_thresh, nms_thresh=nms_thresh, num_threads=num_threads, per_class_conf=per_class_conf)
    if spec.runtime == "onnx":
        return UniversalOnnxDetector(spec, conf_thresh=conf_thresh, nms_thresh=nms_thresh, num_threads=num_threads, per_class_conf=per_class_conf)
    if spec.runtime == "pytorch":
        return UniversalPyTorchDetector(spec, conf_thresh=conf_thresh, nms_thresh=nms_thresh, num_threads=num_threads, per_class_conf=per_class_conf)
    raise ModelLoadError(f"Runtime không được hỗ trợ: {spec.runtime}")
