# Native Artifact Test: yolov26n yolov26n_kd_sat_full_20261126T031347Z

- Dataset: `rod_clean_v1/test` (1,615 images)
- Resolution: 320x320; NMS IoU: 0.7; threshold was locked on validation.
- ONNX FP32 and INT8 are evaluated with ONNX Runtime via Ultralytics; NCNN uses direct `ncnn.Net()` `.param/.bin`.
- Test metrics do not feed threshold or checkpoint selection.

| Runtime | mAP50 | mAP50-95 | Precision | Recall | Dangerous Recall | Critical Min | FN | ΔmAP50 vs FP32 | ΔmAP50-95 vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| onnx_fp32 | 0.9095 | 0.7426 | 0.9066 | 0.8550 | 0.817811 | 0.65625 | 422 | +0.0000 | +0.0000 |
| onnx_int8 | 0.9085 | 0.7327 | 0.9099 | 0.8419 | 0.812956 | 0.712105 | 419 | -0.0011 | -0.0099 |
| ncnn_fp32 | 0.9134 | 0.7485 | 0.9107 | 0.8582 | 0.831745 | 0.756757 | 379 | +0.0039 | +0.0059 |

Per-class recall, per-class false negatives, and artifact hashes are in the JSON report.
