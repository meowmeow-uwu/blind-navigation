# Native Artifact Test: yolov12n yolov12n_winner_confirm_full_20261219T163205Z

- Dataset: `rod_clean_v1/test` (1,615 images)
- Resolution: 320x320; NMS IoU: 0.7; threshold was locked on validation.
- ONNX FP32 and INT8 are evaluated with ONNX Runtime via Ultralytics; NCNN uses direct `ncnn.Net()` `.param/.bin`.
- Test metrics do not feed threshold or checkpoint selection.

| Runtime | mAP50 | mAP50-95 | Precision | Recall | Dangerous Recall | Critical Min | FN | ΔmAP50 vs FP32 | ΔmAP50-95 vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| onnx_fp32 | 0.9089 | 0.7449 | 0.8835 | 0.8711 | 0.842628 | 0.72973 | 348 | +0.0000 | +0.0000 |

Per-class recall, per-class false negatives, and artifact hashes are in the JSON report.
