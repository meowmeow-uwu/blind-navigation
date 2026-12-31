# Phase-B Final Improvement Report (KD vs Safety-Aware Training)

- Generated at: `2026-12-19T18:37:23.390194+00:00`
- Protocol: 320x320 detector improvement; checkpoints and operational confidence thresholds locked strictly on `rod_clean_v1/valid` (precision >= 0.70), evaluated once on `rod_clean_v1/test` (1,615 images).

## Ablation Results (Test Set at Validation-Locked Threshold)

| ID | Model | Variant | Conf | mAP50 | mAP50-95 | Danger Recall | Critical Min | Critical FN | Precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | yolov26n | Baseline | 0.05 | 0.9023 | 0.7491 | 0.8680 | 0.8140 | 144 | 0.7404 |
| E1 | yolov26n | KD | 0.10 | 0.9179 | 0.7597 | 0.9087 | 0.8108 | 105 | 0.7245 |
| E2 | yolov26n | SAT | 0.10 | 0.9191 | 0.7587 | 0.9062 | 0.8545 | 114 | 0.7400 |
| E3 | yolov26n | KD+SAT | 0.10 | 0.9164 | 0.7575 | 0.9061 | 0.8378 | 104 | 0.7324 |
| C0 | yolov12n | Baseline | 0.10 | 0.9059 | 0.7506 | 0.8716 | 0.8364 | 155 | 0.7978 |
| C1 | yolov12n | Winner | 0.15 | 0.9088 | 0.7516 | 0.8924 | 0.8108 | 139 | 0.7849 |

## Deltas vs Baseline

- **delta_KD**: Danger Recall `+4.07 pp`, Critical Min `-0.31 pp`, Critical FN `-39`, mAP50-95 `+1.06 pp`, Precision `-1.59 pp`
- **delta_SAT**: Danger Recall `+3.82 pp`, Critical Min `+4.06 pp`, Critical FN `-30`, mAP50-95 `+0.96 pp`, Precision `-0.05 pp`
- **delta_KD+SAT**: Danger Recall `+3.80 pp`, Critical Min `+2.39 pp`, Critical FN `-40`, mAP50-95 `+0.83 pp`, Precision `-0.81 pp`
- **delta_yolov12n_confirm**: Danger Recall `+2.08 pp`, Critical Min `-2.56 pp`, Critical FN `-16`, mAP50-95 `+0.10 pp`, Precision `-1.29 pp`

## Generalization & Hardware Status

- **YOLO12n confirmation (`C1`)**: Exported ONNX FP32 320 artifact (`yolov12n_winner_confirm_full_20261219T163205Z`, SHA-256 `404633c1...`) is available, evaluated on `rod_clean_v1/test`, and benchmarked on Raspberry Pi 4B.
- **Raspberry Pi benchmark**: `completed` on Raspberry Pi 4B (`aarch64`, 4 cores Cortex-A72, 1.8 GHz) per Section 15 protocol (`input_size=320`, `batch=1`, `threads=4`, `warmup=50`, `runs_per_repeat=1000`, `repeats=3`, `render=false`, `image_decode=outside_timer`). Full results: `reports/improvement/pi_benchmark_comparison.json`.

## Final Deployment Benchmark (Raspberry Pi 4B, Section 15)

| Artifact | Role | Runtime p50/p95/p99 (ms) | Total p50/p95/p99 (ms) | Δ Total p50 | Peak RSS (MB) | Size (MB) | Temp (°C) | Throttle / NaN | Gates |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `YOLO12n ONNX FP32 320` | Baseline (`C0`) | 117.90 / 156.15 / 225.55 | 121.73 / 159.95 / 229.39 | — | 120.21 | 9.973 | 56.97→61.35 | `0x0` / False | — |
| `YOLO12n ONNX FP32 320` | Improved (`C1`) | 120.96 / 251.10 / 415.77 | 124.74 / 255.12 / 420.44 | `+2.47%` | 120.67 | 9.973 | 61.84→61.84 | `0x0` / False | **PASS** |
| `YOLO26n ONNX INT8 PTQ 320` | Baseline (`E0`) | 98.31 / 211.41 / 336.90 | 101.99 / 217.65 / 344.28 | — | 123.42 | 2.770 | 51.61→59.40 | `0x0` / False | — |
| `YOLO26n ONNX INT8 PTQ 320` | Improved (`E3 KD+SAT`) | 96.19 / 102.01 / 115.87 | 99.84 / 105.73 / 119.73 | `-2.10%` | 123.50 | 2.770 | 58.43→60.86 | `0x0` / False | **PASS** |
| `YOLO26n NCNN FP32 320` | Baseline (`E0`) | 81.65 / 274.70 / 852.52 | 85.04 / 279.45 / 859.04 | — | 140.12 | 9.127 | 60.86→57.94 | `0x0` / False | — |
| `YOLO26n NCNN FP32 320` | Improved (`E3 KD+SAT`) | 82.57 / 120.19 / 187.14 | 85.93 / 123.62 / 190.60 | `+1.05%` | 122.42 | 9.127 | 48.20→55.99 | `0x0` / False | **PASS** |

- **Deployment Gate Verification**: All 3 improved artifacts passed `latency_p50_increase_le_5pct`, `no_throttling_or_undervoltage`, `no_nan_or_inf`, and `output_schema_preserved` (`[1, 29, 2100]` for ONNX, `[29, 2100]` for NCNN).
- **Measurement Note**: Elevated `p95`/`p99` tails on a few repeats (e.g., `yolov26n_ncnn_fp32_320_baseline` and `yolov12n_onnx_fp32_320_improved_c1`) were affected by background IDE processes (`vscode-server`/Pylance) on the Pi; `p50` values remained stable and aligned with Phase A.
