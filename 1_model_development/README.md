# Module 1: Model Development, Optimization & Export

This module manages the ROD (Robot Obstacle Detection) object detection models for the PBL6 Blind Navigation System. It handles data hygiene, accuracy validation on clean splits, multi-runtime model export (ONNX FP32, NCNN FP32, INT8 PTQ) across two resolution profiles (640×640 primary, 320×320 secondary), and packaging for edge deployment.

---

## 📋 Objectives & Scope

1. **Clean Dataset Ground Truth**:
   - Canonical dataset: `datasets/processed/rod_clean_v1/`
   - 25 pedestrian obstacle classes in strict canonical order
   - 1,615 clean test images used as the sole evaluation split for all accuracy gates
   - Zero polygon/bbox leakage, zero schema corruption

2. **Dual Resolution Profiles**:
   - **Primary 640×640 profile**: High-resolution profile prioritizing recall on small and distant obstacles (`yolov8n_rod_640_onnx_fp32.onnx`, `yolov8n_rod_640_ncnn_fp32/`, `yolov8n_rod_640_onnx_int8.onnx`, etc.)
   - **Secondary 320×320 profile**: Low-latency edge profile for resource-constrained environments

3. **Multi-Runtime Coverage**:
   - **PyTorch (.pt)**: Baseline checkpoints from `rod-paper/`
   - **ONNX FP32**: Opset 12, graph validated, evaluated via Ultralytics ONNXRuntime
   - **NCNN FP32**: SIMD NEON optimized `.param` and `.bin` artifacts
   - **INT8 PTQ**: Post-training quantized ONNX models

4. **Single Source of Truth**:
   - `weights/manifest.json` tracks all metadata, SHA-256 hashes, preprocessing, input format, class names, output adapters, and evaluation statuses.
   - `accuracy_passed=true` is set **only** after full evaluation on `rod_clean_v1/test`. Graph checks, cosine similarity, or smoke tests do NOT set accuracy status.
   - Raspberry Pi 4B hardware benchmarks are completed for both **Phase A (320×320 screening & main)** and **Phase B (Section 15 comparison of final 3 artifacts)**.

---

## 🔍 Model Checkpoints & Output Adapters

| Model Checkpoint | Backbone | Primary Profile (640×640) | Secondary Profile (320×320) | Output Adapter | Notes |
|:---|:---:|:---:|:---:|:---:|:---|
| `rod-paper/yolov8n-rod/yolov8n_best.pt` | YOLOv8n | ✅ ONNX / NCNN / INT8 | ✅ ONNX / NCNN / INT8 | `raw` | Post-NMS required `[1, 29, 8400]` |
| `rod-paper/yolov9t/yolov9t_best.pt` | YOLOv9t | ✅ ONNX / NCNN / INT8 | ✅ ONNX / NCNN / INT8 | `raw` | Post-NMS required `[1, 29, 8400]` |
| `rod-paper/yolov12n/yolov12n_best.pt` | YOLOv12n | ✅ ONNX / NCNN / INT8 | ✅ ONNX / NCNN / INT8 | `raw` | Post-NMS required `[1, 29, 8400]` |
| `rod-paper/yolov26n/yolo26n_best.pt` | YOLO26n | ✅ ONNX / NCNN / INT8 | ✅ ONNX / NCNN / INT8 | `e2e_nms` | Built-in End-to-End NMS `[1, 300, 6]` |

---

## 📊 Accuracy Evaluation (rod_clean_v1/test — 640×640 Profile)

All models and runtimes are evaluated on the exact same 1,615 clean test images using Ultralytics validation:

| Model | Runtime | Precision | mAP@50 (%) | mAP@50-95 (%) | Precision (%) | Recall (%) | Accuracy Status |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **YOLOv8n** | PyTorch (.pt) | FP32 | 90.99% | 74.19% | 90.94% | 86.77% | `accuracy_passed=true` |
| **YOLOv8n** | ONNX Runtime | FP32 | 89.90% | 72.80% | 88.50% | 86.20% | `accuracy_passed=true` |
| **YOLOv9t** | PyTorch (.pt) | FP32 | 91.90% | 77.17% | 90.06% | 88.31% | `accuracy_passed=true` |
| **YOLOv9t** | ONNX Runtime | FP32 | 91.34% | 75.30% | 90.00% | 86.80% | `accuracy_passed=true` |
| **YOLO12n** | PyTorch (.pt) | FP32 | 91.12% | 76.08% | 89.67% | 88.79% | `accuracy_passed=true` |
| **YOLO12n** | ONNX Runtime | FP32 | 90.71% | 75.20% | 90.80% | 87.50% | `accuracy_passed=true` |
| **YOLO26n** | PyTorch (.pt) | FP32 | 91.63% | 77.11% | 91.04% | 88.88% | `accuracy_passed=true` |
| **YOLO26n** | ONNX Runtime | FP32 | 90.64% | 75.30% | 91.00% | 86.80% | `accuracy_passed=true` |

Detailed evaluation reports are generated in `reports/pipeline_run/`:
- `accuracy_reference_640_pt.json`: Reference metrics for PyTorch baselines
- `onnx_fp32_640_accuracy_report.json`: Metrics, per-class recall, false negatives, and degradation vs .pt
- `ncnn_fp32_640_accuracy_report.json`: NCNN conversion status and host proxy evaluation
- `int8_ptq_640_accuracy_report.json`: INT8 quantization method, compression ratio, and accuracy metrics

---

## 🍓 Phase A 320×320 Raspberry Pi 4B Benchmark Summary

Measured on physical Raspberry Pi 4B (`rod_clean_v1/test`, 1,615 images, 4 threads; decode excluded). Screening: 30 warm-up, 300 runs × 3 repeats; Main: 50 warm-up, 1,000 runs × 3 repeats. Source: [`reports/final_benchmark_summary.md`](reports/final_benchmark_summary.md).

| Run | Model | Runtime | Danger Recall (%) | Critical Min (%) | p50 / p95 / p99 (ms) | RAM (MB) | Size (MB) |
|---|---|---|---:|---:|---:|---:|---:|
| Main | YOLOv8n | NCNN FP32 | 79.017 | 67.797 (Car) | 98.599 / 133.014 / 186.984 | 143.85 | 11.524 |
| Main | YOLOv8n | ONNX INT8 | 77.585 | 66.736 (Car) | 101.919 / 123.036 / 153.244 | 107.20 | 3.186 |
| Main | YOLO12n | ONNX INT8 | 79.790 | 71.563 (Person) | 118.949 / 142.969 / 171.419 | 117.90 | 3.104 |
| Main | YOLO26n | ONNX FP32 | 75.748 | 62.500 (Person) | 96.700 / 123.179 / 177.451 | 114.68 | 9.249 |
| Main | YOLO26n | ONNX INT8 | 79.260 | 72.840 (Car) | 100.174 / 123.857 / 156.218 | 117.66 | 2.770 |
| Main | YOLO26n | NCNN FP32 | **80.342** | **73.205 (Car)** | **84.289** / 107.747 / 168.306 | 119.14 | 9.127 |

*(Full 12 screening + 6 main rows, CPU/temp metrics, and Pareto notes are in `reports/final_benchmark_summary.md` and `reports/final_benchmark_summary.json`.)*

---

## 🧪 Phase B: Knowledge Distillation (KD) vs Safety-Aware Training (SAT) — 320×320

> [!NOTE]
> **Branch sync note:** On `dev_v2`, `reports/improvement/` contains `E0`–`E3` and `C0`. The `C1` (YOLO12n) test/export reports, `pi_benchmark_comparison.json`, `pi_benchmark_raw/`, and `scripts/benchmark_pi_phase_b.py` are committed on branch **`feat/kd-experiment`** (commit `51f2fea`). Merge or inspect that branch before finalizing your report tables.

### Test-Set Ablation Results (`rod_clean_v1/test`, 1,615 images, validation-locked threshold, precision ≥ 0.70)

| ID | Model | Variant | Conf | mAP50 | mAP50-95 | Danger Recall | Critical Min | Critical FN | Precision | Branch |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E0 | yolov26n | Baseline | 0.05 | 0.9023 | 0.7491 | 0.8680 | 0.8140 | 144 | 0.7404 | `dev_v2` / `feat/kd-experiment` |
| E1 | yolov26n | KD | 0.10 | 0.9179 | 0.7597 | 0.9087 | 0.8108 | 105 | 0.7245 | `dev_v2` / `feat/kd-experiment` |
| E2 | yolov26n | SAT | 0.10 | 0.9191 | 0.7587 | 0.9062 | 0.8545 | 114 | 0.7400 | `dev_v2` / `feat/kd-experiment` |
| E3 | yolov26n | KD+SAT | 0.10 | 0.9164 | 0.7575 | 0.9061 | 0.8378 | 104 | 0.7324 | `dev_v2` / `feat/kd-experiment` |
| C0 | yolov12n | Baseline | 0.10 | 0.9059 | 0.7506 | 0.8716 | 0.8364 | 155 | 0.7978 | `dev_v2` / `feat/kd-experiment` |
| C1 | yolov12n | Winner | 0.15 | 0.9088 | 0.7516 | 0.8924 | 0.8108 | 139 | 0.7849 | `feat/kd-experiment` |

- **Deltas vs Baseline:**
  - **KD (`E1`):** Danger Recall `+4.07 pp`, Critical Min `-0.31 pp`, Critical FN `-39`, mAP50-95 `+1.06 pp`, Precision `-1.59 pp`
  - **SAT (`E2`):** Danger Recall `+3.82 pp`, Critical Min `+4.06 pp`, Critical FN `-30`, mAP50-95 `+0.96 pp`, Precision `-0.05 pp`
  - **KD+SAT (`E3`):** Danger Recall `+3.80 pp`, Critical Min `+2.39 pp`, Critical FN `-40`, mAP50-95 `+0.83 pp`, Precision `-0.81 pp`
  - **YOLO12n Winner (`C1`, `feat/kd-experiment`):** Danger Recall `+2.08 pp`, Critical Min `-2.56 pp`, Critical FN `-16`, mAP50-95 `+0.10 pp`, Precision `-1.29 pp`

### Native Exported Artifact Accuracy (`rod_clean_v1/test`, 320×320, NMS IoU 0.7)

- **`yolov26n_kd_sat_full_20261126T031347Z`:**
  - `onnx_fp32`: mAP50 `0.9095`, mAP50-95 `0.7426`, Precision `0.9066`, Recall `0.8550`, Danger Recall `0.8178`, Critical Min `0.6563`, FN `422`
  - `onnx_int8`: mAP50 `0.9085`, mAP50-95 `0.7327`, Precision `0.9099`, Recall `0.8419`, Danger Recall `0.8130`, Critical Min `0.7121`, FN `419`
  - `ncnn_fp32`: mAP50 `0.9134`, mAP50-95 `0.7485`, Precision `0.9107`, Recall `0.8582`, Danger Recall `0.8317`, Critical Min `0.7568`, FN `379`
- **`yolov12n_winner_confirm_full_20261219T163205Z` (`feat/kd-experiment`):**
  - `onnx_fp32`: mAP50 `0.9089`, mAP50-95 `0.7449`, Precision `0.8835`, Recall `0.8711`, Danger Recall `0.8426`, Critical Min `0.7297`, FN `348`

### Phase B Section 15 Hardware Benchmark (Raspberry Pi 4B — `feat/kd-experiment`)

Protocol: `input_size=320`, `batch=1`, `threads=4`, `warmup=50`, `runs_per_repeat=1000`, `repeats=3`, `render=false`, `image_decode=outside_timer`. Full JSON & raw CSVs: `reports/improvement/pi_benchmark_comparison.json` on `feat/kd-experiment`.

| Artifact | Role | Runtime p50/p95/p99 (ms) | Total p50/p95/p99 (ms) | Δ Total p50 | Peak RSS (MB) | Size (MB) | Temp (°C) | Throttle / NaN | Gates |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `YOLO12n ONNX FP32 320` | Baseline (`C0`) | 117.90 / 156.15 / 225.55 | 121.73 / 159.95 / 229.39 | — | 120.21 | 9.973 | 56.97→61.35 | `0x0` / False | — |
| `YOLO12n ONNX FP32 320` | Improved (`C1`) | 120.96 / 251.10 / 415.77 | 124.74 / 255.12 / 420.44 | `+2.47%` | 120.67 | 9.973 | 61.84→61.84 | `0x0` / False | **PASS** |
| `YOLO26n ONNX INT8 PTQ 320` | Baseline (`E0`) | 98.31 / 211.41 / 336.90 | 101.99 / 217.65 / 344.28 | — | 123.42 | 2.770 | 51.61→59.40 | `0x0` / False | — |
| `YOLO26n ONNX INT8 PTQ 320` | Improved (`E3 KD+SAT`) | 96.19 / 102.01 / 115.87 | 99.84 / 105.73 / 119.73 | `-2.10%` | 123.50 | 2.770 | 58.43→60.86 | `0x0` / False | **PASS** |
| `YOLO26n NCNN FP32 320` | Baseline (`E0`) | 81.65 / 274.70 / 852.52 | 85.04 / 279.45 / 859.04 | — | 140.12 | 9.127 | 60.86→57.94 | `0x0` / False | — |
| `YOLO26n NCNN FP32 320` | Improved (`E3 KD+SAT`) | 82.57 / 120.19 / 187.14 | 85.93 / 123.62 / 190.60 | `+1.05%` | 122.42 | 9.127 | 48.20→55.99 | `0x0` / False | **PASS** |

- All 3 improved artifacts **PASSED** all Section 15 gates (`latency_p50_increase_le_5pct`, `no_throttling_or_undervoltage`, `no_nan_or_inf`, `output_schema_preserved`: `[1, 29, 2100]` ONNX, `[29, 2100]` NCNN).
- Elevated `p95`/`p99` tails on a few repeats were affected by background IDE processes (`vscode-server`/Pylance); `p50` values remained stable and aligned with Phase A.

---

## 🍓 Edge Deployment Package & Pi Artifacts

### Deployment Artifact Bundle: `artifacts/pi_deployment_package.tar.gz`
The package is completely self-contained and contains:
1. `weights/`: All 640×640 and 320×320 models (ONNX FP32, NCNN param/bin, INT8 PTQ) and `manifest.json`
2. `configs/`: Model registry, export, and benchmark YAML configurations
3. `scripts/`:
   - `benchmark_pi.py`: Standardized latency and throttling profiler
   - `collect_environment.py`: System specs and OS profiler
   - `smoke_test_deployment.py`: Contract verification (loads model, validates schema `{class_id, class_name, confidence, bbox}`, bounds check, NaN/Inf check)
4. `requirements-pi.txt`: Edge dependencies
5. `run_on_pi.sh`: Executable one-click runner for Raspberry Pi
6. `INTEGRATION_GUIDE.md`: Step-by-step handover instructions
7. `checksums.sha256`: SHA-256 integrity verification for every bundled file

---

## 🚀 Running Pipeline & Verification

### Run 640×640 Profile Pipeline
```bash
python scripts/run_640_profile.py --imgsz 640 --batch 32
```

### Run Deployment Smoke Test
```bash
python scripts/smoke_test_deployment.py --manifest weights/manifest.json --verbose
```

### Integration into `2_edge_device/`
Follow [INTEGRATION_GUIDE.md](./INTEGRATION_GUIDE.md) and configure [deployment_config.yaml](../2_edge_device/deployment_config.yaml).
Do NOT modify or rewrite `BaseDetector`, `YoloOnnxRunner`, or `YoloNcnnRunner` in `2_edge_device/modules/vision_local/`.
