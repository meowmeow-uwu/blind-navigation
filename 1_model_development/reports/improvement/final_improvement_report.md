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

- **Raspberry Pi benchmark**: `pending_pi_hardware_run` (not executed on GPU host).
