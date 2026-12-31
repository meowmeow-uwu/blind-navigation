# Qualitative Video Robustness Analysis

- Video: `/home/dutai/pbl6-blind-navigation/example.mp4` (unlabeled video; NOT used for mAP/Recall/Precision).
- Frames evaluated: 120 at 320x320 using each variant's validation-locked threshold.

| ID | Model | Variant | Conf | Empty Frames | Mean Dets/Frame | Mean Critical/Frame | Max Consecutive Critical Loss | Critical Class Switches | NaN/Inf |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| E0 | yolov26n | Baseline | 0.05 | 7 | 1.892 | 1.408 | 10 | 23 | False |
| E1 | yolov26n | KD | 0.10 | 15 | 1.475 | 1.450 | 6 | 33 | False |
| E2 | yolov26n | SAT | 0.10 | 3 | 1.617 | 1.467 | 13 | 29 | False |
| E3 | yolov26n | KD+SAT | 0.10 | 8 | 1.433 | 1.333 | 4 | 20 | False |
| C0 | yolov12n | Baseline | 0.10 | 9 | 1.425 | 0.717 | 26 | 12 | False |
| C1 | yolov12n | Winner | 0.15 | 22 | 1.208 | 0.842 | 37 | 15 | False |
