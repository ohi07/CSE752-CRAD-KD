# S5-A · Vanilla knowledge distillation

23 December 2026 · CIFAR-100 · ResNet-34 → MobileNetV2 · seed 42 for both · 200 epochs per split · T = 4 · KD weight 0.9

## Test performance

The script selected checkpoints by validation accuracy. Changes are percentage points relative to the [scratch student](S4-students.md). Positive ECE changes indicate poorer calibration.

| Run | IR | Top-1 (%) | Macro-F1 (%) | ECE (%) | Δ Top-1 | Δ F1 | Δ ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01 | 1 | 75.54 | 75.58 | 15.76 | +1.49 | +1.51 | +5.09 |
| A02 | 10 | 62.76 | 61.64 | 19.23 | +2.74 | +2.79 | +5.93 |
| A03 | 50 | 46.79 | 42.94 | 30.30 | +1.96 | +1.57 | +7.31 |
| A04 | 100 | 41.53 | 36.66 | 35.08 | +2.71 | +2.16 | +4.79 |

At IR50 and IR100 the [teachers](S3-teachers.md) scored below the scratch students, yet distillation improved both student top-1 and macro-F1. ECE increased across all splits. These single-seed observations do not establish the direction of miscalibration or a tail-class gain.

## Validation observations

Each cell gives top-1 / ECE (%) at the console reporting interval. Gradient projection was disabled.

| Epoch | IR1 | IR10 | IR50 | IR100 |
|---:|---|---|---|---|
| 20 | 56.82/20.37 | 44.52/30.03 | 30.72/41.66 | 27.56/46.07 |
| 40 | 58.30/20.57 | 50.12/28.38 | 36.30/40.40 | 33.82/43.10 |
| 60 | 63.34/18.65 | 51.04/29.40 | 41.06/36.45 | 35.44/42.54 |
| 80 | 65.38/17.87 | 54.66/26.91 | 42.06/36.45 | 37.14/41.10 |
| 100 | 65.76/19.04 | 56.54/26.37 | 44.50/34.47 | 38.74/39.55 |
| 120 | 69.18/17.73 | 59.12/23.91 | 45.44/33.28 | 39.74/38.04 |
| 140 | 72.38/16.90 | 61.70/21.83 | 46.72/31.53 | 40.78/35.96 |
| 160 | 74.72/15.76 | 62.38/20.54 | 46.96/30.50 | 40.62/35.94 |
| 180 | 76.38/15.02 | 62.56/19.89 | 46.98/30.16 | 40.56/35.97 |
| 200 | 76.42/14.83 | 62.82/19.44 | 47.00/30.23 | 40.38/36.01 |
