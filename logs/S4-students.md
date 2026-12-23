# S4 · MobileNetV2 trained from scratch

22–23 December 2026 · CIFAR-100 · seed 42 · 200 epochs per split · cross-entropy only

## Test results

| Run | IR | Student top-1 (%) | Macro-F1 (%) | ECE (%) | [Teacher top-1](S3-teachers.md) (%) | Student minus teacher (pp) |
|---|---:|---:|---:|---:|---:|---:|
| B01 | 1 | 74.05 | 74.07 | 10.67 | 78.14 | −4.09 |
| B02 | 10 | 60.02 | 58.85 | 13.30 | 61.85 | −1.83 |
| B03 | 50 | 44.83 | 41.37 | 22.99 | 44.64 | +0.19 |
| B04 | 100 | 38.82 | 34.50 | 30.29 | 38.16 | +0.66 |

The script selected checkpoints by validation accuracy. The teacher column provides context only. Each student trained independently. These single-seed differences cannot establish a reliable advantage. Evaluate distillation against the corresponding student row at the same IR and seed.

## Validation history

Each cell gives validation top-1 / ECE in percent from the console at 20-epoch intervals. Gradient conflict resolution was disabled.

| Epoch | IR1 | IR10 | IR50 | IR100 |
|---:|---|---|---|---|
| 20 | 55.40/7.60 | 41.44/13.40 | 30.46/21.77 | 24.04/29.35 |
| 40 | 59.30/4.57 | 46.88/20.67 | 33.48/34.49 | 30.34/33.52 |
| 60 | 61.16/6.21 | 49.08/23.28 | 38.36/33.48 | 30.90/39.79 |
| 80 | 62.78/6.28 | 49.92/23.75 | 39.94/33.75 | 34.72/38.43 |
| 100 | 65.64/6.52 | 53.38/23.23 | 43.08/30.63 | 38.30/33.73 |
| 120 | 66.16/9.46 | 58.50/18.84 | 45.26/23.75 | 37.64/30.79 |
| 140 | 70.04/9.84 | 59.52/14.73 | 44.92/22.39 | 37.64/29.38 |
| 160 | 71.76/11.49 | 59.60/13.52 | 44.86/21.33 | 37.64/28.44 |
| 180 | 74.40/10.38 | 59.58/13.17 | 44.34/21.87 | 37.68/28.34 |
| 200 | 74.78/9.99 | 59.38/13.08 | 44.62/21.12 | 37.92/28.08 |
