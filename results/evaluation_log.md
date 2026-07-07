# Walk-Forward Evaluation Log

_Generated: 2026-07-07 18:05:52_

Each window trains on all data up to `train_end` and tests on the next contiguous block — exposing the model to different market regimes in sequence. The naive persistence baseline (predict tomorrow = today) is shown for the **same** test block every time.

## Window 1 — test 2009-06-01 → 2013-09-05

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM | 271.84 | 319.43 | 17.53% | 45.3% | 1075 |
| Naive persistence | 11.96 | 17.37 | 0.84% | 46.0% | 1075 |

**❌ model LOSES to naive** on MAE (271.84 vs 11.96).

## Window 2 — test 2013-09-06 → 2017-12-13

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM | 18.96 | 23.36 | 1.55% | 50.9% | 1075 |
| Naive persistence | 8.32 | 11.52 | 0.67% | 48.5% | 1075 |

**❌ model LOSES to naive** on MAE (18.96 vs 8.32).

## Window 3 — test 2017-12-14 → 2022-03-24

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM | 72.00 | 90.50 | 4.21% | 45.4% | 1075 |
| Naive persistence | 10.76 | 16.19 | 0.66% | 46.2% | 1075 |

**❌ model LOSES to naive** on MAE (72.00 vs 10.76).

## Window 4 — test 2022-03-25 → 2026-07-07

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM | 610.39 | 903.02 | 17.72% | 45.4% | 1075 |
| Naive persistence | 25.40 | 44.52 | 0.85% | 48.4% | 1075 |

**❌ model LOSES to naive** on MAE (610.39 vs 25.40).
