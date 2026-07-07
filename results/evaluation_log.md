# Walk-Forward Evaluation Log

_Generated: 2026-07-07 23:09:10_

Each window trains on all data up to `train_end` and tests on the next contiguous block — exposing every model to different market regimes in sequence. All four models are scored on the **same** test days.

## Window 1 — test 2009-06-01 → 2013-09-05  (N=1075)

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM (Bi) | 12.21 | 17.59 | 0.86% | 51.8% | 1075 |
| LightGBM | 12.98 | 18.50 | 0.91% | 51.8% | 1075 |
| ARIMA(1,1,1) | 12.07 | 17.40 | 0.85% | 48.3% | 1075 |
| Naive persistence | 11.96 | 17.37 | 0.84% | 46.0% | 1075 |

**❌ no model beats naive on MAE.** LSTM 80% interval coverage: 88.8% (target 80%).

## Window 2 — test 2013-09-06 → 2017-12-13  (N=1075)

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM (Bi) | 8.49 | 11.62 | 0.69% | 50.3% | 1075 |
| LightGBM | 9.17 | 12.33 | 0.74% | 51.1% | 1075 |
| ARIMA(1,1,1) | 8.33 | 11.53 | 0.67% | 49.6% | 1075 |
| Naive persistence | 8.32 | 11.52 | 0.67% | 48.5% | 1075 |

**❌ no model beats naive on MAE.** LSTM 80% interval coverage: 90.9% (target 80%).

## Window 3 — test 2017-12-14 → 2022-03-24  (N=1075)

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM (Bi) | 10.81 | 16.21 | 0.67% | 47.7% | 1075 |
| LightGBM | 11.35 | 16.63 | 0.70% | 49.6% | 1075 |
| ARIMA(1,1,1) | 10.76 | 16.19 | 0.66% | 41.7% | 1075 |
| Naive persistence | 10.76 | 16.19 | 0.66% | 46.2% | 1075 |

**❌ no model beats naive on MAE.** LSTM 80% interval coverage: 89.6% (target 80%).

## Window 4 — test 2022-03-25 → 2026-07-07  (N=1075)

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM (Bi) | 25.26 | 44.38 | 0.84% | 53.9% | 1075 |
| LightGBM | 26.55 | 45.71 | 0.88% | 51.7% | 1075 |
| ARIMA(1,1,1) | 25.40 | 44.52 | 0.85% | 48.5% | 1075 |
| Naive persistence | 25.40 | 44.52 | 0.85% | 48.4% | 1075 |

**✅ LSTM (Bi) beat naive on MAE.** LSTM 80% interval coverage: 82.4% (target 80%).
