# Walk-Forward Evaluation Log

_Generated: 2026-07-07 22:45:19_

Each window trains on all data up to `train_end` and tests on the next contiguous block — exposing every model to different market regimes in sequence. All four models are scored on the **same** test days.

## Window 1 — test 2012-04-02 → 2019-05-21  (N=1792)

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM (Bi) | 8.84 | 12.77 | 0.67% | 49.0% | 1792 |
| LightGBM | 9.49 | 13.40 | 0.72% | 50.0% | 1792 |
| ARIMA(1,1,1) | 8.77 | 12.71 | 0.67% | 48.3% | 1792 |
| Naive persistence | 8.70 | 12.66 | 0.66% | 46.0% | 1792 |

**❌ no model beats naive on MAE.** LSTM 80% interval coverage: 6.1% (target 80%).

## Window 2 — test 2019-05-22 → 2026-07-07  (N=1792)

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| LSTM (Bi) | 20.48 | 36.46 | 0.81% | 49.6% | 1792 |
| LightGBM | 21.19 | 37.18 | 0.84% | 51.6% | 1792 |
| ARIMA(1,1,1) | 20.48 | 36.51 | 0.81% | 48.5% | 1792 |
| Naive persistence | 20.48 | 36.51 | 0.81% | 48.2% | 1792 |

**✅ LSTM (Bi) beat naive on MAE.** LSTM 80% interval coverage: 2.5% (target 80%).
