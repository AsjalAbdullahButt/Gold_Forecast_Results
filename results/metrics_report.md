# Metrics Report — Models vs. Naive Baseline

_Generated: 2026-07-07 22:45:19_

> **Rule of this project:** the naive persistence baseline is reported next to every model, every time. A model that does not beat it is not adding value, and we say so plainly.

## Aggregate across all walk-forward windows

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| **LSTM (Bi)** | 14.66 | 24.62 | 0.74% | 49.3% | — |
| **LightGBM** | 15.34 | 25.29 | 0.78% | 50.8% | — |
| **ARIMA(1,1,1)** | 14.63 | 24.61 | 0.74% | 48.4% | — |
| **Naive persistence** | 14.59 | 24.59 | 0.74% | 47.1% | — |

- **LSTM (Bi)** beats naive on MAE in **1/2** windows.
- **LightGBM** beats naive on MAE in **0/2** windows.
- **ARIMA(1,1,1)** beats naive on MAE in **0/2** windows.

Some models beat naive in 1/6 model-windows. Beating a random walk on daily gold is extremely hard, so treat any edge with caution and weight the directional accuracy, which is what matters for trading a direction.

**Uncertainty calibration:** the LSTM's 80% prediction interval covered **4.3%** of actual outcomes on average (target 80%).

See `evaluation_log.md` for per-window detail and `plots/walk_forward_windows.png` for the fit in each window.
