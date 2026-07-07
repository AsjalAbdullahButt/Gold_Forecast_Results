# Metrics Report — Models vs. Naive Baseline

_Generated: 2026-07-07 23:09:10_

> **Rule of this project:** the naive persistence baseline is reported next to every model, every time. A model that does not beat it is not adding value, and we say so plainly.

## Aggregate across all walk-forward windows

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| **LSTM (Bi)** | 14.20 | 22.45 | 0.76% | 50.9% | — |
| **LightGBM** | 15.01 | 23.30 | 0.81% | 51.0% | — |
| **ARIMA(1,1,1)** | 14.14 | 22.41 | 0.76% | 47.0% | — |
| **Naive persistence** | 14.11 | 22.40 | 0.75% | 47.3% | — |

- **LSTM (Bi)** beats naive on MAE in **1/4** windows.
- **LightGBM** beats naive on MAE in **0/4** windows.
- **ARIMA(1,1,1)** beats naive on MAE in **0/4** windows.

Some models beat naive in 1/12 model-windows. Beating a random walk on daily gold is extremely hard, so treat any edge with caution and weight the directional accuracy, which is what matters for trading a direction.

**Uncertainty calibration:** the LSTM's 80% prediction interval covered **87.9%** of actual outcomes on average (target 80%).

See `evaluation_log.md` for per-window detail and `plots/walk_forward_windows.png` for the fit in each window.
