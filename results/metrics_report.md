# Metrics Report — Model vs. Naive Baseline

_Generated: 2026-07-07 18:05:52_

> **Rule of this project:** the naive persistence baseline is reported next to the model **every time**. A model that does not beat it is not adding value, and we say so plainly.

## Aggregate across all walk-forward windows

| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |
|---|---|---|---|---|---|
| **LSTM (mean of 4 windows)** | 243.30 | 334.08 | 10.25% | 46.7% | — |
| **Naive persistence (mean)** | 14.11 | 22.40 | 0.75% | 47.3% | — |

**Model beats naive on MAE in 0/4 windows.**

**On average the LSTM does NOT beat the naive baseline on price error.** This is the honest result. Daily gold prices are close to a random walk, so a persistence baseline is a very strong competitor. Reporting this transparently — rather than quoting a headline accuracy that a coin-flip baseline would also achieve — is the whole point of this pipeline.

See `evaluation_log.md` for per-window detail and `plots/walk_forward_windows.png` for the fit in each window.
