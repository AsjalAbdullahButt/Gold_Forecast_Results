# 🪙 AURUM AI — Gold Price Forecasting, Honestly Evaluated

> An end-to-end pipeline that forecasts daily gold prices with a Bidirectional
> LSTM **and measures itself against a naive baseline every single time.** The
> goal is a *trustworthy* result, not an impressive-looking accuracy number — and
> the honest finding is that on daily gold, **no model reliably beats “predict
> tomorrow = today.”** We celebrate that transparency instead of hiding it.

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-12%20passing-2ea043)](tests/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Leakage](https://img.shields.io/badge/data%20leakage-none-2ea043)](#-why-you-can-trust-these-numbers)

---

## ✨ Highlights

- 📥 **Automated, resilient data pipeline** — gold, oil, USD index and three macro
  drivers; auto-falls back from FRED to US Treasury / Yahoo when rate-limited;
  **validates** every column before any modelling (and gates on it).
- 🎯 **Returns, not levels** — the model predicts the next-day **log-return** and
  reconstructs a price. This removes the level-extrapolation trap that made naive
  price-regressors blow up in bull markets, and makes the naive comparison *fair*.
- 🥊 **Four-way honest contest** — Bi-LSTM vs. **LightGBM** vs. **ARIMA(1,1,1)** vs.
  **naive persistence**, all scored on the *same* test days.
- 📈 **Calibrated uncertainty** — an 80% prediction interval from **MC-dropout +
  return-residual noise**, and we *measure* whether it is actually calibrated.
- 🔒 **Zero leakage** — scaler fit on train only; every feature is causal; the
  deployable model is never scored. Enforced by unit tests.
- 🔁 **Walk-forward validation** across 4 sequential market regimes, not one split.
- 💎 **AURUM AI dashboard** — a premium dark/gold Streamlit app with interactive
  Plotly charts, live inference, a what-if sensitivity simulator, downloads, and
  honest banners everywhere.

---

## 📈 Results at a glance

<!-- RESULTS_TABLE_START -->
Aggregate across 4 expanding walk-forward windows (2009 → 2026), all scored on the
same test days:

| Model | MAE ($) | RMSE ($) | MAPE | Directional acc. | Beats naive? |
|---|---|---|---|---|---|
| 🧠 LSTM (Bi) | 14.20 | 22.45 | 0.76% | 50.9% | **1 / 4 windows** |
| 🌳 LightGBM | 15.01 | 23.30 | 0.81% | 51.0% | 0 / 4 windows |
| 📐 ARIMA(1,1,1) | 14.14 | 22.41 | 0.76% | 47.0% | 0 / 4 windows |
| 🎯 **Naive persistence** | **14.11** | **22.40** | **0.75%** | **47.3%** | — |

**80% prediction-interval coverage: 87.9%** (target 80% — well-calibrated, mildly
conservative). Switching the target to log-returns is what makes this a *fair*
contest: the LSTM’s aggregate MAE went from **~$243** (old price-level model, up to
**24× worse** than naive in a bull market) to **$14.20 — statistically tied with
naive**, and it even edges naive in the 2022–2026 window.
<!-- RESULTS_TABLE_END -->

> 🧾 **The honest takeaway:** daily gold prices are extremely close to a random
> walk, so a one-day-persistence baseline is a very hard bar to clear — and *three
> independent methods* (a Bi-LSTM, gradient-boosted trees and ARIMA) all fail to
> clear it. Directional accuracy hovers near 50% (a coin flip). Reporting this
> plainly is worth more than any inflated headline. **The model’s useful output is
> its calibrated interval, not its point.**

Full numbers: [`results/metrics_report.md`](results/metrics_report.md) ·
per-window detail: [`results/evaluation_log.md`](results/evaluation_log.md).

![Walk-forward fit](results/plots/walk_forward_windows.png)

---

## 🗂️ Data sources (all free, no API key)

| Series | Source | Notes |
|---|---|---|
| 🪙 Gold OHLCV | Yahoo Finance `GC=F` | COMEX gold **futures** (not spot XAU/USD) |
| 🛢️ Crude oil | Yahoo Finance `CL=F` | WTI front-month |
| 💵 USD Index (DXY) | Yahoo Finance `DX-Y.NYB` | ICE US Dollar Index |
| 📉 10Y real interest rate | FRED `DFII10` | *fallback:* US Treasury real yield curve |
| 🔥 10Y inflation expectations | FRED `T10YIE` | *fallback:* Treasury nominal 10Y − real 10Y |
| 😨 Market volatility (fear) | FRED `VIXCLS` | *fallback:* Yahoo `^VIX` |

The merged dataset is validated (range, calendar-gap, NaN/inf checks) before
modelling, and the checks **gate** the pipeline:
[`data/data_validation_report.md`](data/data_validation_report.md).

---

## 🏗️ Project structure

```text
Gold_Forecast_Results/
├── data/
│   ├── raw/                        # untouched downloads (cached)
│   ├── processed/gold_dataset.csv  # cleaned, merged, validated dataset
│   └── data_validation_report.md   # automated sanity checks + gate
├── src/
│   ├── config.py                   # single source of truth (paths + hyper-params)
│   ├── data_pipeline.py            # download → clean → merge → validate
│   ├── feature_engineering.py      # 19 causal features (returns, indicators, macro)
│   ├── model.py                    # the (Bi)LSTM + windowing + MC-dropout (defined ONCE)
│   ├── baselines.py                # naive · ARIMA · LightGBM
│   ├── evaluate.py                 # metrics + directional accuracy
│   ├── train.py                    # walk-forward, four-way contest, reports
│   └── forecast.py                 # day-1 model output + labelled heuristic tail
├── tests/test_pipeline.py          # 12 tests: leakage, metrics, features, round-trips
├── models/saved_models/            # gold_lstm.pt + scaler.joblib
├── results/                        # metrics, logs, plots, forecast, walk-forward JSON
├── app.py                          # AURUM AI Streamlit dashboard
├── requirements.txt · requirements-dev.txt · pyproject.toml
├── LICENSE · CONTRIBUTING.md · .env.example
└── README.md
```

---

## 🚀 Quickstart

```bash
pip install -r requirements.txt

python src/data_pipeline.py   # 1️⃣  build & validate data/processed/gold_dataset.csv
python src/train.py           # 2️⃣  walk-forward four-way contest + final forecast model
python src/forecast.py        # 3️⃣  next-day model output (+80% interval) + heuristic tail

streamlit run app.py          # 4️⃣  AURUM AI dashboard (dark, gold-accented, interactive)
```

```bash
pytest -q                     # run the test suite (leakage / metrics / features)
```

> 💡 Review [`data/data_validation_report.md`](data/data_validation_report.md)
> after step 1 — it gates modelling. Raw downloads are cached in `data/raw/`;
> delete them for a clean re-pull. Every knob is overridable via env (`GOLD_*`)
> or `.env` — see [`.env.example`](.env.example).

---

## 🧠 Model architecture

A **Bidirectional LSTM** (PyTorch), defined once in
[`src/model.py`](src/model.py) and imported everywhere:

- Target = **next-day log-return**; price reconstructed as `Cₜ = Cₜ₋₁ · e^r̂`.
- 2× stacked bidirectional LSTM (64 hidden/direction) → dropout → dense head.
- Trained with Adam + early stopping on a held-out validation tail.
- **StandardScaler fit on the training window only** (no leakage).
- **Uncertainty** = MC-dropout (epistemic) ⊕ return-residual std (aleatoric,
  the dominant term) → an 80% interval whose coverage we report.

Walk-forward windows exist purely for **honest out-of-sample measurement**; a
separate model, fit on *all* data, is what gets saved for forecasting and is
**never scored**.

---

## 🔍 Why you can trust these numbers

| Guarantee | How it’s enforced |
|---|---|
| Scaler never sees test data | Fit on `data[:train_end]` only · `tests/…::test_scaler_fit_on_train_only` |
| No feature looks ahead | Rolling/lag/causal-EWMA only · `…::test_feature_row_is_causal` |
| No look-ahead in sequences | `…::test_sequences_do_not_leak_future` |
| Deployable model isn’t scored | Trained on all data *after* walk-forward, used only to forecast |
| Baseline always shown | Naive persistence reported next to every model, every window |
| Reproducible | Fixed seeds; deterministic pipeline; pinned deps |

---

## 🖥️ The AURUM AI dashboard

Eight sections, premium dark/gold fintech styling:

**Overview** (hero + honest verdict) · **Live Inference** (cached model, next-day
prediction + latency) · **Dataset Explorer** (date filter, per-column stats, CSV
export) · **Features** (definitions + correlation heatmap) · **Model** (architecture
+ trust guarantees) · **Walk-Forward** (interactive per-window metrics) ·
**Forecast** (interval band + what-if sensitivity simulator + download) ·
**Reports & Downloads** (verbatim markdown + one-click exports).

---

## 🧭 Limitations (read these)

- **Not financial advice.** The point forecast does not reliably beat naive; do
  not trade on it.
- **Daily horizon is nearly unpredictable.** Macro drivers matter over *months*,
  not the next day — which is exactly why the honest result is what it is.
- **Days 2+ of the forecast are a heuristic**, not a learned multi-step model
  (non-target features are held constant). They are labelled as such everywhere.
- Gold series is **COMEX futures (GC=F)**, not spot XAU/USD (small basis/roll
  differences).

---

## 🗺️ Roadmap

- [ ] Weekly / monthly horizon where macro features may carry real signal.
- [ ] Directional **classification** head (the metric that matters for trading).
- [ ] More baselines (Theta, ETS) and a GARCH volatility model.
- [ ] Quantile-loss training as an alternative to MC-dropout intervals.
- [ ] Dockerfile + Streamlit Cloud deployment.

---

## 📜 License

MIT — see [`LICENSE`](LICENSE). **Not financial advice.**
