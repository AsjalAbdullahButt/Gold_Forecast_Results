# 🪙 Gold Price Forecasting — Honestly Evaluated

An end-to-end pipeline that forecasts daily gold prices with a Bidirectional LSTM
and — crucially — **measures itself against a naive baseline every single time**.
The goal here is a *trustworthy* result, not an impressive-looking accuracy number.

[![Python](https://img.shields.io/badge/Python-3.14-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](#-license)

---

## ✨ Highlights

- 📥 **Automated data pipeline** — pulls gold, oil, USD index and three macro
  drivers, cleans, merges and **validates** them before any modelling.
- 🧠 **Macro-aware features** — real interest rates, inflation expectations and
  market volatility (VIX), the factors gold is most reliably linked to.
- 🔒 **No data leakage** — the scaler is fit on training data only, then applied
  to the test set.
- 📊 **Naive baseline everywhere** — every model result is printed next to a
  random-walk persistence baseline (predict *tomorrow = today*).
- 🧭 **Directional accuracy** — a first-class metric, because MAE/MAPE alone never
  tell you whether the model got the up/down call right.
- 🔁 **Walk-forward validation** — evaluated across 4 sequential market regimes,
  not a single lucky split.
- 🔮 **Honest forecasting** — the forecaster emits exactly one genuine model day;
  anything beyond it is clearly labelled a heuristic, never dressed up as learned.

---

## 📈 Results at a glance

| Model | MAE | MAPE | Directional acc. | Beats naive? |
|---|---|---|---|---|
| 🧠 LSTM (walk-forward mean) | ~$243 | ~10% | ~47% | ❌ |
| 🎯 **Naive persistence baseline** | **~$14** | **~0.75%** | **~47%** | — |

> 🧾 **The honest takeaway:** daily gold prices are extremely close to a random
> walk, so a one-day-persistence baseline is a very hard bar to clear — and the
> LSTM does not clear it. That is the finding, reported plainly. A pipeline that
> measures the right thing and tells the truth (even when the truth is "the model
> doesn't help") is worth far more than an inflated headline.

Full numbers: [`results/metrics_report.md`](results/metrics_report.md) ·
per-window detail: [`results/evaluation_log.md`](results/evaluation_log.md).

---

## 🗂️ Data sources (all free, no API key)

| Series | Source | Notes |
|---|---|---|
| 🪙 Gold OHLCV | Yahoo Finance `GC=F` | COMEX gold futures, daily, through today |
| 🛢️ Crude oil | Yahoo Finance `CL=F` | WTI front-month |
| 💵 USD Index (DXY) | Yahoo Finance `DX-Y.NYB` | ICE US Dollar Index |
| 📉 10Y real interest rate | FRED `DFII10` | *fallback:* US Treasury real yield curve |
| 🔥 10Y inflation expectations | FRED `T10YIE` | *fallback:* Treasury nominal 10Y − real 10Y |
| 😨 Market volatility (fear) | FRED `VIXCLS` | *fallback:* Yahoo `^VIX` |

FRED occasionally rate-limits by IP; the pipeline **automatically falls back** to
the equivalent primary source (US Treasury / Yahoo) and produces identical data.
The merged dataset is validated — range checks, calendar-gap checks, NaN/inf
checks — before modelling, and the checks act as a gate:
[`data/data_validation_report.md`](data/data_validation_report.md).

---

## 🏗️ Project structure

```text
Gold_Forecast_Results/
├── data/
│   ├── raw/                        # untouched downloads
│   ├── processed/gold_dataset.csv  # cleaned, merged, validated dataset
│   └── data_validation_report.md   # automated sanity checks + gate
├── src/
│   ├── data_pipeline.py            # download → clean → merge → validate
│   ├── feature_engineering.py      # leakage-free features (past info only)
│   ├── evaluate.py                 # naive baseline + directional accuracy
│   ├── train.py                    # LSTM + walk-forward validation
│   └── forecast.py                 # model output vs. labelled heuristic
├── models/saved_models/            # gold_lstm.pt + scaler.joblib
├── results/
│   ├── plots/                      # validation, walk-forward, forecast
│   ├── metrics_report.md           # model vs. naive, aggregate
│   └── evaluation_log.md           # model vs. naive, per window
├── notebooks/                      # optional exploration only
├── README.md
└── requirements.txt
```

---

## 🚀 Quickstart

```bash
pip install -r requirements.txt

python src/data_pipeline.py   # 1️⃣  build & validate data/processed/gold_dataset.csv
python src/train.py           # 2️⃣  walk-forward evaluation + final forecast model
python src/forecast.py        # 3️⃣  next-day model output + labelled heuristic roll-forward

streamlit run app.py          # 4️⃣  AURUM AI web dashboard (dark, gold-accented UI)
```

> 💡 Review [`data/data_validation_report.md`](data/data_validation_report.md)
> after step 1 — it gates modelling. Raw downloads are cached in `data/raw/`;
> delete them for a clean re-pull.

---

## 🧠 Model architecture

A **Bidirectional LSTM** built in PyTorch:

- 2× stacked bidirectional LSTM layers (64 hidden units each)
- Dropout (0.2) for regularisation
- Dense head (32 → ReLU → 1)
- Trained with Adam + early stopping on a held-out validation tail

Walk-forward windows exist purely for **honest out-of-sample measurement**; a
separate model, fit on *all* available data, is what gets saved for forecasting.

---

## 🔍 Reading the results honestly

- 🎯 **Directional accuracy ~47–51%** across every model and window = a coin flip.
- 📉 **2022–2026 window** is where the model struggles most visibly — it never
  followed gold's run to ~$5,300 (see `results/plots/walk_forward_windows.png`),
  the concrete cost of a model that regresses toward its training range in a new
  regime.
- 🔮 The **forecast** prints a next-day model value *and* says plainly not to trust
  it: the honest point estimate for tomorrow is the naive value (= last close).

If a future model version *does* beat the baseline — wonderful. It will be
measured the same way, against the same baseline, and reported the same way
whether the news is good or bad.

---

## 📦 Requirements

Python 3.14 · see [`requirements.txt`](requirements.txt) for pinned versions
(numpy, pandas, scikit-learn, torch, matplotlib).

---

## 📜 License

Released under the MIT License — feel free to use, adapt and build on it.
