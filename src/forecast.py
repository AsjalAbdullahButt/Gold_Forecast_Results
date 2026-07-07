"""
forecast.py
===========
Generates a short future gold-price projection from the trained LSTM.

IMPORTANT — honesty boundary
----------------------------
The model predicts the *next day's* gold price from the last 60 days of ALL
features. To roll it forward multiple days we would need future values for the
other features (oil, USD, macro rates, VIX) that the model has NOT learned to
forecast. Inventing those with hand-written correlation rules and presenting the
result as a learned forecast would be fabrication, so we do not do it.

This module keeps the two things strictly separate and labels them:

  * MODEL OUTPUT  — day-1 prediction, where every input feature is real, observed
    history. This is the only value the model genuinely produced.

  * HEURISTIC PROJECTION (days 2..N) — a naive roll-forward that HOLDS every
    non-target feature constant at its last observed value (no invented
    correlations). It is explicitly labelled a heuristic in the plot, the report
    and the CSV. It is not a learned multi-step forecast and should not be read
    as one.

Run
---
    python src/forecast.py            # default 15-day horizon
"""

from __future__ import annotations

import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import joblib

from feature_engineering import add_features, select_features, FEATURE_COLUMNS
from train import BiLSTM, SEQ_LEN, inverse_target

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "gold_dataset.csv"
MODELS_DIR = ROOT / "models" / "saved_models"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

HORIZON = 15

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("forecast")


def load_model():
    ckpt = torch.load(MODELS_DIR / "gold_lstm.pt", map_location="cpu", weights_only=False)
    model = BiLSTM(ckpt["n_features"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    return model, scaler, ckpt["n_features"]


def forecast(horizon: int = HORIZON):
    if not (MODELS_DIR / "gold_lstm.pt").exists():
        raise SystemExit("No saved model. Run src/train.py first.")

    df = pd.read_csv(PROCESSED, index_col="Date", parse_dates=True)
    feat = select_features(add_features(df))
    model, scaler, n_features = load_model()

    data = feat.to_numpy(np.float64)
    scaled = scaler.transform(data)
    window = scaled[-SEQ_LEN:].copy()

    # --- Day 1: genuine model output (all inputs are real, observed) ----------
    with torch.no_grad():
        next_scaled = model(torch.tensor(window[None], dtype=torch.float32)).item()
    day1 = float(inverse_target(scaler, np.array([next_scaled]), n_features)[0])
    last_actual = float(feat[FEATURE_COLUMNS[0]].iloc[-1])

    preds = [day1]
    kinds = ["MODEL OUTPUT"]

    # --- Days 2..N: heuristic roll-forward, other features HELD CONSTANT ------
    for _ in range(horizon - 1):
        new_row = window[-1].copy()      # hold every feature at last observed value
        new_row[0] = next_scaled         # except target, which we advance
        window = np.vstack([window[1:], new_row])
        with torch.no_grad():
            next_scaled = model(torch.tensor(window[None], dtype=torch.float32)).item()
        preds.append(float(inverse_target(scaler, np.array([next_scaled]), n_features)[0]))
        kinds.append("HEURISTIC (features held constant)")

    # future business-day dates
    future_dates = pd.bdate_range(feat.index[-1] + pd.Timedelta(days=1), periods=horizon)
    out = pd.DataFrame({"Predicted_Gold": np.round(preds, 2), "Type": kinds},
                       index=future_dates)
    out.index.name = "Date"
    out.to_csv(RESULTS_DIR / "future_forecast.csv")
    log.info("Last observed close: %.2f on %s", last_actual, feat.index[-1].date())
    log.info("Day-1 MODEL OUTPUT: %.2f", day1)
    log.info("Days 2-%d are HEURISTIC (non-target features held constant).", horizon)

    _plot(feat, out, last_actual)
    _write_report(feat, out, last_actual, day1)
    return out


def _plot(feat, out, last_actual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hist = feat[FEATURE_COLUMNS[0]].iloc[-180:]
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(hist.index, hist.values, label="Observed gold close", color="#1f77b4")
    # day 1 (model) vs days 2+ (heuristic), connected to last observed point
    d1 = out.iloc[:1]
    dh = out.iloc[0:]  # include day1 as anchor for the heuristic line
    ax.plot([feat.index[-1], d1.index[0]], [last_actual, d1["Predicted_Gold"].iloc[0]],
            "o-", color="#2ca02c", label="Day-1 MODEL OUTPUT (real inputs)")
    ax.plot(dh.index, dh["Predicted_Gold"], ":", marker="x", color="#d62728",
            label="HEURISTIC roll-forward (features held constant — NOT a learned forecast)")
    ax.set_title("Gold forecast — model output vs. clearly-labelled heuristic", fontsize=13)
    ax.set_ylabel("Gold $/oz")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = PLOTS_DIR / "future_forecast.png"
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    log.info("Saved forecast plot -> %s", out_path.relative_to(ROOT))


def _write_report(feat, out, last_actual, day1):
    lines = ["# Future Forecast\n",
             f"_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n",
             f"- Last observed gold close: **{last_actual:.2f}** on "
             f"**{feat.index[-1].date()}**\n",
             "## Day 1 — genuine model output\n",
             f"The model's only true prediction is the **next trading day**, because "
             f"every input feature for it is real observed history:\n\n"
             f"> **{day1:.2f}** (vs {last_actual:.2f} last close, "
             f"{(day1/last_actual-1)*100:+.2f}%)\n",
             "> ⚠️ **Do not trust this number.** As the walk-forward evaluation "
             "showed, this LSTM systematically **under-predicts during strong "
             "uptrends** and never beats the naive baseline. Gold has roughly "
             "doubled since 2024 into an extreme, historically rare regime, so the "
             "model — regressing toward more typical levels — prints a next-day "
             "value far below spot, which is not a plausible one-day move. The "
             f"honest point forecast for tomorrow is the **naive estimate = last "
             f"close = {last_actual:.2f}**, which this model does not beat. This "
             "section is kept only to show the model's genuine (poor) output, not "
             "as an actionable forecast.\n",
             "## Days 2–{} — HEURISTIC, not a learned forecast\n".format(len(out)),
             "To step beyond day 1 the model would need future values of oil, the "
             "USD index, real rates, inflation expectations and VIX — which it was "
             "never trained to produce. Rather than **invent** those with made-up "
             "correlation rules, this roll-forward "
             "**holds every non-target feature constant** at its last observed value. "
             "The result is a mechanical extrapolation, explicitly labelled a "
             "heuristic. **Do not read days 2+ as a model forecast.**\n",
             out.to_markdown()]
    (RESULTS_DIR / "future_forecast_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote future_forecast_report.md")


if __name__ == "__main__":
    forecast()
