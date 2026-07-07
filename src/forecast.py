"""
forecast.py
===========
Generates a short future gold-price projection from the trained LSTM, with a
calibrated uncertainty band — and an honesty boundary that never blurs.

Because the model now predicts the next-day **log-return**, the price path is
reconstructed multiplicatively (``C_t = C_{t-1} * exp(r_hat)``), and the interval
widens with horizon like a random walk (std ∝ √h).

Two clearly separated products
------------------------------
  * MODEL OUTPUT (day 1) — every input feature is real observed history, so this
    is the model's one genuine prediction. Reported with an 80% interval built
    from MC-dropout (epistemic) + return-residual noise (aleatoric, dominant).

  * HEURISTIC PROJECTION (days 2..N) — a roll-forward that HOLDS every non-target
    feature constant at its last observed value. The model was never trained to
    forecast oil/USD/macro inputs, so inventing them would be fabrication. These
    days are labelled a heuristic everywhere and the band widens with √h.

Run
---
    python src/forecast.py            # default horizon from config
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd

from config import CFG, PROCESSED, MODELS_DIR, RESULTS_DIR, PLOTS_DIR, ROOT, TARGET_RETURN
from feature_engineering import feature_matrix, FEATURE_COLUMNS
from model import load_deployed, mc_dropout_predict, get_device

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("forecast")

Z80 = 1.2815515594
GOLD_COL = "Gold_close"
RET_IDX = FEATURE_COLUMNS.index(TARGET_RETURN)  # column that carries the log-return


def forecast(horizon: int = None) -> pd.DataFrame:
    horizon = horizon or CFG.horizon
    if not (MODELS_DIR / "gold_lstm.pt").exists():
        raise SystemExit("No saved model. Run src/train.py first.")

    device = get_device()
    df = pd.read_csv(PROCESSED, index_col="Date", parse_dates=True)
    feat, close = feature_matrix(df)
    model, scalers, ckpt = load_deployed(MODELS_DIR, map_location=str(device))
    model.to(device)
    seq_len = ckpt["seq_len"]
    resid_std = float(ckpt.get("resid_std", float(feat[TARGET_RETURN].std())))

    data = feat.to_numpy(np.float64)
    scaled = scalers.transform_X(data[None])[0]          # (rows, n_features)
    window = scaled[-seq_len:].copy()
    last_actual = float(close.iloc[-1])

    # --- Day 1: genuine model output + calibrated 80% interval ---------------
    m_scaled, s_scaled = mc_dropout_predict(model, window[None], device, samples=CFG.mc_samples)
    ret1 = float(scalers.inverse_y(m_scaled)[0])
    epistemic = float(s_scaled[0] * scalers.target.scale_[0])
    total_std = float(np.hypot(epistemic, resid_std))

    day1 = last_actual * np.exp(ret1)
    preds = [day1]
    lows = [last_actual * np.exp(ret1 - Z80 * total_std)]
    highs = [last_actual * np.exp(ret1 + Z80 * total_std)]
    kinds = ["MODEL OUTPUT"]

    # --- Days 2..N: heuristic roll-forward, non-target features held constant -
    price = day1
    next_ret = ret1
    for h in range(2, horizon + 1):
        new_row = window[-1].copy()
        # advance the log-return feature (scaled with the feature scaler), hold rest
        new_row[RET_IDX] = (next_ret - scalers.feature.mean_[RET_IDX]) / scalers.feature.scale_[RET_IDX]
        window = np.vstack([window[1:], new_row])
        m_scaled, _ = mc_dropout_predict(model, window[None], device, samples=CFG.mc_samples)
        next_ret = float(scalers.inverse_y(m_scaled)[0])
        price = price * np.exp(next_ret)
        band = Z80 * total_std * np.sqrt(h)              # random-walk widening
        preds.append(price)
        lows.append(price * np.exp(-band))
        highs.append(price * np.exp(band))
        kinds.append("HEURISTIC (features held constant)")

    future_dates = pd.bdate_range(feat.index[-1] + pd.Timedelta(days=1), periods=horizon)
    out = pd.DataFrame({"Predicted_Gold": np.round(preds, 2),
                        "Lower_80": np.round(lows, 2),
                        "Upper_80": np.round(highs, 2),
                        "Type": kinds}, index=future_dates)
    out.index.name = "Date"
    out.to_csv(RESULTS_DIR / "future_forecast.csv")

    log.info("Last observed close: %.2f on %s", last_actual, feat.index[-1].date())
    log.info("Day-1 MODEL OUTPUT: %.2f  (80%% CI %.2f–%.2f)", day1, lows[0], highs[0])
    log.info("Days 2-%d are HEURISTIC (non-target features held constant).", horizon)

    _plot(close, out, last_actual)
    _write_report(feat, close, out, last_actual, day1, lows[0], highs[0])
    return out


def _plot(close, out, last_actual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hist = close.iloc[-180:]
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(hist.index, hist.values, label="Observed gold close", color="#f2ca50")
    ax.fill_between(out.index, out["Lower_80"], out["Upper_80"], color="#4fc3f7",
                    alpha=0.15, label="80% interval")
    d1 = out.iloc[:1]
    ax.plot([close.index[-1], d1.index[0]], [last_actual, d1["Predicted_Gold"].iloc[0]],
            "o-", color="#2ca02c", label="Day-1 MODEL OUTPUT (real inputs)")
    ax.plot(out.index, out["Predicted_Gold"], ":", marker="x", color="#d62728",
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


def _write_report(feat, close, out, last_actual, day1, lo1, hi1):
    lines = ["# Future Forecast\n",
             f"_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n",
             f"- Last observed gold close: **{last_actual:.2f}** on "
             f"**{feat.index[-1].date()}**\n",
             "## Day 1 — genuine model output\n",
             "The model's only true prediction is the **next trading day**, because every "
             "input feature for it is real observed history:\n\n"
             f"> **{day1:.2f}** &nbsp; (80% interval **{lo1:.2f} – {hi1:.2f}**, "
             f"{(day1 / last_actual - 1) * 100:+.2f}% vs last close)\n",
             "> ℹ️ The model now predicts the next-day **log-return** and reconstructs a "
             "price, so its point forecast sits sensibly next to the last close rather than "
             "regressing toward a stale training range. Even so, walk-forward evaluation "
             "shows it does **not** reliably beat the naive baseline (predict tomorrow = "
             "today) — so the interval, not the point, is the honest takeaway here.\n",
             "## Days 2–{} — HEURISTIC, not a learned forecast\n".format(len(out)),
             "To step beyond day 1 the model would need future values of oil, the USD index, "
             "real rates, inflation expectations and VIX — which it was never trained to "
             "produce. Rather than **invent** those with made-up correlation rules, this "
             "roll-forward **holds every non-target feature constant** at its last observed "
             "value and widens the interval like a random walk (∝ √h). It is a mechanical "
             "extrapolation, explicitly labelled a heuristic. **Do not read days 2+ as a "
             "model forecast.**\n",
             out.to_markdown()]
    (RESULTS_DIR / "future_forecast_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote future_forecast_report.md")


if __name__ == "__main__":
    forecast()
