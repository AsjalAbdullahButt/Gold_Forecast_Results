"""
train.py
========
Trains and evaluates the forecaster **honestly**, now as a four-way contest:

    LSTM (Bi)  ·  LightGBM  ·  ARIMA(1,1,1)  ·  Naive persistence

Principles (unchanged, strengthened)
------------------------------------
  * The model predicts the next-day **log-return**, not the price level, so it can
    no longer be trapped inside its training range (the core fix in this refactor).
  * Scalers are fit on the TRAINING window only — never on test data.
  * Every model is scored on the **same** test days, next to the naive baseline.
  * Directional accuracy is first-class; MAE/MAPE alone hide it.
  * Walk-forward across N expanding windows exposes the model to distinct regimes
    (2008, 2020, 2022, 2025-26) rather than one lucky split.
  * The deployed LSTM also reports an 80% prediction interval via MC-dropout, and
    we measure whether that interval is actually calibrated.

Run
---
    python src/train.py
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import joblib

from config import CFG, PROCESSED, MODELS_DIR, RESULTS_DIR, PLOTS_DIR, ROOT
from feature_engineering import feature_matrix, FEATURE_COLUMNS
from model import (GoldLSTM, make_sequences, fit_scalers, fit, predict,
                   mc_dropout_predict, reconstruct_price, set_seed, get_device)
from evaluate import compute_metrics, naive_directional_accuracy, Metrics, METRICS_HEADER
import baselines

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("train")

LSTM_NAME = "LSTM (Bi)" if CFG.bidirectional else "LSTM"
MODEL_ORDER = [LSTM_NAME, "LightGBM", "ARIMA(1,1,1)", "Naive persistence"]
Z80 = 1.2815515594  # z for an 80% central interval

DEVICE = get_device()
set_seed(CFG.seed)


# --------------------------------------------------------------------------- #
# One LSTM train/eval pass on a given split (returns-based)
# --------------------------------------------------------------------------- #
def lstm_eval_window(features: np.ndarray, close: np.ndarray,
                     train_end: int, test_end: int):
    """
    Fit the LSTM on [:train_end], predict next-day returns on [train_end:test_end].
    Returns (pred_price, prev_close, actual_close, band) where band holds the
    MC-dropout 80% price interval for calibration checking.
    """
    # -- sequences (target = next-day log-return) ------------------------------
    train_win = make_sequences(features[:train_end], close[:train_end], CFG.seq_len)
    test_win = make_sequences(features[train_end - CFG.seq_len:test_end],
                              close[train_end - CFG.seq_len:test_end], CFG.seq_len)

    # -- scalers fit on TRAIN ONLY --------------------------------------------
    scalers = fit_scalers(features[:train_end], train_win.y)
    Xtr, ytr = scalers.transform_X(train_win.X), scalers.transform_y(train_win.y)
    Xte = scalers.transform_X(test_win.X)

    # -- train ----------------------------------------------------------------
    model = GoldLSTM.from_config(features.shape[1], CFG).to(DEVICE)
    fit(model, Xtr, ytr, CFG, DEVICE)

    # -- point prediction (reconstruct price from predicted return) -----------
    ret_hat = scalers.inverse_y(predict(model, Xte, DEVICE))
    pred_price = reconstruct_price(test_win.prev_close, ret_hat)

    # -- aleatoric noise: std of TRAIN return residuals (the dominant term) ----
    train_ret_pred = scalers.inverse_y(predict(model, Xtr, DEVICE))
    aleatoric = float(np.std(train_win.y - train_ret_pred))

    # -- MC-dropout epistemic spread + aleatoric -> calibrated 80% interval ----
    m_scaled, s_scaled = mc_dropout_predict(model, Xte, DEVICE, samples=CFG.mc_samples)
    ret_mean = scalers.inverse_y(m_scaled)
    epistemic = s_scaled * scalers.target.scale_[0]
    total_std = np.sqrt(epistemic ** 2 + aleatoric ** 2)  # aleatoric dominates
    lo = reconstruct_price(test_win.prev_close, ret_mean - Z80 * total_std)
    hi = reconstruct_price(test_win.prev_close, ret_mean + Z80 * total_std)
    coverage = float(((test_win.actual_close >= lo) & (test_win.actual_close <= hi)).mean())

    return pred_price, test_win.prev_close, test_win.actual_close, coverage


def _metrics_for(actual, pred, prev, is_naive=False, full_series=None) -> Metrics:
    m = compute_metrics(actual, pred, prev)
    if is_naive:
        # Fair directional score for a random walk: yesterday's move predicts today.
        dir_ = naive_directional_accuracy(full_series)
        m = Metrics(m.mae, m.rmse, m.mape, dir_, m.n)
    return m


# --------------------------------------------------------------------------- #
# Walk-forward driver over ALL models
# --------------------------------------------------------------------------- #
def walk_forward(features: np.ndarray, close: np.ndarray, dates: pd.DatetimeIndex):
    n = len(features)
    first_train = int(n * (1 / (CFG.n_windows + 1)))
    fold = (n - first_train) // CFG.n_windows

    results, plots = [], []
    for k in range(CFG.n_windows):
        train_end = first_train + k * fold
        test_end = train_end + fold if k < CFG.n_windows - 1 else n
        log.info("Window %d/%d | train[:%d] (%s..%s)  test[%d:%d] (%s..%s)",
                 k + 1, CFG.n_windows, train_end, dates[0].date(), dates[train_end - 1].date(),
                 train_end, test_end, dates[train_end].date(), dates[test_end - 1].date())

        # LSTM
        pred_lstm, prev, actual, coverage = lstm_eval_window(features, close, train_end, test_end)
        # Baselines on identical test days
        pred_naive = baselines.naive_predict(close, train_end, test_end)
        pred_arima = baselines.arima_predict(close, train_end, test_end)
        pred_lgbm = baselines.lgbm_predict(features, close, train_end, test_end, start=CFG.seq_len,
                                           seed=CFG.seed)

        # full price series for the fair naive-directional test (needs t-2..)
        full = close[train_end - 2:test_end]

        window_models = {
            LSTM_NAME: _metrics_for(actual, pred_lstm, prev),
            "LightGBM": _metrics_for(actual, pred_lgbm, prev),
            "ARIMA(1,1,1)": _metrics_for(actual, pred_arima, prev),
            "Naive persistence": _metrics_for(actual, pred_naive, prev, is_naive=True, full_series=full),
        }
        naive_mae = window_models["Naive persistence"].mae
        for name, m in window_models.items():
            tag = "" if name == "Naive persistence" else (
                "  ✅ beats naive" if m.mae < naive_mae else "  ❌ loses to naive")
            log.info("  %-18s MAE %8.2f  MAPE %6.2f%%  dir %.1f%%%s",
                     name, m.mae, m.mape, m.directional_accuracy, tag)
        log.info("  LSTM 80%% interval coverage: %.1f%% (target 80%%)", coverage * 100)

        results.append({
            "window": k + 1,
            "train_end_date": str(dates[train_end - 1].date()),
            "test_start_date": str(dates[train_end].date()),
            "test_end_date": str(dates[test_end - 1].date()),
            "n": int(len(actual)),
            "lstm_interval_coverage_80": coverage,
            "models": {name: m.as_dict() for name, m in window_models.items()},
            "beats_naive_mae": {name: bool(window_models[name].mae < naive_mae)
                                for name in MODEL_ORDER if name != "Naive persistence"},
        })
        plots.append({"dates": dates[train_end:test_end], "actual": actual,
                      "lstm": pred_lstm, "naive": pred_naive, "window": k + 1})
    return results, plots


# --------------------------------------------------------------------------- #
# Final deployable model — trained on ALL data (never scored, only forecasts)
# --------------------------------------------------------------------------- #
def train_final_model(features: np.ndarray, close: np.ndarray):
    win = make_sequences(features, close, CFG.seq_len)
    scalers = fit_scalers(features, win.y)
    X, y = scalers.transform_X(win.X), scalers.transform_y(win.y)

    model = GoldLSTM.from_config(features.shape[1], CFG).to(DEVICE)
    fit(model, X, y, CFG, DEVICE)

    # Aleatoric return-noise std (dominant term for the forecast interval).
    ret_pred = scalers.inverse_y(predict(model, X, DEVICE))
    resid_std = float(np.std(win.y - ret_pred))

    torch.save({"state_dict": model.state_dict(),
                "n_features": features.shape[1],
                "seq_len": CFG.seq_len,
                "features": FEATURE_COLUMNS,
                "resid_std": resid_std,
                "config": CFG.as_dict()},
               MODELS_DIR / "gold_lstm.pt")
    joblib.dump(scalers, MODELS_DIR / "scaler.joblib")
    log.info("Final forecast model (trained on ALL data) saved -> gold_lstm.pt + scaler.joblib")


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _mean(results, name, key):
    return float(np.mean([r["models"][name][key] for r in results]))


def plot_windows(plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(plots), 1, figsize=(14, 3 * len(plots)), squeeze=False)
    for ax, pl in zip(axes[:, 0], plots):
        ax.plot(pl["dates"], pl["actual"], label="Actual", lw=1.4, color="#f2ca50")
        ax.plot(pl["dates"], pl["lstm"], label="LSTM predicted", lw=1.0, ls="--", color="#4fc3f7")
        ax.plot(pl["dates"], pl["naive"], label="Naive", lw=0.8, ls=":", color="#99907c")
        ax.set_title(f"Walk-forward window {pl['window']} "
                     f"({pl['dates'][0].date()} → {pl['dates'][-1].date()})", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.set_ylabel("Gold $/oz", fontsize=8)
    fig.tight_layout()
    out = PLOTS_DIR / "walk_forward_windows.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    log.info("Saved walk-forward plot -> %s", out.relative_to(ROOT))


def write_evaluation_log(results):
    lines = ["# Walk-Forward Evaluation Log\n",
             f"_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n",
             "Each window trains on all data up to `train_end` and tests on the next "
             "contiguous block — exposing every model to different market regimes in "
             "sequence. All four models are scored on the **same** test days.\n"]
    for r in results:
        lines.append(f"## Window {r['window']} — test {r['test_start_date']} → "
                     f"{r['test_end_date']}  (N={r['n']})\n")
        lines.append(METRICS_HEADER)
        for name in MODEL_ORDER:
            m = r["models"][name]
            lines.append(f"| {name} | {m['mae']:.2f} | {m['rmse']:.2f} | {m['mape']:.2f}% | "
                         f"{m['directional_accuracy']:.1f}% | {m['n']} |")
        winners = [n for n in MODEL_ORDER if n != "Naive persistence" and r["beats_naive_mae"][n]]
        verdict = ("✅ " + ", ".join(winners) + " beat naive on MAE"
                   if winners else "❌ no model beats naive on MAE")
        lines.append(f"\n**{verdict}.** LSTM 80% interval coverage: "
                     f"{r['lstm_interval_coverage_80'] * 100:.1f}% (target 80%).\n")
    (RESULTS_DIR / "evaluation_log.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote evaluation_log.md")


def write_metrics_report(results):
    naive_mae = _mean(results, "Naive persistence", "mae")
    total_wins = sum(sum(r["beats_naive_mae"].values()) for r in results)
    total_chances = sum(len(r["beats_naive_mae"]) for r in results)
    mean_cov = float(np.mean([r["lstm_interval_coverage_80"] for r in results]))

    lines = ["# Metrics Report — Models vs. Naive Baseline\n",
             f"_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n",
             "> **Rule of this project:** the naive persistence baseline is reported next "
             "to every model, every time. A model that does not beat it is not adding "
             "value, and we say so plainly.\n",
             "## Aggregate across all walk-forward windows\n",
             METRICS_HEADER]
    for name in MODEL_ORDER:
        lines.append(f"| **{name}** | {_mean(results, name, 'mae'):.2f} | "
                     f"{_mean(results, name, 'rmse'):.2f} | {_mean(results, name, 'mape'):.2f}% | "
                     f"{_mean(results, name, 'directional_accuracy'):.1f}% | — |")
    lines.append("")

    per_model = []
    for name in MODEL_ORDER:
        if name == "Naive persistence":
            continue
        wins = sum(r["beats_naive_mae"][name] for r in results)
        per_model.append(f"- **{name}** beats naive on MAE in **{wins}/{len(results)}** windows.")
    lines.append("\n".join(per_model))
    lines.append("")

    if total_wins == 0:
        lines.append("**No model beats the naive baseline on price error, in any window.** "
                     "This is the honest result. Daily gold prices are close to a random walk, "
                     "so a one-day persistence baseline is a very strong competitor. Three "
                     "independent methods — a Bi-LSTM, gradient-boosted trees and ARIMA — all "
                     "fail to clear it. Reporting this transparently is the whole point of the "
                     "pipeline. Directional accuracy hovering near 50% confirms there is no "
                     "exploitable next-day signal at this horizon.\n")
    else:
        lines.append(f"Some models beat naive in {total_wins}/{total_chances} model-windows. "
                     "Beating a random walk on daily gold is extremely hard, so treat any edge "
                     "with caution and weight the directional accuracy, which is what matters "
                     "for trading a direction.\n")
    lines.append(f"**Uncertainty calibration:** the LSTM's 80% prediction interval covered "
                 f"**{mean_cov * 100:.1f}%** of actual outcomes on average (target 80%).\n")
    lines.append("See `evaluation_log.md` for per-window detail and "
                 "`plots/walk_forward_windows.png` for the fit in each window.\n")
    (RESULTS_DIR / "metrics_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote metrics_report.md")


# --------------------------------------------------------------------------- #
def main():
    if not PROCESSED.exists():
        raise SystemExit("Processed dataset not found. Run src/data_pipeline.py first.")
    df = pd.read_csv(PROCESSED, index_col="Date", parse_dates=True)
    log.info("Loaded processed dataset: %d rows, %s..%s",
             len(df), df.index.min().date(), df.index.max().date())

    X, close_s = feature_matrix(df)
    features = X.to_numpy(np.float64)
    close = close_s.to_numpy(np.float64)
    dates = X.index
    log.info("Features: %d rows × %d features (target = next-day log-return).",
             len(features), features.shape[1])

    results, plots = walk_forward(features, close, dates)
    log.info("Training final deployable LSTM on all %d rows ...", len(features))
    train_final_model(features, close)

    plot_windows(plots)
    write_evaluation_log(results)
    write_metrics_report(results)
    (RESULTS_DIR / "walk_forward_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    log.info("Training + evaluation complete.")


if __name__ == "__main__":
    main()
