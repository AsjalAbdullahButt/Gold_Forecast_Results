"""
train.py
========
Trains and evaluates the LSTM forecaster **honestly**:

  * Scaler is fit on the TRAINING window only, then applied to test (no leakage).
  * Every window reports the model *next to* the naive persistence baseline.
  * Directional accuracy is a first-class metric, not an afterthought.
  * Walk-forward validation runs across multiple expanding windows so we see
    consistency across market regimes (2008, 2020, 2022, 2025-26), not one split.

The model is a Bidirectional LSTM implemented in PyTorch (2 stacked bi-LSTM
layers + dropout + dense head). The focus of this project is honest evaluation
against a strong baseline, not the specific framework.

Run
---
    python src/train.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import joblib

from feature_engineering import add_features, select_features, TARGET, FEATURE_COLUMNS
from evaluate import (compute_metrics, naive_persistence, naive_directional_accuracy,
                      Metrics, METRICS_HEADER)

# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "gold_dataset.csv"
MODELS_DIR = ROOT / "models" / "saved_models"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
for _d in (MODELS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 60          # look-back window (trading days)
EPOCHS = 40
BATCH = 64
LR = 1e-3
N_WINDOWS = 4         # walk-forward windows
PATIENCE = 6          # early stopping
SEED = 42

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("train")

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class BiLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden, num_layers=2,
            batch_first=True, dropout=dropout, bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# --------------------------------------------------------------------------- #
# Sequence construction
# --------------------------------------------------------------------------- #
def make_sequences(scaled: np.ndarray, seq_len: int):
    """X[i] = rows i..i+seq_len-1 (all features); y[i] = target (col 0) at i+seq_len."""
    X, y = [], []
    for i in range(len(scaled) - seq_len):
        X.append(scaled[i:i + seq_len])
        y.append(scaled[i + seq_len, 0])
    return np.asarray(X, np.float32), np.asarray(y, np.float32)


def inverse_target(scaler: MinMaxScaler, scaled_target: np.ndarray, n_features: int):
    """Invert MinMax scaling for the target column (index 0) only."""
    dummy = np.zeros((len(scaled_target), n_features))
    dummy[:, 0] = scaled_target
    return scaler.inverse_transform(dummy)[:, 0]


# --------------------------------------------------------------------------- #
# One train/eval pass on a given split
# --------------------------------------------------------------------------- #
def train_eval_split(data: np.ndarray, train_end: int, test_end: int,
                     dates: pd.DatetimeIndex, window_id: int, save_final: bool = False):
    """
    data       : full feature matrix (unscaled), target in column 0
    train_end  : index where training data ends (exclusive)
    test_end   : index where this window's test data ends (exclusive)
    Returns (model_metrics, naive_metrics, plotting dict)
    """
    n_features = data.shape[1]

    # --- Fit scaler on TRAINING data ONLY (prevents test-set leakage) ---------
    scaler = MinMaxScaler()
    scaler.fit(data[:train_end])
    scaled = scaler.transform(data)

    # Build sequences within each region. The test region includes SEQ_LEN rows
    # of look-back that come from *before* train_end so the first test target is
    # predicted from real history, but those look-back rows were scaled with the
    # train-only scaler (still no target leakage).
    train_scaled = scaled[:train_end]
    test_scaled = scaled[train_end - SEQ_LEN:test_end]

    X_tr, y_tr = make_sequences(train_scaled, SEQ_LEN)
    X_te, y_te = make_sequences(test_scaled, SEQ_LEN)

    # carve a validation tail out of train for early stopping
    val_n = max(SEQ_LEN, int(len(X_tr) * 0.1))
    X_val, y_val = X_tr[-val_n:], y_tr[-val_n:]
    X_tr2, y_tr2 = X_tr[:-val_n], y_tr[:-val_n]

    model = BiLSTM(n_features).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    Xtr_t = torch.tensor(X_tr2, device=DEVICE)
    ytr_t = torch.tensor(y_tr2, device=DEVICE)
    Xval_t = torch.tensor(X_val, device=DEVICE)
    yval_t = torch.tensor(y_val, device=DEVICE)

    best_val, best_state, waited = float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            opt.zero_grad()
            pred = model(Xtr_t[idx])
            loss = loss_fn(pred, ytr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xval_t), yval_t).item()
        if vloss < best_val - 1e-6:
            best_val, best_state, waited = vloss, {k: v.cpu().clone()
                                                   for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    if best_state:
        model.load_state_dict(best_state)

    # --- Predict test window --------------------------------------------------
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(X_te, device=DEVICE)).cpu().numpy()

    pred = inverse_target(scaler, pred_scaled, n_features)
    actual = inverse_target(scaler, y_te, n_features)

    # previous-day actuals align with each target: target at absolute index
    # (train_end + i) has previous actual at (train_end + i - 1).
    test_abs_start = train_end            # absolute index of first test target
    prev = data[test_abs_start - 1:test_end - 1, 0]
    prev = prev[:len(actual)]
    test_dates = dates[test_abs_start:test_abs_start + len(actual)]

    model_m = compute_metrics(actual, pred, prev)

    # --- Naive persistence baseline on the SAME test targets ------------------
    naive_m = naive_persistence(prev, actual)
    # fair directional score for the random walk (momentum persistence)
    naive_dir = naive_directional_accuracy(data[test_abs_start - 2:test_end, 0])
    naive_m = Metrics(naive_m.mae, naive_m.rmse, naive_m.mape, naive_dir, naive_m.n)

    if save_final:
        model_path = MODELS_DIR / "gold_lstm.pt"
        torch.save({"state_dict": model.state_dict(),
                    "n_features": n_features,
                    "seq_len": SEQ_LEN,
                    "features": FEATURE_COLUMNS}, model_path)
        joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
        log.info("Saved final model -> %s and scaler.joblib", model_path.name)

    plot = {"dates": test_dates, "actual": actual, "pred": pred, "window": window_id}
    return model_m, naive_m, plot


def train_final_model(data: np.ndarray):
    """
    Fit the deployable forecast model on ALL available data.

    Unlike the walk-forward windows (which exist to measure honest out-of-sample
    error), this model is meant for actually forecasting the next day, so it must
    have seen the most recent price regime. The scaler is fit on the full dataset
    here — that is correct, because there is no held-out test set to leak into;
    this model is never scored, only used to project forward.
    """
    n_features = data.shape[1]
    scaler = MinMaxScaler().fit(data)
    scaled = scaler.transform(data)
    X, y = make_sequences(scaled, SEQ_LEN)

    val_n = max(SEQ_LEN, int(len(X) * 0.1))
    Xtr = torch.tensor(X[:-val_n], device=DEVICE); ytr = torch.tensor(y[:-val_n], device=DEVICE)
    Xval = torch.tensor(X[-val_n:], device=DEVICE); yval = torch.tensor(y[-val_n:], device=DEVICE)

    model = BiLSTM(n_features).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    best, best_state, waited = float("inf"), None, 0
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            opt.zero_grad(); loss_fn(model(Xtr[idx]), ytr[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xval), yval).item()
        if v < best - 1e-6:
            best, best_state, waited = v, {k: t.cpu().clone() for k, t in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    if best_state:
        model.load_state_dict(best_state)

    torch.save({"state_dict": model.state_dict(), "n_features": n_features,
                "seq_len": SEQ_LEN, "features": FEATURE_COLUMNS},
               MODELS_DIR / "gold_lstm.pt")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    log.info("Final forecast model (trained on ALL data) saved -> gold_lstm.pt")


# --------------------------------------------------------------------------- #
# Walk-forward driver
# --------------------------------------------------------------------------- #
def walk_forward(data: np.ndarray, dates: pd.DatetimeIndex):
    """
    Expanding-window walk-forward. We split the post-warmup timeline into
    N_WINDOWS+1 chunks; window k trains on everything up to chunk k and tests on
    chunk k+1. This exposes the model to distinct regimes in sequence.
    """
    n = len(data)
    # first training block must be large enough for sequences
    first_train = int(n * (1 / (N_WINDOWS + 1)))
    fold_size = (n - first_train) // N_WINDOWS

    results = []
    plots = []
    for k in range(N_WINDOWS):
        train_end = first_train + k * fold_size
        test_end = train_end + fold_size if k < N_WINDOWS - 1 else n
        log.info("Window %d/%d | train[:%d] (%s..%s) test[%d:%d] (%s..%s)",
                 k + 1, N_WINDOWS, train_end, dates[0].date(), dates[train_end - 1].date(),
                 train_end, test_end, dates[train_end].date(), dates[test_end - 1].date())
        # Walk-forward windows are for HONEST EVALUATION only; we never deploy a
        # window model (each has only seen data up to its cut-off). The forecast
        # model is trained separately on ALL data below.
        m, nv, pl = train_eval_split(data, train_end, test_end, dates, k + 1, save_final=False)
        log.info("  model  : MAE %.2f  MAPE %.2f%%  dir %.1f%%",
                 m.mae, m.mape, m.directional_accuracy)
        log.info("  naive  : MAE %.2f  MAPE %.2f%%  dir %.1f%%",
                 nv.mae, nv.mape, nv.directional_accuracy)
        results.append({
            "window": k + 1,
            "train_end_date": str(dates[train_end - 1].date()),
            "test_start_date": str(dates[train_end].date()),
            "test_end_date": str(dates[test_end - 1].date()),
            "model": m.as_dict(), "naive": nv.as_dict(),
            "model_beats_naive_mae": bool(m.mae < nv.mae),
        })
        plots.append(pl)
    return results, plots


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def plot_windows(plots: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(plots), 1, figsize=(14, 3 * len(plots)), squeeze=False)
    for ax, pl in zip(axes[:, 0], plots):
        ax.plot(pl["dates"], pl["actual"], label="Actual", lw=1.3, color="#ff7f0e")
        ax.plot(pl["dates"], pl["pred"], label="LSTM predicted", lw=1.1,
                ls="--", color="#2ca02c")
        ax.set_title(f"Walk-forward window {pl['window']}  "
                     f"({pl['dates'][0].date()} → {pl['dates'][-1].date()})", fontsize=10)
        ax.legend(fontsize=8)
        ax.set_ylabel("Gold $/oz", fontsize=8)
    fig.tight_layout()
    out = PLOTS_DIR / "walk_forward_windows.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    log.info("Saved walk-forward plot -> %s", out.relative_to(ROOT))


def write_evaluation_log(results: list[dict]):
    lines = ["# Walk-Forward Evaluation Log\n",
             f"_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n",
             "Each window trains on all data up to `train_end` and tests on the "
             "next contiguous block — exposing the model to different market "
             "regimes in sequence. The naive persistence baseline (predict "
             "tomorrow = today) is shown for the **same** test block every time.\n"]
    for r in results:
        m, nv = r["model"], r["naive"]
        verdict = "✅ model beats naive" if r["model_beats_naive_mae"] else "❌ model LOSES to naive"
        lines.append(f"## Window {r['window']} — test {r['test_start_date']} → {r['test_end_date']}\n")
        lines.append(METRICS_HEADER)
        lines.append(f"| LSTM | {m['mae']:.2f} | {m['rmse']:.2f} | {m['mape']:.2f}% | "
                     f"{m['directional_accuracy']:.1f}% | {m['n']} |")
        lines.append(f"| Naive persistence | {nv['mae']:.2f} | {nv['rmse']:.2f} | "
                     f"{nv['mape']:.2f}% | {nv['directional_accuracy']:.1f}% | {nv['n']} |")
        lines.append(f"\n**{verdict}** on MAE "
                     f"({m['mae']:.2f} vs {nv['mae']:.2f}).\n")
    (RESULTS_DIR / "evaluation_log.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote evaluation_log.md")


def write_metrics_report(results: list[dict]):
    # aggregate (mean across windows)
    def mean(key, sub):
        return float(np.mean([r[sub][key] for r in results]))

    wins = sum(r["model_beats_naive_mae"] for r in results)
    lines = ["# Metrics Report — Model vs. Naive Baseline\n",
             f"_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n",
             "> **Rule of this project:** the naive persistence baseline is reported "
             "next to the model **every time**. A model that does not beat it is "
             "not adding value, and we say so plainly.\n",
             "## Aggregate across all walk-forward windows\n",
             METRICS_HEADER,
             f"| **LSTM (mean of {len(results)} windows)** | {mean('mae','model'):.2f} | "
             f"{mean('rmse','model'):.2f} | {mean('mape','model'):.2f}% | "
             f"{mean('directional_accuracy','model'):.1f}% | — |",
             f"| **Naive persistence (mean)** | {mean('mae','naive'):.2f} | "
             f"{mean('rmse','naive'):.2f} | {mean('mape','naive'):.2f}% | "
             f"{mean('directional_accuracy','naive'):.1f}% | — |",
             ""]
    lines.append(f"**Model beats naive on MAE in {wins}/{len(results)} windows.**\n")
    if mean("mae", "model") <= mean("mae", "naive"):
        lines.append("On average the LSTM edges out (or matches) the naive baseline "
                     "on price error. Note that beating a random walk on *daily* gold "
                     "prices is extremely hard; treat any small edge with caution and "
                     "watch the directional accuracy, which is the metric that matters "
                     "for actually trading a direction.\n")
    else:
        lines.append("**On average the LSTM does NOT beat the naive baseline on price "
                     "error.** This is the honest result. Daily gold prices are close "
                     "to a random walk, so a persistence baseline is a very strong "
                     "competitor. Reporting this transparently — rather than quoting a "
                     "headline accuracy that a coin-flip baseline would also achieve — "
                     "is the whole point of this pipeline.\n")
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

    feat = add_features(df)
    log.info("Feature engineering: dropped %d warm-up rows; %d rows / %d features remain.",
             feat.attrs.get("rows_dropped_for_warmup", 0), len(feat), len(FEATURE_COLUMNS))
    fmat = select_features(feat)
    data = fmat.to_numpy(np.float64)
    dates = fmat.index

    results, plots = walk_forward(data, dates)
    log.info("Training final deployable model on all %d rows for forecasting ...", len(data))
    train_final_model(data)
    plot_windows(plots)
    write_evaluation_log(results)
    write_metrics_report(results)
    (RESULTS_DIR / "walk_forward_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    log.info("Training + evaluation complete.")


if __name__ == "__main__":
    main()
