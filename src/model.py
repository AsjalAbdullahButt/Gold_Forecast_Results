"""
model.py
========
Single source of truth for the sequence model and everything that touches it:

  * :class:`GoldLSTM`          — the (Bi)LSTM architecture, defined ONCE and
    imported by train.py, forecast.py and the Streamlit app (no more inline
    re-definitions that can silently drift out of sync with saved weights).
  * :func:`make_sequences`     — builds look-back windows whose target is the
    NEXT-DAY LOG-RETURN, plus the previous close needed to reconstruct a price.
  * :func:`fit`                — one reusable training loop with early stopping,
    used by both the walk-forward evaluation and the final deployable model.
  * :func:`mc_dropout_predict` — Monte-Carlo dropout inference giving a mean
    prediction and an epistemic uncertainty band.

Target design (why returns, not levels)
---------------------------------------
Predicting the absolute price level with a MinMax target caps the model at its
training range and blows up in new regimes. Instead the model predicts the
next-day log-return ``r = ln(C_t / C_{t-1})`` (standardised on the train window)
and a price is reconstructed as ``C_hat_t = C_{t-1} * exp(r_hat)``. Returns are
~stationary, so scaling is stable and the model can track any price level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from config import Config, CFG


# --------------------------------------------------------------------------- #
# Architecture
# --------------------------------------------------------------------------- #
class GoldLSTM(nn.Module):
    """(Bi)LSTM regressor that outputs a single scaled next-day log-return."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.2, bidirectional: bool = True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden, num_layers=layers,
            batch_first=True, dropout=dropout if layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)

    @classmethod
    def from_config(cls, n_features: int, cfg: Config = CFG) -> "GoldLSTM":
        return cls(n_features, hidden=cfg.hidden, layers=cfg.lstm_layers,
                   dropout=cfg.dropout, bidirectional=cfg.bidirectional)


# --------------------------------------------------------------------------- #
# Windowing — target is the NEXT-DAY LOG-RETURN
# --------------------------------------------------------------------------- #
@dataclass
class Windows:
    """Sequences plus the bookkeeping needed to reconstruct prices/metrics."""
    X: np.ndarray            # (n, seq_len, n_features) scaled features
    y: np.ndarray            # (n,) scaled next-day log-return (target)
    prev_close: np.ndarray   # (n,) actual close on the day BEFORE each target
    actual_close: np.ndarray # (n,) actual close ON the target day
    idx: np.ndarray          # (n,) absolute row index of each target day


def make_sequences(features: np.ndarray, close: np.ndarray, seq_len: int) -> Windows:
    """
    Build look-back windows. For window ``i``:
        X[i]           = features[i : i+seq_len]                (past only)
        target return  = ln(close[i+seq_len] / close[i+seq_len-1])
        prev_close[i]  = close[i+seq_len-1]
        actual_close[i]= close[i+seq_len]

    Every feature row used is strictly before the predicted day, so there is no
    look-ahead leakage.
    """
    logret = np.diff(np.log(close))  # logret[t] = ln(close[t+1]/close[t])
    X, y, prev, act, idx = [], [], [], [], []
    for i in range(len(features) - seq_len):
        t = i + seq_len                       # absolute index of the target day
        X.append(features[i:t])
        y.append(logret[t - 1])               # return into day t
        prev.append(close[t - 1])
        act.append(close[t])
        idx.append(t)
    return Windows(
        np.asarray(X, np.float32), np.asarray(y, np.float32),
        np.asarray(prev, np.float64), np.asarray(act, np.float64),
        np.asarray(idx, np.int64),
    )


def reconstruct_price(prev_close: np.ndarray, log_return: np.ndarray) -> np.ndarray:
    """Price from a previous close and a predicted log-return."""
    return np.asarray(prev_close, np.float64) * np.exp(np.asarray(log_return, np.float64))


# --------------------------------------------------------------------------- #
# Scaling — fit on the TRAIN portion only (no leakage)
# --------------------------------------------------------------------------- #
@dataclass
class Scalers:
    feature: StandardScaler
    target: StandardScaler

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        n, s, f = X.shape
        return self.feature.transform(X.reshape(-1, f)).reshape(n, s, f).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return self.target.transform(y.reshape(-1, 1)).ravel().astype(np.float32)

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        return self.target.inverse_transform(np.asarray(y_scaled).reshape(-1, 1)).ravel()


def fit_scalers(features_train: np.ndarray, returns_train: np.ndarray) -> Scalers:
    """Fit feature and target (return) scalers on training data only."""
    fs = StandardScaler().fit(features_train)
    ts = StandardScaler().fit(returns_train.reshape(-1, 1))
    return Scalers(fs, ts)


# --------------------------------------------------------------------------- #
# Training loop (used by walk-forward AND the final model — defined once)
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def fit(model: nn.Module, X: np.ndarray, y: np.ndarray, cfg: Config,
        device: torch.device, val_frac: float = 0.1, verbose: bool = False) -> nn.Module:
    """
    Train ``model`` on (X, y) with a held-out validation tail for early stopping.
    Returns the model with the best (lowest val-loss) weights restored.
    """
    n = len(X)
    val_n = max(cfg.seq_len, int(n * val_frac))
    Xtr = torch.tensor(X[:-val_n], device=device)
    ytr = torch.tensor(y[:-val_n], device=device)
    Xval = torch.tensor(X[-val_n:], device=device)
    yval = torch.tensor(y[-val_n:], device=device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    best, best_state, waited = float("inf"), None, 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for b in range(0, len(perm), cfg.batch):
            idx = perm[b:b + cfg.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xval), yval).item()
        if verbose:
            print(f"  epoch {epoch:2d} | val_mse {vloss:.5f}")
        if vloss < best - 1e-7:
            best, best_state, waited = vloss, {k: v.cpu().clone()
                                               for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


# --------------------------------------------------------------------------- #
# Inference — point and Monte-Carlo dropout uncertainty
# --------------------------------------------------------------------------- #
def _enable_mc_dropout(model: nn.Module) -> None:
    """Put the model in eval mode but re-enable Dropout layers for MC sampling."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def predict(model: nn.Module, X: np.ndarray, device: torch.device,
            batch: int = 512) -> np.ndarray:
    """Deterministic point prediction (scaled returns)."""
    model.eval()
    outs = []
    with torch.no_grad():
        for b in range(0, len(X), batch):
            xb = torch.tensor(X[b:b + batch], dtype=torch.float32, device=device)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs) if outs else np.empty(0, np.float32)


def mc_dropout_predict(model: nn.Module, X: np.ndarray, device: torch.device,
                       samples: int = 200, batch: int = 512):
    """
    Monte-Carlo dropout inference.

    Runs ``samples`` stochastic forward passes with dropout active and returns
    ``(mean, std)`` of the scaled-return prediction across passes — an estimate
    of epistemic uncertainty used to draw a confidence band.
    """
    _enable_mc_dropout(model)
    draws = np.empty((samples, len(X)), np.float32)
    with torch.no_grad():
        for s in range(samples):
            outs = []
            for b in range(0, len(X), batch):
                xb = torch.tensor(X[b:b + batch], dtype=torch.float32, device=device)
                outs.append(model(xb).cpu().numpy())
            draws[s] = np.concatenate(outs)
    model.eval()
    return draws.mean(axis=0), draws.std(axis=0)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Deployed-model loading — the ONE place weights are turned back into a model,
# imported by forecast.py and the Streamlit app so the architecture can never
# drift out of sync with the saved checkpoint.
# --------------------------------------------------------------------------- #
def load_deployed(models_dir, map_location: str = "cpu"):
    """Return ``(model, scalers, checkpoint_dict)`` for the deployed forecaster."""
    import joblib
    from pathlib import Path

    models_dir = Path(models_dir)
    ckpt = torch.load(models_dir / "gold_lstm.pt", map_location=map_location,
                      weights_only=False)
    cfg = ckpt.get("config", {})
    model = GoldLSTM(
        ckpt["n_features"],
        hidden=cfg.get("hidden", 64),
        layers=cfg.get("lstm_layers", 2),
        dropout=cfg.get("dropout", 0.2),
        bidirectional=cfg.get("bidirectional", True),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scalers = joblib.load(models_dir / "scaler.joblib")
    return model, scalers, ckpt
