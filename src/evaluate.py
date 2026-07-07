"""
evaluate.py
===========
Honest evaluation utilities shared by every model.

A high headline "accuracy" on daily gold prices can be deeply misleading, because
a trivial no-effort baseline already scores extremely well. So every metric here
is designed to be reported *next to the naive persistence baseline*, and we add a
directional-accuracy metric that plain MAE/MAPE hide.

Naive persistence baseline
---------------------------
Predict tomorrow's close = today's close. Zero modelling. On daily gold this
typically scores MAE ~$13, MAPE ~0.67%, "accuracy" ~99% — any model that cannot
beat it is not adding value, and we say so.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Metrics:
    """Container for one prediction's evaluation, always vs. the actuals."""
    mae: float
    rmse: float
    mape: float
    directional_accuracy: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)

    def row(self, label: str) -> str:
        return (f"| {label} | {self.mae:.2f} | {self.rmse:.2f} | {self.mape:.2f}% | "
                f"{self.directional_accuracy:.1f}% | {self.n} |")


METRICS_HEADER = (
    "| Model | MAE ($) | RMSE ($) | MAPE | Directional Acc. | N |\n"
    "|---|---|---|---|---|---|"
)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                         prev: np.ndarray) -> float:
    """
    % of days the prediction got the up/down direction right vs. the previous
    day's actual price.

    `prev`  : actual price on day t-1 (what "today" was when we predicted t)
    `y_true`: actual price on day t
    `y_pred`: predicted price on day t
    """
    true_dir = np.sign(y_true - prev)
    pred_dir = np.sign(y_pred - prev)
    # Ignore flat days (sign == 0) so ties don't inflate the score.
    mask = true_dir != 0
    if mask.sum() == 0:
        return float("nan")
    return float((true_dir[mask] == pred_dir[mask]).mean() * 100.0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    prev: np.ndarray) -> Metrics:
    """All metrics for one set of predictions. `prev` = previous-day actuals."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    prev = np.asarray(prev, float)

    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err / np.where(y_true == 0, np.nan, y_true))) * 100)
    dacc = directional_accuracy(y_true, y_pred, prev)
    return Metrics(mae, rmse, mape, dacc, len(y_true))


def naive_persistence(prev: np.ndarray, y_true: np.ndarray) -> Metrics:
    """
    The baseline every model must beat: predict y_hat[t] = actual[t-1].

    `prev`  : actual price on day t-1  (== the naive prediction for day t)
    `y_true`: actual price on day t
    """
    prev = np.asarray(prev, float)
    y_true = np.asarray(y_true, float)
    # For the naive model the prediction *is* prev, so directional accuracy is
    # measured against prev too -> it always predicts "no change" (sign 0),
    # which we score honestly below by comparing to the *day-before-prev* frame
    # is not available here; instead we report naive directional accuracy as the
    # share of days where "no change" matched, which is ~0 by construction. To be
    # fair to the baseline we instead measure whether yesterday's *move* predicts
    # today's move (a true random-walk directional test) in the caller. Here we
    # simply report price-error metrics and a directional accuracy of persistence.
    return compute_metrics(y_true, prev, prev)


def naive_directional_accuracy(actual: np.ndarray) -> float:
    """
    Fair directional score for the random walk: use yesterday's change to
    predict today's change (momentum persistence). actual is the full ordered
    price series for the evaluated window (length n+2 gives n comparisons).
    """
    actual = np.asarray(actual, float)
    if len(actual) < 3:
        return float("nan")
    change = np.diff(actual)            # change[t] = actual[t+1]-actual[t]
    pred_dir = np.sign(change[:-1])     # yesterday's direction predicts today's
    true_dir = np.sign(change[1:])
    mask = true_dir != 0
    if mask.sum() == 0:
        return float("nan")
    return float((pred_dir[mask] == true_dir[mask]).mean() * 100.0)
