"""
Unit tests for the gold-forecasting pipeline.

Focus: the invariants that make the project trustworthy —
  * no look-ahead leakage in sequence construction,
  * feature engineering uses past-only information,
  * metric math is correct,
  * the return→price reconstruction round-trips exactly,
  * scalers are fit on train data only.

Run:  pytest -q   (from the project root or the tests/ dir)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from feature_engineering import add_features, select_features, feature_matrix, FEATURE_COLUMNS  # noqa: E402
from model import make_sequences, reconstruct_price, fit_scalers  # noqa: E402
from evaluate import compute_metrics, directional_accuracy, naive_directional_accuracy  # noqa: E402
from config import TARGET_RETURN  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def synthetic_raw() -> pd.DataFrame:
    """A small but realistic merged dataset with all required raw columns."""
    rng = np.random.default_rng(0)
    n = 400
    idx = pd.bdate_range("2015-01-01", periods=n, name="Date")
    close = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    high = close * (1 + rng.uniform(0, 0.01, n))
    low = close * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({
        "Gold_open": close * (1 + rng.normal(0, 0.002, n)),
        "Gold_high": high, "Gold_low": low, "Gold_close": close,
        "Gold_volume": rng.integers(1e4, 1e5, n).astype(float),
        "Oil_Price": 60 + np.cumsum(rng.normal(0, 0.5, n)),
        "USD_Index": 95 + np.cumsum(rng.normal(0, 0.1, n)),
        "Real_Rate_10Y": rng.uniform(-1, 2, n),
        "Inflation_Exp_10Y": rng.uniform(1.5, 2.5, n),
        "VIX": rng.uniform(12, 30, n),
    }, index=idx)


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def test_features_have_no_nan_or_inf(synthetic_raw):
    X, close = feature_matrix(synthetic_raw)
    assert X.shape[1] == len(FEATURE_COLUMNS)
    assert not X.isna().any().any()
    assert not np.isinf(X.to_numpy()).any()
    assert X.index.equals(close.index)


def test_feature_row_is_causal(synthetic_raw):
    """Appending a future row must not change already-computed feature rows."""
    base = add_features(synthetic_raw)
    extended = synthetic_raw.copy()
    extra = extended.iloc[[-1]].copy()
    extra.index = extra.index + pd.tseries.offsets.BDay(1)
    extra["Gold_close"] *= 1.5  # a big future shock
    extended = pd.concat([extended, extra])
    base2 = add_features(extended)
    common = base.index.intersection(base2.index)[:-1]  # ignore the very last edge row
    pd.testing.assert_frame_equal(base.loc[common, FEATURE_COLUMNS],
                                  base2.loc[common, FEATURE_COLUMNS], check_freq=False)


def test_rsi_bounded(synthetic_raw):
    X, _ = feature_matrix(synthetic_raw)
    assert X["RSI_14"].between(0, 100).all()


# --------------------------------------------------------------------------- #
# Sequence construction / leakage
# --------------------------------------------------------------------------- #
def test_make_sequences_shapes_and_alignment():
    n, f, seq = 50, 3, 10
    features = np.arange(n * f, dtype=float).reshape(n, f)
    close = np.linspace(100, 150, n)
    w = make_sequences(features, close, seq)
    assert w.X.shape == (n - seq, seq, f)
    # target index i maps to absolute row i+seq
    assert w.idx[0] == seq and w.idx[-1] == n - 1
    # prev_close / actual_close are the true neighbours
    assert np.allclose(w.prev_close, close[seq - 1:n - 1])
    assert np.allclose(w.actual_close, close[seq:n])


def test_sequences_do_not_leak_future():
    """X[i] must contain only rows strictly before the predicted day."""
    n, f, seq = 40, 2, 8
    features = np.random.default_rng(1).normal(size=(n, f))
    close = 100 + np.arange(n, dtype=float)
    w = make_sequences(features, close, seq)
    for i in range(len(w.X)):
        # last feature row in window is at absolute index idx[i]-1 (the day before target)
        assert np.allclose(w.X[i, -1], features[w.idx[i] - 1])


def test_reconstruction_round_trip():
    close = np.array([100.0, 101.0, 99.5, 103.2, 102.0])
    logret = np.diff(np.log(close))
    recon = reconstruct_price(close[:-1], logret)
    assert np.allclose(recon, close[1:])


# --------------------------------------------------------------------------- #
# Scaling — fit on train only
# --------------------------------------------------------------------------- #
def test_scaler_fit_on_train_only():
    rng = np.random.default_rng(2)
    feats = rng.normal(size=(200, 4))
    rets = rng.normal(0, 0.01, 200)
    train_end = 120
    sc = fit_scalers(feats[:train_end], rets[:train_end])
    # mean/scale must match the TRAIN slice, not the full array
    assert np.allclose(sc.feature.mean_, feats[:train_end].mean(axis=0))
    assert not np.allclose(sc.feature.mean_, feats.mean(axis=0))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_perfect_prediction_zero_error():
    y = np.array([100.0, 101.0, 102.0])
    prev = np.array([99.0, 100.0, 101.0])
    m = compute_metrics(y, y, prev)
    assert m.mae == 0 and m.rmse == 0 and m.mape == 0


def test_directional_accuracy_all_correct():
    prev = np.array([100.0, 100.0, 100.0])
    y_true = np.array([101.0, 99.0, 102.0])   # up, down, up
    y_pred = np.array([100.5, 99.5, 105.0])   # up, down, up
    assert directional_accuracy(y_true, y_pred, prev) == 100.0


def test_directional_accuracy_all_wrong():
    prev = np.array([100.0, 100.0])
    y_true = np.array([101.0, 99.0])   # up, down
    y_pred = np.array([99.0, 101.0])   # down, up
    assert directional_accuracy(y_true, y_pred, prev) == 0.0


def test_naive_directional_is_momentum():
    # strictly increasing series: yesterday's up always predicts today's up -> 100%
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert naive_directional_accuracy(series) == 100.0


def test_mae_matches_manual():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])
    m = compute_metrics(y, p, y - 1)
    assert m.mae == pytest.approx((2 + 2 + 3) / 3)
