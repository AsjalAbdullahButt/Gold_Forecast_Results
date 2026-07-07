"""
baselines.py
============
Honest, strong competitors the deep model must beat to justify its complexity.
Every baseline produces a **one-step-ahead price prediction for the same test
days** the LSTM is scored on, using only information available before each day.

  * Naive persistence   — predict tomorrow = today (return = 0). The bar.
  * ARIMA(1,1,1)        — classical rolling one-step-ahead on log-price.
  * LightGBM-on-returns — gradient-boosted trees predicting the next-day
    log-return from the previous day's engineered features.

Design note: on near-random-walk daily prices we *expect* ARIMA to collapse
toward the naive baseline (a unit root ⇒ best guess is the last value) and the
tree model to add little. Showing that transparently — three independent methods
all failing to beat persistence — is far more convincing than one model's word.
"""

from __future__ import annotations

import warnings

import numpy as np

# --------------------------------------------------------------------------- #
def naive_predict(close: np.ndarray, train_end: int, test_end: int) -> np.ndarray:
    """Prediction for day t is the actual close on day t-1."""
    return np.asarray(close[train_end - 1:test_end - 1], np.float64)


# --------------------------------------------------------------------------- #
def arima_predict(close: np.ndarray, train_end: int, test_end: int,
                  order: tuple[int, int, int] = (1, 1, 1)) -> np.ndarray:
    """
    Rolling one-step-ahead ARIMA on log-price.

    The model is fit once on the training log-prices, then rolled forward one day
    at a time, appending each realised observation without refitting (fast and
    still strictly out-of-sample). Returns predicted *prices* for the test days.
    """
    from statsmodels.tsa.arima.model import ARIMA

    logp = np.log(np.asarray(close, np.float64))
    preds: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence chatter on near-unit-root data
        res = ARIMA(logp[:train_end], order=order).fit()
        for t in range(train_end, test_end):
            fc = float(np.asarray(res.forecast(1))[-1])
            preds.append(np.exp(fc))
            res = res.append([logp[t]], refit=False)
    return np.asarray(preds, np.float64)


# --------------------------------------------------------------------------- #
def lgbm_predict(features: np.ndarray, close: np.ndarray, train_end: int,
                 test_end: int, start: int, seed: int = 42) -> np.ndarray:
    """
    LightGBM predicting the next-day log-return from the previous day's features.

    ``features[t-1]`` predicts the return into day t; the price is reconstructed
    as ``close[t-1] * exp(return_hat)``. Trained on ``[start, train_end)`` and
    evaluated on ``[train_end, test_end)`` — no future information used.
    """
    import lightgbm as lgb

    logret = np.diff(np.log(np.asarray(close, np.float64)))  # logret[k] = ret into day k+1
    # Predicting day t uses features[t-1] and target logret[t-1].
    Xtr = features[start - 1:train_end - 1]
    ytr = logret[start - 1:train_end - 1]
    Xte = features[train_end - 1:test_end - 1]

    model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.03, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=seed, n_jobs=-1, verbosity=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # benign sklearn feature-name notice on ndarrays
        model.fit(np.ascontiguousarray(Xtr), ytr)
        ret_hat = model.predict(np.ascontiguousarray(Xte))
    prev = np.asarray(close[train_end - 1:test_end - 1], np.float64)
    return prev * np.exp(ret_hat)
