"""
feature_engineering.py
======================
Derives model features from the merged dataset. **Every feature is computed from
past information only** (rolling windows, lags, and causal EWMAs), so no row can
see its own future — the leakage guarantee the whole project rests on.

Two deliberate design choices set this apart from a naive setup:

1. **The model target is the next-day LOG-RETURN, not the price level.** This
   module still exposes ``Gold_close`` (needed to reconstruct prices) but the
   engineered feature set is dominated by *stationary* quantities — returns,
   ratios, bounded oscillators — so the model is not fed raw non-stationary
   price levels that trap it inside its training range.

2. **Technical indicators** (RSI, MACD histogram, Bollinger %B, ATR) are added
   alongside the macro drivers, all normalised so they stay comparable across
   the 2005→2026 range.

Feature groups
--------------
  1. Gold price dynamics : returns, realised vol, MA ratio, intraday range.
  2. Technical indicators : RSI-14, MACD histogram, Bollinger %B, ATR-14.
  3. Macro drivers        : real rate, inflation expectations, VIX (+ changes).
  4. Cross-asset momentum : oil and USD-index short-term returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TARGET_PRICE, TARGET_RETURN

# Re-exported so callers keep importing TARGET from here as before.
TARGET = TARGET_PRICE


# --------------------------------------------------------------------------- #
# Technical-indicator helpers (all causal: row t uses only data up to t)
# --------------------------------------------------------------------------- #
def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _macd_hist(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.Series:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=sig, adjust=False).mean()
    return (macd - signal) / close  # normalised by price to stay comparable


def _bollinger_pctb(close: pd.Series, period: int = 20, k: float = 2.0) -> pd.Series:
    ma = close.rolling(period, min_periods=period).mean()
    sd = close.rolling(period, min_periods=period).std()
    upper, lower = ma + k * sd, ma - k * sd
    return (close - lower) / (upper - lower)


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["Gold_high"], df["Gold_low"], df[TARGET]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return atr / close  # normalised by price


# --------------------------------------------------------------------------- #
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with engineered feature columns appended."""
    out = df.copy()
    close = out[TARGET]

    # --- 0. Model target: next-day log-return lives one step ahead; here we add
    #        TODAY's log-return, which is legitimate past information. ----------
    out[TARGET_RETURN] = np.log(close / close.shift(1))

    # --- 1. Gold price dynamics -----------------------------------------------
    out["Gold_ret_5"] = close.pct_change(5)
    out["Gold_MA_ratio"] = (close.rolling(7, min_periods=7).mean()
                            / close.rolling(30, min_periods=30).mean())
    out["Gold_vol_7"] = out[TARGET_RETURN].rolling(7, min_periods=7).std()
    out["Gold_vol_30"] = out[TARGET_RETURN].rolling(30, min_periods=30).std()
    out["Gold_range"] = (out["Gold_high"] - out["Gold_low"]) / close
    out["Gold_volume_rel"] = (out["Gold_volume"]
                              / out["Gold_volume"].rolling(30, min_periods=30).mean())

    # --- 2. Technical indicators (bounded / normalised) -----------------------
    out["RSI_14"] = _rsi(close, 14)
    out["MACD_hist"] = _macd_hist(close)
    out["BB_pctB"] = _bollinger_pctb(close)
    out["ATR_14"] = _atr(out, 14)

    # --- 3. Macro drivers: levels + short-term changes ------------------------
    out["Real_Rate_chg_5"] = out["Real_Rate_10Y"].diff(5)
    out["Inflation_Exp_chg_5"] = out["Inflation_Exp_10Y"].diff(5)
    out["VIX_chg_5"] = out["VIX"].pct_change(5)

    # --- 4. Cross-asset momentum ----------------------------------------------
    out["Oil_ret_5"] = out["Oil_Price"].pct_change(5)
    out["USD_ret_5"] = out["USD_Index"].pct_change(5)

    # Rolling / diff ops introduce NaNs only at the very start. Drop those
    # warm-up rows rather than back-filling (back-fill would leak the future).
    out = out.replace([np.inf, -np.inf], np.nan)
    n_before = len(out)
    out = out.dropna()
    out.attrs["rows_dropped_for_warmup"] = n_before - len(out)
    return out


# The feature set fed to the model. Deliberately stationary-leaning: returns,
# ratios and bounded oscillators dominate; the only raw levels kept are the
# slow-moving macro drivers (real rate, inflation expectations, VIX), which carry
# genuine regime information and are well-behaved after standard scaling.
FEATURE_COLUMNS = [
    # gold price dynamics
    TARGET_RETURN, "Gold_ret_5", "Gold_MA_ratio",
    "Gold_vol_7", "Gold_vol_30", "Gold_range", "Gold_volume_rel",
    # technical indicators
    "RSI_14", "MACD_hist", "BB_pctB", "ATR_14",
    # macro drivers (levels + changes)
    "Real_Rate_10Y", "Inflation_Exp_10Y", "VIX",
    "Real_Rate_chg_5", "Inflation_Exp_chg_5", "VIX_chg_5",
    # cross-asset momentum
    "Oil_ret_5", "USD_ret_5",
]

# Human-readable definitions, surfaced verbatim in the app (kept next to the
# code that produces them so the two never drift apart).
FEATURE_DEFINITIONS: dict[str, tuple[str, str]] = {
    TARGET_RETURN: ("ln(close / close.shift(1)) — today's log-return", "target-driver"),
    "Gold_ret_5": ("close.pct_change(5) — 1-week momentum", "momentum"),
    "Gold_MA_ratio": ("MA(7) / MA(30) — short-vs-medium trend", "trend"),
    "Gold_vol_7": ("7-day rolling std of log-returns", "volatility"),
    "Gold_vol_30": ("30-day rolling std of log-returns", "volatility"),
    "Gold_range": ("(high − low) / close — intraday range", "volatility"),
    "Gold_volume_rel": ("volume / 30-day mean volume", "liquidity"),
    "RSI_14": ("Wilder RSI, 14-day (0–100 oscillator)", "technical"),
    "MACD_hist": ("MACD(12,26,9) histogram, normalised by price", "technical"),
    "BB_pctB": ("Bollinger %B (20, 2σ) — position in band", "technical"),
    "ATR_14": ("Average True Range (14), normalised by price", "technical"),
    "Real_Rate_10Y": ("10Y real rate (FRED DFII10)", "macro"),
    "Inflation_Exp_10Y": ("10Y breakeven inflation (FRED T10YIE)", "macro"),
    "VIX": ("CBOE volatility index (FRED VIXCLS)", "macro"),
    "Real_Rate_chg_5": ("Real_Rate_10Y.diff(5)", "macro"),
    "Inflation_Exp_chg_5": ("Inflation_Exp_10Y.diff(5)", "macro"),
    "VIX_chg_5": ("VIX.pct_change(5)", "macro"),
    "Oil_ret_5": ("Oil_Price.pct_change(5)", "cross-asset"),
    "USD_ret_5": ("USD_Index.pct_change(5)", "cross-asset"),
}


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` restricted to FEATURE_COLUMNS in canonical order."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing engineered columns: {missing}")
    return df[FEATURE_COLUMNS].copy()


def feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Convenience: from a raw merged dataset, return
    ``(features, close_price)`` aligned on the same post-warmup index.
    """
    feat = add_features(df)
    X = select_features(feat)
    close = feat[TARGET].copy()
    return X, close
