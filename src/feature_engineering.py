"""
feature_engineering.py
======================
Derives model features from the merged dataset. All features are computed from
*past* information only (rolling windows and lags), so nothing here leaks the
future into a given row.

The engineered features fall into three groups:
  1. Price dynamics of gold itself (moving averages, volatility, momentum).
  2. Macro drivers gold is most reliably linked to (real rate, inflation
     expectations, VIX) plus their short-term changes.
  3. Cross-asset momentum (oil, USD index) as changes rather than raw levels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "Gold_close"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with engineered feature columns appended."""
    out = df.copy()

    # --- 1. Gold price dynamics ------------------------------------------------
    out["Gold_MA_7"] = out[TARGET].rolling(7, min_periods=7).mean()
    out["Gold_MA_30"] = out[TARGET].rolling(30, min_periods=30).mean()
    out["Gold_MA_ratio"] = out["Gold_MA_7"] / out["Gold_MA_30"]
    out["Gold_vol_7"] = out[TARGET].pct_change().rolling(7, min_periods=7).std()
    out["Gold_vol_30"] = out[TARGET].pct_change().rolling(30, min_periods=30).std()
    out["Gold_ret_1"] = out[TARGET].pct_change(1)
    out["Gold_ret_5"] = out[TARGET].pct_change(5)
    out["Gold_range"] = (out["Gold_high"] - out["Gold_low"]) / out[TARGET]

    # --- 2. Macro drivers (levels already present) + their changes ------------
    out["Real_Rate_chg_5"] = out["Real_Rate_10Y"].diff(5)
    out["Inflation_Exp_chg_5"] = out["Inflation_Exp_10Y"].diff(5)
    out["VIX_chg_5"] = out["VIX"].pct_change(5)

    # --- 3. Cross-asset momentum ----------------------------------------------
    out["Oil_ret_5"] = out["Oil_Price"].pct_change(5)
    out["USD_ret_5"] = out["USD_Index"].pct_change(5)

    # Rolling/diff operations introduce NaNs only at the very start of the series.
    # Drop those leading rows rather than back-filling (back-fill would leak).
    n_before = len(out)
    out = out.dropna()
    out.attrs["rows_dropped_for_warmup"] = n_before - len(out)
    return out


# The exact feature set fed to the model (target first so it is column 0, which
# the scaling / sequence code relies on).
FEATURE_COLUMNS = [
    TARGET,
    "Gold_open", "Gold_high", "Gold_low", "Gold_volume",
    "Oil_Price", "USD_Index",
    "Real_Rate_10Y", "Inflation_Exp_10Y", "VIX",
    "Gold_MA_7", "Gold_MA_30", "Gold_MA_ratio",
    "Gold_vol_7", "Gold_vol_30",
    "Gold_ret_1", "Gold_ret_5", "Gold_range",
    "Real_Rate_chg_5", "Inflation_Exp_chg_5", "VIX_chg_5",
    "Oil_ret_5", "USD_ret_5",
]


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df restricted to FEATURE_COLUMNS in the canonical order."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing engineered columns: {missing}")
    return df[FEATURE_COLUMNS].copy()
