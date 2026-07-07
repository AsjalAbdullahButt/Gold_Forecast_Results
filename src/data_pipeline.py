"""
data_pipeline.py
================
Downloads, cleans, merges and validates every raw series used by the project,
then writes a single processed dataset plus a data-validation report.

Data sources (all free, no API key required)
--------------------------------------------
Gold OHLCV   : Yahoo Finance  GC=F      (COMEX gold futures, daily)
Crude oil    : Yahoo Finance  CL=F      (WTI front-month, daily)
USD Index    : Yahoo Finance  DX-Y.NYB  (ICE US Dollar Index / DXY, daily)
Real 10Y rate: FRED           DFII10    (10Y TIPS yield, %)
Inflation exp: FRED           T10YIE    (10Y breakeven inflation, %)
Volatility   : FRED           VIXCLS    (CBOE VIX close)

Why these sources
-----------------
The dataset runs through the current date and includes the macro drivers research
most reliably links to gold (real rates, inflation expectations, market fear).
Yahoo gives daily OHLCV through today; FRED supplies the three macro series that
are FRED-only (DFII10, T10YIE) or cleanest there (VIXCLS).

Run
---
    python src/data_pipeline.py
"""

from __future__ import annotations

import io
import sys
import time
import logging
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# Paths & configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
VALIDATION_REPORT = ROOT / "data" / "data_validation_report.md"
PLOTS_DIR = ROOT / "results" / "plots"

for _d in (RAW_DIR, PROCESSED_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# History start. Gold futures on Yahoo begin ~2005-06; the macro series begin
# 2003. We keep everything and let the inner join trim to the common window.
START = "2005-01-01"

YAHOO_SERIES = {
    # column_prefix : yahoo_symbol
    "Gold": "GC=F",
    "Oil": "CL=F",
    "USD_Index": "DX-Y.NYB",
}

FRED_SERIES = {
    # output_column : fred_series_id
    "Real_Rate_10Y": "DFII10",       # 10Y real (inflation-adjusted) interest rate
    "Inflation_Exp_10Y": "T10YIE",   # 10Y inflation expectations (breakeven)
    "VIX": "VIXCLS",                 # market volatility / fear index
}

HEADERS = {"User-Agent": "Mozilla/5.0 (gold-price-prediction data pipeline)"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("data_pipeline")


# --------------------------------------------------------------------------- #
# Download helpers
# --------------------------------------------------------------------------- #
def _get(url: str, tries: int = 3, timeout: int = 30) -> requests.Response:
    """GET with a few retries; raises on persistent failure."""
    last = None
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as exc:  # noqa: BLE001
            last = exc
            log.warning("  request failed (%d/%d): %s", attempt, tries, exc)
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"GET failed after {tries} tries: {url}") from last


def download_yahoo(symbol: str, start: str = START) -> pd.DataFrame:
    """
    Daily OHLCV for a Yahoo symbol via the public chart API.
    Returns a DataFrame indexed by date with columns open/high/low/close/volume.
    """
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(datetime.now(timezone.utc).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={p1}&period2={p2}&interval=1d"
    )
    data = _get(url).json()["chart"]["result"][0]
    ts = data["timestamp"]
    q = data["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
            "volume": q["volume"],
        },
        index=pd.to_datetime(ts, unit="s", utc=True).tz_convert(None).normalize(),
    )
    df.index.name = "Date"
    # Yahoo returns null rows for non-trading days that slipped into the range.
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["close"])
    return df


def download_fred(series_id: str, start: str = START, tries: int = 2) -> pd.Series:
    """Daily series from FRED's public CSV endpoint (no key required)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    text = _get(url, tries=tries, timeout=25).text
    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]  # 'observation_date'
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)
    s = pd.to_numeric(df[series_id], errors="coerce")  # FRED uses '.' for missing
    s = s[s.index >= pd.Timestamp(start)]
    s.name = series_id
    return s


# --------------------------------------------------------------------------- #
# Fallback sources for the three macro series
# --------------------------------------------------------------------------- #
# FRED occasionally rate-limits by IP. Each FRED series has an equivalent primary
# source, so the pipeline degrades gracefully and still produces identical data:
#   DFII10  (10Y real yield)      -> US Treasury daily real yield curve, "10 YR"
#   T10YIE  (10Y breakeven infl.) -> Treasury nominal 10Y minus Treasury real 10Y
#   VIXCLS  (VIX close)           -> Yahoo Finance ^VIX close
def _treasury_curve(kind: str, start: str = START) -> pd.DataFrame:
    """Concatenate the Treasury daily yield curve CSVs across years."""
    base = ("https://home.treasury.gov/resource-center/data-chart-center/"
            "interest-rates/daily-treasury-rates.csv")
    frames = []
    for year in range(pd.Timestamp(start).year, datetime.now().year + 1):
        url = (f"{base}/{year}/all?type={kind}"
               f"&field_tdr_date_value={year}&_format=csv")
        df = pd.read_csv(io.StringIO(_get(url).text))
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        frames.append(df.dropna(subset=["Date"]).set_index("Date"))
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def fallback_series(series_id: str, start: str = START) -> pd.Series:
    """Return a FRED-equivalent series from the primary/alternate source."""
    if series_id == "DFII10":
        real = _treasury_curve("daily_treasury_real_yield_curve", start)
        s = pd.to_numeric(real["10 YR"], errors="coerce")
    elif series_id == "T10YIE":
        real = _treasury_curve("daily_treasury_real_yield_curve", start)["10 YR"]
        nom = _treasury_curve("daily_treasury_yield_curve", start)["10 Yr"]
        s = pd.to_numeric(nom, errors="coerce") - pd.to_numeric(real, errors="coerce")
    elif series_id == "VIXCLS":
        s = download_yahoo("^VIX", start)["close"]
    else:
        raise ValueError(f"No fallback defined for FRED series {series_id}")
    s = s[s.index >= pd.Timestamp(start)].dropna()
    s.name = series_id
    return s


# --------------------------------------------------------------------------- #
# Build the merged dataset
# --------------------------------------------------------------------------- #
def _yahoo_cache_path(prefix: str, symbol: str) -> Path:
    tag = symbol.replace("=", "").replace(".", "").replace("-", "").replace("^", "")
    return RAW_DIR / f"{prefix.lower()}_{tag}.csv"


def download_all(use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """
    Download every raw series and persist each to data/raw untouched.

    If ``use_cache`` and a raw file already exists it is reused, so a partial
    failure (e.g. a rate-limited source) can be resumed without re-hitting the
    endpoints that already succeeded. Delete data/raw/* for a clean re-pull.
    """
    raw: dict[str, pd.DataFrame] = {}

    for prefix, symbol in YAHOO_SERIES.items():
        cache = _yahoo_cache_path(prefix, symbol)
        if use_cache and cache.exists():
            df = pd.read_csv(cache, index_col="Date", parse_dates=True)
            log.info("Cached   %-9s <- %s (%d rows)", prefix, cache.name, len(df))
        else:
            log.info("Downloading %-9s (Yahoo %s) ...", prefix, symbol)
            df = download_yahoo(symbol)
            df.to_csv(cache)
            log.info("  %s: %d rows, %s -> %s",
                     prefix, len(df), df.index.min().date(), df.index.max().date())
        raw[prefix] = df

    for col, sid in FRED_SERIES.items():
        cache = RAW_DIR / f"fred_{sid}.csv"
        if use_cache and cache.exists():
            s = _read_fred_csv(cache, sid)
            log.info("Cached   %-17s <- %s (%d rows)", col, cache.name, len(s))
        else:
            try:
                log.info("Downloading %-17s (FRED %s) ...", col, sid)
                s = download_fred(sid)
                src = "FRED"
            except Exception as exc:  # noqa: BLE001
                log.warning("  FRED unavailable for %s (%s); using fallback source.",
                            sid, type(exc).__name__)
                s = fallback_series(sid)
                src = "fallback"
            # persist in FRED CSV layout so the cache path reads it back cleanly
            s.rename_axis("observation_date").to_frame().to_csv(cache)
            log.info("  %s [%s]: %d rows, %s -> %s",
                     col, src, len(s), s.index.min().date(), s.index.max().date())
        raw[col] = s.to_frame()

    return raw


def _read_fred_csv(path: Path, series_id: str) -> pd.Series:
    """Parse a cached FRED CSV (observation_date + series column)."""
    df = pd.read_csv(path)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)
    s = pd.to_numeric(df[series_id], errors="coerce")
    s = s[s.index >= pd.Timestamp(START)]
    s.name = series_id
    return s


def merge_all(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """
    Merge every series on Date.

    Strategy (per spec): inner-join first and report survivorship. Gold's trading
    calendar is the reference calendar. The three FRED macro series publish on the
    same US business days but occasionally lag or have holiday gaps; to avoid
    silently throwing away ~40% of gold rows to a strict inner join, we:
      1. Report the strict inner-join survivorship (the diagnostic the spec asks
         for) so date-format problems would show up as a near-empty join.
      2. Then align every series onto the gold trading calendar and forward-fill
         the macro series by at most a few business days (they are slow-moving
         levels, not prices), handling weekends/holidays *identically* across all
         columns.
    """
    notes: list[str] = []

    gold = raw["Gold"].add_prefix("Gold_")
    oil = raw["Oil"][["close"]].rename(columns={"close": "Oil_Price"})
    usd = raw["USD_Index"][["close"]].rename(columns={"close": "USD_Index"})
    real = raw["Real_Rate_10Y"].rename(columns={"DFII10": "Real_Rate_10Y"})
    infl = raw["Inflation_Exp_10Y"].rename(columns={"T10YIE": "Inflation_Exp_10Y"})
    vix = raw["VIX"].rename(columns={"VIXCLS": "VIX"})

    frames = [gold, oil, usd, real, infl, vix]
    names = ["Gold(OHLCV)", "Oil", "USD_Index", "Real_Rate_10Y", "Inflation_Exp_10Y", "VIX"]

    # --- (1) strict inner-join diagnostic -------------------------------------
    strict = frames[0]
    for f in frames[1:]:
        strict = strict.join(f, how="inner")
    strict = strict.dropna()
    msg = (f"Strict inner-join across all 6 sources: {len(strict)} rows survive "
           f"({strict.index.min().date()} -> {strict.index.max().date()}).")
    log.info(msg)
    notes.append(msg)

    if len(strict) < 1000:
        # A near-empty join is the classic date-format-mismatch symptom.
        raise SystemExit(
            "ABORT: strict inner join produced suspiciously few rows "
            f"({len(strict)}). Check date parsing/formatting before continuing."
        )

    # --- (2) align to gold trading calendar, ffill slow macro series ----------
    base = gold.copy()
    for name, f in zip(names[1:], frames[1:]):
        base = base.join(f, how="left")

    macro_cols = ["Real_Rate_10Y", "Inflation_Exp_10Y", "VIX", "Oil_Price", "USD_Index"]
    before_na = base[macro_cols].isna().sum().to_dict()

    # Forward-fill at most 5 business days so a genuine long gap is NOT masked.
    base[macro_cols] = base[macro_cols].ffill(limit=5)

    # Trim leading rows that still have NaNs (before every series exists).
    n_before = len(base)
    base = base.dropna()
    n_after = len(base)
    notes.append(
        f"Aligned to gold trading calendar: {n_before} gold rows -> {n_after} "
        f"complete rows after ffill(limit=5) and dropping incomplete leading rows."
    )
    notes.append(f"NaNs filled per macro column (pre-ffill): {before_na}")

    base.index.name = "Date"
    return base, notes


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
# Plausibility ranges used as automated sanity checks.
SANITY_RANGES = {
    "Gold_close": (200, 7000),        # covers 2005 lows through 2026 highs + headroom
    "Oil_Price": (-40, 160),          # WTI briefly went negative in Apr-2020
    "USD_Index": (70, 130),
    "Real_Rate_10Y": (-2.5, 3.5),     # 10Y real rate historically ~ -1.2% to 3%
    "Inflation_Exp_10Y": (0.0, 4.0),
    "VIX": (8, 90),                   # VIX spiked to ~82 in Mar-2020
}


def validate(df: pd.DataFrame, notes: list[str]) -> list[str]:
    """Run automated sanity checks; return a list of human-readable findings."""
    findings: list[str] = []

    # monotonic, unique, gap-free-ish date index
    if not df.index.is_monotonic_increasing:
        findings.append("FAIL: date index is not sorted ascending.")
    if df.index.duplicated().any():
        findings.append(f"FAIL: {int(df.index.duplicated().sum())} duplicate dates.")
    gap = df.index.to_series().diff().dt.days
    big_gaps = int((gap > 7).sum())
    findings.append(f"Calendar gaps > 7 days: {big_gaps} (weekends/holidays expected).")

    # range checks
    for col, (lo, hi) in SANITY_RANGES.items():
        if col not in df.columns:
            findings.append(f"WARN: expected column '{col}' missing.")
            continue
        cmin, cmax = df[col].min(), df[col].max()
        status = "OK" if (cmin >= lo and cmax <= hi) else "OUT-OF-RANGE"
        findings.append(
            f"{status}: {col} range [{cmin:.2f}, {cmax:.2f}] "
            f"(expected [{lo}, {hi}])."
        )

    # NaN / inf
    n_nan = int(df.isna().sum().sum())
    n_inf = int(np.isinf(df.select_dtypes(float).to_numpy()).sum())
    findings.append(f"Remaining NaNs: {n_nan}; infinities: {n_inf}.")

    # continuity anchor: gold spot closed ~2624 on 2024-12-31 (known reference)
    if pd.Timestamp("2024-12-31") in df.index:
        g = df.loc["2024-12-31", "Gold_close"]
        findings.append(
            f"Continuity: Gold_close on 2024-12-31 = {g:.2f} "
            f"(reference spot close ~2624.61; futures basis differs slightly)."
        )
    findings.append(
        f"Latest row: {df.index.max().date()} Gold_close = {df['Gold_close'].iloc[-1]:.2f}."
    )
    return notes + findings


def plot_columns(df: pd.DataFrame) -> list[str]:
    """Plot every column over time so a human can eyeball realism."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = list(df.columns)
    n = len(cols)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for ax, col in zip(axes, cols):
        ax.plot(df.index, df[col], lw=0.8)
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Merged dataset — every column over time (sanity check)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = PLOTS_DIR / "data_validation_columns.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return [f"Saved column overview plot -> {out.relative_to(ROOT)}"]


def write_report(df: pd.DataFrame, findings: list[str]) -> None:
    lines = []
    lines.append("# Data Validation Report\n")
    lines.append(f"_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n")
    lines.append("## Dataset summary\n")
    lines.append(f"- Rows: **{len(df):,}**")
    lines.append(f"- Date range: **{df.index.min().date()} → {df.index.max().date()}**")
    lines.append(f"- Columns ({len(df.columns)}): `{', '.join(df.columns)}`\n")

    lines.append("## Merge & cleaning notes / sanity checks\n")
    for f in findings:
        marker = "❌" if f.startswith(("FAIL", "ABORT")) else (
            "⚠️" if f.startswith(("WARN", "OUT-OF-RANGE")) else "✅")
        lines.append(f"- {marker} {f}")

    lines.append("\n## Per-column statistics\n")
    desc = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    lines.append(desc.to_markdown(floatfmt=".2f"))

    lines.append("\n## Visual check\n")
    lines.append("See `results/plots/data_validation_columns.png` — every column plotted "
                 "over time. Confirm: gold rises to ~4,000+ in 2026; the real interest "
                 "rate stays roughly within -2% to 3%; VIX spikes in 2008/2020; oil goes "
                 "briefly negative in Apr-2020.\n")
    lines.append("> **Gate:** modeling must not proceed if any ❌ appears above or if the "
                 "plotted series look broken.\n")

    VALIDATION_REPORT.write_text("\n".join(lines), encoding="utf-8")
    log.info("Validation report written -> %s", VALIDATION_REPORT.relative_to(ROOT))


def main() -> None:
    log.info("=== Gold price data pipeline ===")
    raw = download_all()
    merged, notes = merge_all(raw)
    findings = validate(merged, notes)
    findings += plot_columns(merged)

    out = PROCESSED_DIR / "gold_dataset.csv"
    merged.to_csv(out)
    log.info("Processed dataset written -> %s (%d rows)", out.relative_to(ROOT), len(merged))

    write_report(merged, findings)

    # Fail loudly if a hard check failed.
    hard_fail = [f for f in findings if f.startswith(("FAIL", "ABORT"))]
    if hard_fail:
        log.error("Validation FAILED:\n  - %s", "\n  - ".join(hard_fail))
        sys.exit(1)
    log.info("Pipeline complete. Review data/data_validation_report.md before modeling.")


if __name__ == "__main__":
    main()
