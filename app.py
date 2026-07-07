"""
Gold Price Forecasting — Honestly Evaluated  ·  Streamlit dashboard
===================================================================
A clean, native-Streamlit app (no custom HTML framework) that surfaces every
artifact this repo produces, using only exact values read from the project:

  data/processed/gold_dataset.csv     -> XAU/USD history
  data/data_validation_report.md      -> dataset facts & per-column stats
  src/feature_engineering.py          -> the 23 engineered features
  src/train.py                        -> model architecture & hyper-parameters
  results/walk_forward_results.json   -> exact out-of-sample metrics
  results/metrics_report.md           -> aggregate model-vs-naive verdict
  results/future_forecast.csv / .md   -> day-1 model output + heuristic tail
  models/saved_models/gold_lstm.pt    -> the deployed Bi-LSTM (live re-run)

Thesis: on daily gold the LSTM does NOT beat a naive persistence baseline
(0/4 walk-forward windows). The app states that plainly.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA = ROOT / "data" / "processed" / "gold_dataset.csv"
MODELS_DIR = ROOT / "models" / "saved_models"
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
sys.path.insert(0, str(SRC))

GOLD = "#f2ca50"
GREY = "#99907c"
RED = "#ff6b6b"

st.set_page_config(page_title="Gold Forecasting — Honestly Evaluated",
                   page_icon="🪙", layout="wide", initial_sidebar_state="expanded")

# ---- Exact model configuration (source: src/train.py) ---------------------- #
MODEL_CFG = {
    "Architecture": "Bidirectional LSTM (PyTorch)",
    "LSTM layers": "2 stacked, bidirectional",
    "Hidden units": "64 / direction (128 concat)",
    "Dense head": "Linear 128→32 · ReLU · Dropout · Linear 32→1",
    "Dropout": "0.2",
    "Look-back (SEQ_LEN)": "60 trading days",
    "Epochs": "40 · early stopping (patience 6)",
    "Batch size": "64",
    "Optimizer": "Adam (lr 1e-3), MSE loss",
    "Scaling": "MinMaxScaler (fit on train window only)",
    "Walk-forward windows": "4 (expanding)",
    "Input features": "23 (target Gold_close first)",
}

# ---- Exact engineered features (source: src/feature_engineering.py) --------- #
FEATURES = [
    ("Gold_close", "Target — daily gold close ($/oz)", "raw"),
    ("Gold_open", "Daily open", "raw"),
    ("Gold_high", "Daily high", "raw"),
    ("Gold_low", "Daily low", "raw"),
    ("Gold_volume", "Daily volume", "raw"),
    ("Oil_Price", "WTI crude (CL=F)", "raw"),
    ("USD_Index", "US Dollar Index (DX-Y.NYB)", "raw"),
    ("Real_Rate_10Y", "10Y real rate (FRED DFII10)", "raw"),
    ("Inflation_Exp_10Y", "10Y breakeven inflation (FRED T10YIE)", "raw"),
    ("VIX", "CBOE volatility index (FRED VIXCLS)", "raw"),
    ("Gold_MA_7", "close.rolling(7).mean()", "engineered"),
    ("Gold_MA_30", "close.rolling(30).mean()", "engineered"),
    ("Gold_MA_ratio", "Gold_MA_7 / Gold_MA_30", "engineered"),
    ("Gold_vol_7", "close.pct_change().rolling(7).std()", "engineered"),
    ("Gold_vol_30", "close.pct_change().rolling(30).std()", "engineered"),
    ("Gold_ret_1", "close.pct_change(1)", "engineered"),
    ("Gold_ret_5", "close.pct_change(5)", "engineered"),
    ("Gold_range", "(high − low) / close", "engineered"),
    ("Real_Rate_chg_5", "Real_Rate_10Y.diff(5)", "engineered"),
    ("Inflation_Exp_chg_5", "Inflation_Exp_10Y.diff(5)", "engineered"),
    ("VIX_chg_5", "VIX.pct_change(5)", "engineered"),
    ("Oil_ret_5", "Oil_Price.pct_change(5)", "engineered"),
    ("USD_ret_5", "USD_Index.pct_change(5)", "engineered"),
]

DATA_SOURCES = [
    ("Gold futures", "GC=F", "gold_GCF.csv"),
    ("WTI crude", "CL=F", "oil_CLF.csv"),
    ("US Dollar Index", "DX-Y.NYB", "usd_index_DXYNYB.csv"),
    ("10Y real rate", "FRED DFII10", "fred_DFII10.csv"),
    ("10Y inflation exp.", "FRED T10YIE", "fred_T10YIE.csv"),
    ("Volatility index", "FRED VIXCLS", "fred_VIXCLS.csv"),
]


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA, index_col="Date", parse_dates=True)


@st.cache_data(show_spinner=False)
def load_wf() -> list[dict]:
    p = RESULTS / "walk_forward_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@st.cache_data(show_spinner=False)
def load_forecast() -> pd.DataFrame | None:
    p = RESULTS / "future_forecast.csv"
    return pd.read_csv(p, index_col="Date", parse_dates=True) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_text(rel: str) -> str | None:
    p = ROOT / rel
    return p.read_text(encoding="utf-8") if p.exists() else None


def wf_aggregate(wf: list[dict]) -> dict:
    """Reproduces results/metrics_report.md exactly (mean across windows)."""
    def m(sub, key):
        return float(np.mean([w[sub][key] for w in wf]))
    keys = ("mae", "rmse", "mape", "directional_accuracy")
    return {"model": {k: m("model", k) for k in keys},
            "naive": {k: m("naive", k) for k in keys},
            "wins": sum(w["model_beats_naive_mae"] for w in wf), "n": len(wf)}


@st.cache_data(show_spinner="Loading the deployed Bi-LSTM and predicting the next trading day…")
def live_next_day() -> dict | None:
    """Re-run the deployed model on the latest 60 days (reproduces forecast.py)."""
    ckpt_p, sc_p = MODELS_DIR / "gold_lstm.pt", MODELS_DIR / "scaler.joblib"
    if not (ckpt_p.exists() and sc_p.exists()):
        return None
    import torch, torch.nn as nn, joblib
    from feature_engineering import add_features, select_features, FEATURE_COLUMNS

    class _BiLSTM(nn.Module):
        def __init__(self, n, h=64, d=0.2):
            super().__init__()
            self.lstm = nn.LSTM(n, h, 2, batch_first=True, dropout=d, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(h * 2, 32), nn.ReLU(), nn.Dropout(d), nn.Linear(32, 1))

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(o[:, -1, :]).squeeze(-1)

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model = _BiLSTM(ck["n_features"]); model.load_state_dict(ck["state_dict"]); model.eval()
    scaler = joblib.load(sc_p)
    seq_len, nf = ck["seq_len"], ck["n_features"]
    feat = select_features(add_features(load_dataset()))
    scaled = scaler.transform(feat.to_numpy(np.float64))
    window = torch.tensor(scaled[-seq_len:][None], dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        nxt = model(window).item()
    latency = (time.perf_counter() - t0) * 1000
    dummy = np.zeros((1, nf)); dummy[0, 0] = nxt
    day1 = float(scaler.inverse_transform(dummy)[0, 0])
    last = float(feat[FEATURE_COLUMNS[0]].iloc[-1])
    return {"day1": day1, "last": last, "last_date": feat.index[-1].date(),
            "latency": latency, "n_features": nf, "seq_len": seq_len}


# --------------------------------------------------------------------------- #
# Chart helpers (Altair, respect the dark theme)
# --------------------------------------------------------------------------- #
def _axis(title, fmt=None):
    return alt.Axis(title=title, labelColor=GREY, titleColor=GREY,
                    gridColor="#2a2d2f", domainColor="#3a3d3f", tickColor="#3a3d3f", format=fmt)


def series_line(df, col, ytitle, color=GOLD, height=340):
    d = df[[col]].reset_index()
    return (alt.Chart(d).mark_line(color=color, strokeWidth=1.6)
            .encode(x=alt.X("Date:T", axis=_axis(None)),
                    y=alt.Y(f"{col}:Q", axis=_axis(ytitle), scale=alt.Scale(zero=False)),
                    tooltip=[alt.Tooltip("Date:T"), alt.Tooltip(f"{col}:Q", format=",.2f")])
            .properties(height=height).configure_view(strokeWidth=0))


def wf_grouped_bar(wf, metric, ytitle, logy=False):
    rows = []
    for w in wf:
        rows.append({"Window": f"W{w['window']}", "Model": "LSTM", "Value": w["model"][metric]})
        rows.append({"Window": f"W{w['window']}", "Model": "Naive", "Value": w["naive"][metric]})
    d = pd.DataFrame(rows)
    yscale = alt.Scale(type="log") if logy else alt.Scale()
    return (alt.Chart(d).mark_bar()
            .encode(x=alt.X("Window:N", axis=_axis(None)), xOffset="Model:N",
                    y=alt.Y("Value:Q", axis=_axis(ytitle), scale=yscale),
                    color=alt.Color("Model:N",
                                    scale=alt.Scale(domain=["LSTM", "Naive"], range=[GOLD, GREY]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["Window", "Model", alt.Tooltip("Value:Q", format=",.2f")])
            .properties(height=300).configure_view(strokeWidth=0))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar() -> str:
    with st.sidebar:
        st.markdown("## 🪙 Gold Forecasting")
        st.caption("Honestly Evaluated · Bi-LSTM vs. naive baseline")
        page = st.radio("Section",
                        ["Overview", "Dataset & Features", "Walk-Forward Evaluation",
                         "Forecast", "Reports"], label_visibility="collapsed")
        st.divider()
        st.caption("**Data** 2005-01-03 → 2026-07-07 · 5,405 rows · 6 sources")
        st.caption("**Model** 2× Bidirectional LSTM · 60-day look-back · 23 features")
        st.caption("**Verdict** beats naive in 0/4 walk-forward windows")
    return page


# --------------------------------------------------------------------------- #
# PAGE: Overview
# --------------------------------------------------------------------------- #
def page_overview():
    df = load_dataset()
    wf = load_wf()
    agg = wf_aggregate(wf) if wf else None

    st.title("Gold Price Forecasting — Honestly Evaluated")
    st.caption("A Bidirectional LSTM on XAU/USD, measured against a naive persistence baseline "
               "across four walk-forward market regimes.")

    last = float(df["Gold_close"].iloc[-1])
    prev = float(df["Gold_close"].iloc[-2])
    dod = (last / prev - 1) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last observed close", f"${last:,.2f}", f"{dod:+.2f}% d/d")
    if agg:
        c2.metric("LSTM beats naive (MAE)", f"{agg['wins']}/{agg['n']} windows", "honest headline",
                  delta_color="off")
        c3.metric("LSTM mean MAPE", f"{agg['model']['mape']:.2f}%",
                  f"naive {agg['naive']['mape']:.2f}%", delta_color="off")
        c4.metric("LSTM directional acc.", f"{agg['model']['directional_accuracy']:.1f}%",
                  f"naive {agg['naive']['directional_accuracy']:.1f}% · ≈ coin-flip", delta_color="off")

    st.error(
        "**The honest result:** on average the LSTM does **not** beat the naive persistence "
        "baseline on price error, and it beats it in **0/4** walk-forward windows. Daily gold is "
        "close to a random walk, so “predict tomorrow = today” is a very strong competitor. This "
        "dashboard reports that transparently instead of quoting a flattering headline accuracy a "
        "coin-flip would also achieve.", icon="⚖️")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("XAU/USD — full history (2005 → 2026)")
        st.altair_chart(series_line(df, "Gold_close", "Gold $/oz", height=380),
                        use_container_width=True)
    with right:
        st.subheader("Model configuration")
        cfg = pd.DataFrame({"Setting": MODEL_CFG.keys(), "Value": MODEL_CFG.values()})
        st.dataframe(cfg, hide_index=True, use_container_width=True, height=460)


# --------------------------------------------------------------------------- #
# PAGE: Dataset & Features
# --------------------------------------------------------------------------- #
def page_dataset():
    df = load_dataset()
    st.title("Dataset & Features")
    st.caption("Merged, validated XAU/USD dataset and the exact feature set fed to the model "
               "(source: `src/feature_engineering.py`).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", "5,405")
    c2.metric("Date range", "2005 → 2026")
    c3.metric("Raw columns", "10")
    c4.metric("Model features", "23")

    t1, t2, t3 = st.tabs(["Feature set (23)", "Sources & latest row", "Column explorer"])

    with t1:
        feat_df = pd.DataFrame(
            [{"#": i, "Feature": n, "Definition": d, "Type": k}
             for i, (n, d, k) in enumerate(FEATURES, 1)])
        st.dataframe(feat_df, hide_index=True, use_container_width=True, height=560)

    with t2:
        a, b = st.columns(2)
        with a:
            st.subheader("Data sources (6, free)")
            st.dataframe(pd.DataFrame(DATA_SOURCES, columns=["Source", "Ticker", "Raw file"]),
                         hide_index=True, use_container_width=True)
            st.subheader("Latest observation")
            latest = df.iloc[-1]
            st.dataframe(pd.DataFrame({"Column": df.columns,
                                       "Value": [f"{latest[c]:,.2f}" for c in df.columns]}),
                         hide_index=True, use_container_width=True)
        with b:
            st.subheader("Recent rows")
            st.dataframe(df.tail(12).iloc[::-1], use_container_width=True, height=470)

    with t3:
        col = st.selectbox("Column", list(df.columns),
                           index=list(df.columns).index("Gold_close"))
        st.altair_chart(series_line(df, col, col, height=360), use_container_width=True)
        st.subheader("Summary statistics")
        st.dataframe(df[col].describe().to_frame().T.style.format("{:,.2f}"),
                     use_container_width=True)

    if (PLOTS / "data_validation_columns.png").exists():
        with st.expander("Data validation — all columns over time"):
            st.image(str(PLOTS / "data_validation_columns.png"), use_container_width=True)


# --------------------------------------------------------------------------- #
# PAGE: Walk-Forward Evaluation
# --------------------------------------------------------------------------- #
def page_walkforward():
    wf = load_wf()
    st.title("Walk-Forward Evaluation")
    st.caption("Each window trains on all data up to its cut-off and tests on the next contiguous "
               "block. The naive persistence baseline is scored on the same block every time.")
    if not wf:
        st.info("`results/walk_forward_results.json` not found. Run `python src/train.py`.")
        return

    agg = wf_aggregate(wf)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean MAE ($)", f"{agg['model']['mae']:,.2f}", f"naive {agg['naive']['mae']:,.2f}",
              delta_color="off")
    c2.metric("Mean RMSE ($)", f"{agg['model']['rmse']:,.2f}", f"naive {agg['naive']['rmse']:,.2f}",
              delta_color="off")
    c3.metric("Mean MAPE", f"{agg['model']['mape']:.2f}%", f"naive {agg['naive']['mape']:.2f}%",
              delta_color="off")
    c4.metric("Mean directional acc.", f"{agg['model']['directional_accuracy']:.1f}%",
              f"naive {agg['naive']['directional_accuracy']:.1f}%", delta_color="off")

    st.subheader("Per-window results (out-of-sample)")
    table = []
    for w in wf:
        m, nv = w["model"], w["naive"]
        table.append({
            "Window": w["window"],
            "Test period": f"{w['test_start_date']} → {w['test_end_date']}",
            "N": m["n"],
            "MAE LSTM": round(m["mae"], 2), "MAE naive": round(nv["mae"], 2),
            "RMSE LSTM": round(m["rmse"], 2), "RMSE naive": round(nv["rmse"], 2),
            "MAPE LSTM": f"{m['mape']:.2f}%", "MAPE naive": f"{nv['mape']:.2f}%",
            "Dir LSTM": f"{m['directional_accuracy']:.1f}%",
            "Dir naive": f"{nv['directional_accuracy']:.1f}%",
            "Verdict": "✓ beats naive" if w["model_beats_naive_mae"] else "✗ loses to naive",
        })
    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("MAE per window — LSTM vs naive (log scale)")
        st.altair_chart(wf_grouped_bar(wf, "mae", "MAE ($, log)", logy=True),
                        use_container_width=True)
    with g2:
        st.subheader("Directional accuracy per window")
        st.altair_chart(wf_grouped_bar(wf, "directional_accuracy", "Directional accuracy (%)"),
                        use_container_width=True)

    if (PLOTS / "walk_forward_windows.png").exists():
        st.subheader("Actual vs. predicted per window")
        st.image(str(PLOTS / "walk_forward_windows.png"), use_container_width=True)


# --------------------------------------------------------------------------- #
# PAGE: Forecast
# --------------------------------------------------------------------------- #
def page_forecast():
    df = load_dataset()
    fc = load_forecast()
    st.title("Future Forecast")
    st.caption("Day 1 is a genuine model output; days 2+ are a clearly-labelled heuristic "
               "roll-forward, not a learned multi-step forecast.")
    if fc is None:
        st.info("`results/future_forecast.csv` not found. Run `python src/forecast.py`.")
        return

    model_row = fc[fc["Type"] == "MODEL OUTPUT"]
    day1 = float(model_row["Predicted_Gold"].iloc[0])
    last = float(df["Gold_close"].iloc[-1])
    delta = (day1 / last - 1) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Last observed close", f"${last:,.2f}", f"{df.index[-1].date()}", delta_color="off")
    c2.metric("Day-1 model output", f"${day1:,.2f}", f"{delta:+.2f}% vs last close")
    c3.metric("Horizon", f"{len(fc)} days", f"1 model + {len(fc)-1} heuristic", delta_color="off")

    st.warning(
        f"**Do not trust the day-1 number as actionable.** The LSTM systematically under-predicts "
        f"during strong uptrends and never beats the naive baseline. Gold has roughly doubled since "
        f"2024 into an extreme regime, so the model regresses toward more typical levels and prints "
        f"${day1:,.2f} — not a plausible one-day move from ${last:,.2f}. The honest point forecast "
        f"for tomorrow is the **naive estimate = last close = ${last:,.2f}**.", icon="⚠️")

    st.subheader("Recent history + labelled projection")
    hist = df["Gold_close"].tail(90).rename("Observed").reset_index()
    fc2 = fc.reset_index()
    base = alt.Chart(hist).mark_line(color=GOLD, strokeWidth=2).encode(
        x=alt.X("Date:T", axis=_axis(None)),
        y=alt.Y("Observed:Q", axis=_axis("Gold $/oz"), scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Observed:Q", format=",.2f")])
    heur = alt.Chart(fc2).mark_line(color=RED, strokeDash=[4, 3]).encode(
        x="Date:T", y=alt.Y("Predicted_Gold:Q", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Predicted_Gold:Q", format=",.2f"), "Type:N"])
    dot = alt.Chart(fc2[fc2["Type"] == "MODEL OUTPUT"]).mark_point(
        color=GOLD, size=150, filled=True).encode(
        x="Date:T", y="Predicted_Gold:Q",
        tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Predicted_Gold:Q", format=",.2f"), "Type:N"])
    st.altair_chart((base + heur + dot).properties(height=360).configure_view(strokeWidth=0),
                    use_container_width=True)

    a, b = st.columns([1, 1])
    with a:
        st.subheader("Forecast table (exact)")
        show = fc.copy(); show.index = show.index.date
        st.dataframe(show, use_container_width=True, height=430)
    with b:
        st.subheader("Live re-run of the deployed model")
        st.caption("Loads `gold_lstm.pt`, feeds the latest 60 days, and predicts the next trading "
                   "day — reproducing `src/forecast.py`.")
        if st.button("▶ Run next-day prediction", type="primary"):
            r = live_next_day()
            if r is None:
                st.error("Model checkpoint not found in `models/saved_models/`.")
            else:
                d = (r["day1"] / r["last"] - 1) * 100
                st.metric("Day-1 model output (live)", f"${r['day1']:,.2f}", f"{d:+.2f}% vs close")
                st.caption(f"Input: latest {r['seq_len']} days × {r['n_features']} features · "
                           f"inference {r['latency']:.1f} ms (CPU) · last close "
                           f"${r['last']:,.2f} on {r['last_date']}")
        if (PLOTS / "future_forecast.png").exists():
            st.image(str(PLOTS / "future_forecast.png"), use_container_width=True)


# --------------------------------------------------------------------------- #
# PAGE: Reports
# --------------------------------------------------------------------------- #
def page_reports():
    st.title("Generated Reports")
    st.caption("Rendered verbatim from the pipeline's markdown artifacts.")
    reports = {
        "Metrics Report": "results/metrics_report.md",
        "Walk-Forward Log": "results/evaluation_log.md",
        "Future Forecast": "results/future_forecast_report.md",
        "Data Validation": "data/data_validation_report.md",
    }
    for tab, (title, rel) in zip(st.tabs(list(reports.keys())), reports.items()):
        with tab:
            text = load_text(rel)
            st.markdown(text if text else f"`{rel}` not found — run the pipeline to generate it.")


# --------------------------------------------------------------------------- #
def main():
    if not DATA.exists():
        st.error("Processed dataset not found. Run `python src/data_pipeline.py` first.")
        return
    page = sidebar()
    {
        "Overview": page_overview,
        "Dataset & Features": page_dataset,
        "Walk-Forward Evaluation": page_walkforward,
        "Forecast": page_forecast,
        "Reports": page_reports,
    }[page]()


if __name__ == "__main__":
    main()
