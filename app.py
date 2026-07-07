"""
AURUM AI — Gold Price Forecasting, Honestly Evaluated
=====================================================
A premium fintech-style Streamlit dashboard that surfaces every artifact this
repo produces, using only exact values read from the project. It never dresses
up the result: on daily gold, the models do NOT beat a naive persistence
baseline, and the app says so — prominently.

Everything the model does at inference is loaded through the SAME
``model.load_deployed`` used by ``src/forecast.py`` (one architecture, no inline
re-definition that can drift from the saved weights).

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
import plotly.graph_objects as go

# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from config import (PROCESSED, MODELS_DIR, RESULTS_DIR, PLOTS_DIR, CFG,  # noqa: E402
                    TARGET_RETURN)
from feature_engineering import (feature_matrix, FEATURE_COLUMNS,  # noqa: E402
                                 FEATURE_DEFINITIONS)

# ---- Brand palette (validated: CVD ≥ 12, contrast ≥ 3:1 on dark) ----------- #
GOLD = "#f2ca50"
GOLD_DK = "#c9a227"
CYAN = "#4fc3f7"     # LightGBM
PURPLE = "#b388ff"   # ARIMA
CORAL = "#e57373"
GREY = "#99907c"     # Naive baseline (reference series -> neutral)
BG = "#0e1213"
CARD = "#171b1d"
INK = "#e9ebed"
MUTED = "#9aa1a7"
GRID = "#262b2d"

MODEL_COLORS = {"LSTM (Bi)": GOLD, "LSTM": GOLD, "LightGBM": CYAN,
                "ARIMA(1,1,1)": PURPLE, "Naive persistence": GREY}

st.set_page_config(page_title="AURUM AI — Gold Forecasting", page_icon="🪙",
                   layout="wide", initial_sidebar_state="expanded")


# --------------------------------------------------------------------------- #
# Global CSS — luxury dark / gold
# --------------------------------------------------------------------------- #
def inject_css():
    st.markdown(f"""
    <style>
      .stApp {{ background:
          radial-gradient(1200px 600px at 80% -10%, #1c2224 0%, {BG} 55%); }}
      #MainMenu, footer {{ visibility: hidden; }}
      .block-container {{ padding-top: 2.2rem; max-width: 1280px; }}

      .aurum-hero {{
        border: 1px solid {GRID}; border-radius: 18px; padding: 26px 30px;
        background: linear-gradient(135deg, rgba(242,202,80,.10), rgba(23,27,29,.6));
        box-shadow: 0 8px 40px rgba(0,0,0,.35); margin-bottom: 8px; }}
      .aurum-brand {{ font-size: 2.15rem; font-weight: 800; letter-spacing: .5px;
        background: linear-gradient(90deg, {GOLD}, #fff2c8 60%, {GOLD_DK});
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
      .aurum-sub {{ color: {MUTED}; font-size: .98rem; margin-top: 2px; }}
      .pill {{ display:inline-block; padding:3px 11px; border-radius:999px;
        font-size:.72rem; font-weight:600; border:1px solid {GRID};
        color:{GOLD}; background:rgba(242,202,80,.08); margin-right:6px; }}

      .metric-card {{ background:{CARD}; border:1px solid {GRID}; border-radius:14px;
        padding:16px 18px; height:100%; }}
      .metric-card .lab {{ color:{MUTED}; font-size:.78rem; text-transform:uppercase;
        letter-spacing:.6px; }}
      .metric-card .val {{ color:{INK}; font-size:1.7rem; font-weight:700; margin-top:2px; }}
      .metric-card .sub {{ font-size:.82rem; margin-top:2px; }}
      .up {{ color:#57d38c; }} .down {{ color:{CORAL}; }} .neu {{ color:{MUTED}; }}

      section[data-testid="stSidebar"] {{ background:{CARD}; border-right:1px solid {GRID}; }}
      div[data-testid="stMetricValue"] {{ color:{INK}; }}
      .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
      .stTabs [data-baseweb="tab"] {{ background:{CARD}; border-radius:10px 10px 0 0; }}
      h1,h2,h3 {{ color:{INK}; }}
      .honest {{ border-left:4px solid {GOLD}; background:rgba(242,202,80,.07);
        padding:14px 18px; border-radius:0 12px 12px 0; color:{INK}; }}
    </style>""", unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "", tone: str = "neu"):
    st.markdown(f"""<div class="metric-card"><div class="lab">{label}</div>
      <div class="val">{value}</div>
      <div class="sub {tone}">{sub}</div></div>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(PROCESSED, index_col="Date", parse_dates=True)


@st.cache_data(show_spinner=False)
def load_features():
    df = load_dataset()
    X, close = feature_matrix(df)
    return X, close


@st.cache_data(show_spinner=False)
def load_wf() -> list[dict]:
    p = RESULTS_DIR / "walk_forward_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@st.cache_data(show_spinner=False)
def load_forecast():
    p = RESULTS_DIR / "future_forecast.csv"
    return pd.read_csv(p, index_col="Date", parse_dates=True) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_text(rel: str):
    p = ROOT / rel
    return p.read_text(encoding="utf-8") if p.exists() else None


@st.cache_resource(show_spinner=False)
def get_model():
    """Load the deployed model ONCE (same path as src/forecast.py)."""
    from model import load_deployed
    if not (MODELS_DIR / "gold_lstm.pt").exists():
        return None
    return load_deployed(MODELS_DIR)


def model_names(wf) -> list[str]:
    order = ["LSTM (Bi)", "LSTM", "LightGBM", "ARIMA(1,1,1)", "Naive persistence"]
    present = list(wf[0]["models"].keys()) if wf else []
    return [m for m in order if m in present]


def wf_mean(wf, name, key):
    return float(np.mean([w["models"][name][key] for w in wf]))


Z80 = 1.2815515594


def predict_day1(overrides: dict | None = None):
    """Run the deployed model on the latest window; optional last-row overrides."""
    from model import mc_dropout_predict, get_device
    bundle = get_model()
    if bundle is None:
        return None
    model, scalers, ckpt = bundle
    device = get_device(); model.to(device)
    seq_len = ckpt["seq_len"]
    X, close = load_features()
    resid = float(ckpt.get("resid_std", float(X[TARGET_RETURN].std())))
    data = X.to_numpy(np.float64).copy()
    if overrides:
        for col, val in overrides.items():
            if col in FEATURE_COLUMNS:
                data[-1, FEATURE_COLUMNS.index(col)] = val
    scaled = scalers.transform_X(data[None])[0]
    window = scaled[-seq_len:][None]
    t0 = time.perf_counter()
    m_scaled, s_scaled = mc_dropout_predict(model, window, device, samples=CFG.mc_samples)
    latency = (time.perf_counter() - t0) * 1000
    ret = float(scalers.inverse_y(m_scaled)[0])
    epi = float(s_scaled[0] * scalers.target.scale_[0])
    tot = float(np.hypot(epi, resid))
    last = float(close.iloc[-1])
    return {"day1": last * np.exp(ret), "last": last, "ret": ret,
            "lo": last * np.exp(ret - Z80 * tot), "hi": last * np.exp(ret + Z80 * tot),
            "latency": latency, "last_date": close.index[-1].date(),
            "seq_len": seq_len, "n_features": ckpt["n_features"]}


# --------------------------------------------------------------------------- #
# Plotly helpers
# --------------------------------------------------------------------------- #
def _layout(fig, height=380, ytitle=None, legend=True):
    fig.update_layout(
        height=height, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=12), margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showspikes=True,
                     spikecolor=MUTED, spikethickness=1, spikemode="across")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=ytitle)
    return fig


def price_chart(dates, values, height=420):
    fig = go.Figure(go.Scatter(
        x=dates, y=values, mode="lines", name="Gold close",
        line=dict(color=GOLD, width=1.8),
        fill="tozeroy", fillcolor="rgba(242,202,80,.06)"))
    fig.update_yaxes(range=[float(np.min(values)) * 0.96, float(np.max(values)) * 1.03])
    _layout(fig, height, "Gold $/oz", legend=False)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06),
                     rangeselector=dict(
                         bgcolor=CARD, activecolor=GOLD_DK, font=dict(color=INK),
                         buttons=[dict(count=1, label="1Y", step="year", stepmode="backward"),
                                  dict(count=3, label="3Y", step="year", stepmode="backward"),
                                  dict(count=5, label="5Y", step="year", stepmode="backward"),
                                  dict(step="all", label="All")]))
    return fig


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar(df, wf) -> str:
    with st.sidebar:
        st.markdown(f"<div class='aurum-brand' style='font-size:1.5rem'>AURUM AI</div>",
                    unsafe_allow_html=True)
        st.caption("Gold Forecasting · Honestly Evaluated")
        page = st.radio("Section", ["Overview", "Live Inference", "Dataset Explorer",
                                    "Features", "Model", "Walk-Forward", "Forecast",
                                    "Reports & Downloads"], label_visibility="collapsed")
        st.divider()
        n = len(df)
        st.caption(f"**Data** {df.index.min().date()} → {df.index.max().date()} · "
                   f"{n:,} rows · 6 sources")
        st.caption(f"**Model** {'2× Bi-LSTM' if CFG.bidirectional else 'LSTM'} · "
                   f"{CFG.seq_len}-day look-back · {len(FEATURE_COLUMNS)} features · "
                   "target = next-day log-return")
        if wf:
            names = [n for n in model_names(wf) if n != "Naive persistence"]
            wins = sum(sum(w["beats_naive_mae"].get(n, False) for n in names) for w in wf)
            chances = len(names) * len(wf)
            st.caption(f"**Verdict** models beat naive in {wins}/{chances} model-windows")
        st.divider()
        st.caption("Built with PyTorch · LightGBM · statsmodels · Streamlit")
    return page


# --------------------------------------------------------------------------- #
# PAGE: Overview
# --------------------------------------------------------------------------- #
def page_overview(df, wf):
    st.markdown(f"""<div class="aurum-hero">
      <div class="aurum-brand">AURUM AI</div>
      <div class="aurum-sub">Gold price forecasting, measured honestly against a naive
      persistence baseline across {len(wf) if wf else 4} walk-forward market regimes.</div>
      <div style="margin-top:10px">
        <span class="pill">Bi-LSTM</span><span class="pill">LightGBM</span>
        <span class="pill">ARIMA</span><span class="pill">MC-dropout intervals</span>
        <span class="pill">zero leakage</span></div></div>""", unsafe_allow_html=True)

    last = float(df["Gold_close"].iloc[-1]); prev = float(df["Gold_close"].iloc[-2])
    dod = (last / prev - 1) * 100
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Last close", f"${last:,.0f}", f"{dod:+.2f}% d/d",
                    "up" if dod >= 0 else "down")
    if wf:
        lstm = model_names(wf)[0]
        names = [n for n in model_names(wf) if n != "Naive persistence"]
        wins = sum(sum(w["beats_naive_mae"].get(n, False) for n in names) for w in wf)
        chances = len(names) * len(wf)
        cov = float(np.mean([w["lstm_interval_coverage_80"] for w in wf]))
        with c2:
            metric_card("Models beat naive", f"{wins}/{chances}", "the honest headline", "neu")
        with c3:
            metric_card(f"{lstm} MAPE", f"{wf_mean(wf, lstm, 'mape'):.2f}%",
                        f"naive {wf_mean(wf, 'Naive persistence', 'mape'):.2f}%", "neu")
        with c4:
            metric_card("80% interval coverage", f"{cov*100:.0f}%", "target 80% · calibrated", "up")

    st.markdown(f"""<div class="honest">⚖️ <b>The honest result.</b> On daily gold the
      Bi-LSTM, LightGBM and ARIMA all fail to beat “predict tomorrow = today”. Prices are
      close to a random walk, so persistence is a very strong competitor and directional
      accuracy sits near a coin flip. Switching the target to <b>log-returns</b> made the
      contest fair (no more level-extrapolation blow-ups) — and the model still doesn’t win.
      We report that plainly instead of quoting a flattering headline accuracy.</div>""",
                unsafe_allow_html=True)

    st.subheader("XAU (COMEX GC=F) — full history")
    st.plotly_chart(price_chart(df.index, df["Gold_close"].values),
                    width="stretch", config={"displayModeBar": False})


# --------------------------------------------------------------------------- #
# PAGE: Live Inference
# --------------------------------------------------------------------------- #
def page_live(df):
    st.title("⚡ Live Inference")
    st.caption("Loads the deployed Bi-LSTM once (cached), feeds the latest "
               f"{CFG.seq_len} days and predicts the next trading day — reproducing "
               "`src/forecast.py`.")
    if get_model() is None:
        st.error("Model checkpoint not found. Run `python src/train.py`.")
        return
    if st.button("▶ Run next-day prediction", type="primary"):
        with st.spinner("Running MC-dropout inference…"):
            r = predict_day1()
        st.session_state["live"] = r
    r = st.session_state.get("live")
    if r:
        d = r["ret"] * 100
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Day-1 model output", f"${r['day1']:,.2f}",
                        f"{d:+.2f}% vs close", "up" if d >= 0 else "down")
        with c2:
            metric_card("80% interval", f"${r['lo']:,.0f} – ${r['hi']:,.0f}",
                        "MC-dropout + return noise", "neu")
        with c3:
            metric_card("Inference latency", f"{r['latency']:.0f} ms",
                        f"{r['seq_len']}×{r['n_features']} on CPU", "neu")
        st.caption(f"Last close ${r['last']:,.2f} on {r['last_date']}. The interval — not "
                   "the point — is the honest takeaway: the point does not reliably beat naive.")
    else:
        st.info("Press the button to run the deployed model on the latest window.")


# --------------------------------------------------------------------------- #
# PAGE: Dataset Explorer
# --------------------------------------------------------------------------- #
def page_dataset(df):
    st.title("Dataset Explorer")
    st.caption("Merged, validated COMEX gold-futures dataset with six free macro/market "
               "sources. Filter, inspect and export any slice.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Rows", f"{len(df):,}")
    with c2: metric_card("Date range", f"{df.index.min().year}–{df.index.max().year}")
    with c3: metric_card("Raw columns", f"{df.shape[1]}")
    with c4: metric_card("Model features", f"{len(FEATURE_COLUMNS)}")

    lo, hi = df.index.min().date(), df.index.max().date()
    rng = st.slider("Date range", min_value=lo, max_value=hi, value=(lo, hi))
    sub = df.loc[str(rng[0]):str(rng[1])]
    col = st.selectbox("Column", list(df.columns),
                       index=list(df.columns).index("Gold_close"))
    fig = go.Figure(go.Scatter(x=sub.index, y=sub[col], mode="lines",
                               line=dict(color=GOLD, width=1.6), name=col))
    _layout(fig, 360, col, legend=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    a, b = st.columns([1, 1])
    with a:
        st.subheader("Summary statistics")
        st.dataframe(sub[col].describe().to_frame().T.style.format("{:,.3f}"),
                     width="stretch")
    with b:
        st.subheader("Latest rows")
        st.dataframe(sub.tail(10).iloc[::-1], width="stretch", height=340)
    st.download_button("⬇ Download filtered slice (CSV)",
                       sub.to_csv().encode("utf-8"),
                       file_name=f"gold_{rng[0]}_{rng[1]}.csv", mime="text/csv")


# --------------------------------------------------------------------------- #
# PAGE: Features
# --------------------------------------------------------------------------- #
def page_features():
    X, _ = load_features()
    st.title("Engineered Features")
    st.caption(f"{len(FEATURE_COLUMNS)} features — all computed from past information only "
               "(rolling windows, lags, causal EWMAs). No row sees its own future.")
    rows = [{"#": i, "Feature": n, "Definition": FEATURE_DEFINITIONS[n][0],
             "Group": FEATURE_DEFINITIONS[n][1]} for i, n in enumerate(FEATURE_COLUMNS, 1)]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=430)

    st.subheader("Feature correlation")
    st.caption("Diverging scale — how features co-move. Highly-correlated blocks explain "
               "why adding many gold-derived features buys little extra signal.")
    corr = X.corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns, zmid=0, zmin=-1, zmax=1,
        colorscale=[[0, CYAN], [0.5, CARD], [1, GOLD]], colorbar=dict(outlinewidth=0)))
    _layout(fig, 620, legend=False)
    fig.update_xaxes(tickangle=-45, showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# --------------------------------------------------------------------------- #
# PAGE: Model
# --------------------------------------------------------------------------- #
def page_model(wf):
    st.title("Model Architecture")
    st.caption("A single source of truth in `src/model.py`, imported everywhere — the app, "
               "training and forecasting all load the exact same architecture.")
    cfg = {
        "Architecture": f"{'Bidirectional ' if CFG.bidirectional else ''}LSTM (PyTorch)",
        "Target": "Next-day LOG-RETURN → price reconstructed as Cₜ = Cₜ₋₁·e^r̂",
        "LSTM layers": f"{CFG.lstm_layers} stacked{' · bidirectional' if CFG.bidirectional else ''}",
        "Hidden units": f"{CFG.hidden}/direction",
        "Dropout": f"{CFG.dropout} (also used for MC-dropout intervals)",
        "Look-back": f"{CFG.seq_len} trading days",
        "Epochs": f"{CFG.epochs} · early stopping (patience {CFG.patience})",
        "Batch / LR": f"{CFG.batch} / {CFG.lr:g} (Adam, MSE)",
        "Scaling": "StandardScaler, fit on train window only (no leakage)",
        "Uncertainty": f"MC-dropout ({CFG.mc_samples} passes) + return-residual noise",
        "Walk-forward windows": f"{CFG.n_windows} (expanding)",
        "Baselines": "Naive persistence · LightGBM-on-returns · ARIMA(1,1,1)",
    }
    st.dataframe(pd.DataFrame({"Setting": cfg.keys(), "Value": cfg.values()}),
                 hide_index=True, width="stretch", height=470)
    st.markdown(f"""<div class="honest">🔒 <b>Why this is trustworthy.</b> The scaler is fit
      on the training window only; every feature is causal; the deployable model (trained on
      all data) is <i>never scored</i> — only the walk-forward windows are. The naive baseline
      is reported next to the model every single time.</div>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# PAGE: Walk-Forward
# --------------------------------------------------------------------------- #
def page_walkforward(wf):
    st.title("Walk-Forward Evaluation")
    st.caption("Each window trains up to its cut-off and tests on the next contiguous block. "
               "All models are scored on the same test days, next to the naive baseline.")
    if not wf:
        st.info("`results/walk_forward_results.json` not found. Run `python src/train.py`.")
        return
    names = model_names(wf)
    lstm = names[0]
    c = st.columns(4)
    with c[0]: metric_card(f"{lstm} MAE", f"${wf_mean(wf, lstm, 'mae'):,.2f}",
                           f"naive ${wf_mean(wf, 'Naive persistence', 'mae'):,.2f}", "neu")
    with c[1]: metric_card(f"{lstm} RMSE", f"${wf_mean(wf, lstm, 'rmse'):,.2f}",
                           f"naive ${wf_mean(wf, 'Naive persistence', 'rmse'):,.2f}", "neu")
    with c[2]: metric_card(f"{lstm} directional", f"{wf_mean(wf, lstm, 'directional_accuracy'):.1f}%",
                           "≈ coin flip", "neu")
    with c[3]: metric_card("Interval coverage",
                           f"{np.mean([w['lstm_interval_coverage_80'] for w in wf])*100:.0f}%",
                           "target 80%", "up")

    # grouped bar: MAE per window (log), model vs naive
    st.subheader("MAE per window — every model vs. naive (log scale)")
    fig = go.Figure()
    windows = [f"W{w['window']}" for w in wf]
    for name in names:
        fig.add_bar(x=windows, y=[w["models"][name]["mae"] for w in wf], name=name,
                    marker_color=MODEL_COLORS.get(name, MUTED))
    fig.update_yaxes(type="log")
    _layout(fig, 360, "MAE ($, log)")
    fig.update_layout(barmode="group")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.subheader("Per-window results")
    table = []
    for w in wf:
        row = {"Window": w["window"],
               "Test period": f"{w['test_start_date']} → {w['test_end_date']}", "N": w["n"]}
        for name in names:
            row[f"MAE · {name.split('(')[0].strip()}"] = round(w["models"][name]["mae"], 2)
        winners = [n for n in names if n != "Naive persistence" and w["beats_naive_mae"].get(n)]
        row["Verdict"] = ("✓ " + ", ".join(x.split("(")[0].strip() for x in winners)
                          if winners else "✗ none beat naive")
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")

    if (PLOTS_DIR / "walk_forward_windows.png").exists():
        st.subheader("Actual vs. predicted per window")
        st.image(str(PLOTS_DIR / "walk_forward_windows.png"), width="stretch")


# --------------------------------------------------------------------------- #
# PAGE: Forecast
# --------------------------------------------------------------------------- #
def page_forecast(df, fc):
    st.title("Future Forecast")
    st.caption("Day 1 is a genuine model output with an 80% interval; days 2+ are a clearly "
               "labelled heuristic roll-forward, not a learned multi-step forecast.")
    if fc is None:
        st.info("`results/future_forecast.csv` not found. Run `python src/forecast.py`.")
        return
    model_row = fc[fc["Type"] == "MODEL OUTPUT"]
    day1 = float(model_row["Predicted_Gold"].iloc[0])
    last = float(df["Gold_close"].iloc[-1]); delta = (day1 / last - 1) * 100
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Last close", f"${last:,.2f}", f"{df.index[-1].date()}", "neu")
    with c2: metric_card("Day-1 model output", f"${day1:,.2f}", f"{delta:+.2f}% vs close",
                         "up" if delta >= 0 else "down")
    with c3:
        lo = float(model_row["Lower_80"].iloc[0]); hi = float(model_row["Upper_80"].iloc[0])
        metric_card("Day-1 80% interval", f"${lo:,.0f} – ${hi:,.0f}", "calibrated band", "neu")

    hist = df["Gold_close"].tail(90)
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist.values, mode="lines", name="Observed",
                    line=dict(color=GOLD, width=2))
    fig.add_scatter(x=fc.index, y=fc["Upper_80"], mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fc.index, y=fc["Lower_80"], mode="lines", fill="tonexty",
                    fillcolor="rgba(79,195,247,.15)", line=dict(width=0), name="80% interval")
    fig.add_scatter(x=fc.index, y=fc["Predicted_Gold"], mode="lines+markers",
                    name="Projection", line=dict(color=CORAL, dash="dot", width=1.6))
    fig.add_scatter(x=model_row.index, y=model_row["Predicted_Gold"], mode="markers",
                    name="Day-1 MODEL OUTPUT", marker=dict(color=GOLD, size=13,
                    line=dict(color=BG, width=2)))
    _layout(fig, 400, "Gold $/oz")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    a, b = st.columns([1, 1])
    with a:
        st.subheader("Forecast table")
        show = fc.copy(); show.index = show.index.date
        st.dataframe(show, width="stretch", height=380)
        st.download_button("⬇ Download forecast (CSV)", fc.to_csv().encode("utf-8"),
                           file_name="future_forecast.csv", mime="text/csv")
    with b:
        _whatif(df)


def _whatif(df):
    st.subheader("🎛 What-If sensitivity")
    st.caption("Perturb the **latest** macro inputs and watch the model's next-day output "
               "move. This is a sensitivity probe of the trained model — not a validated "
               "causal forecast.")
    if get_model() is None:
        st.info("Train the model first to enable the simulator.")
        return
    X, _ = load_features()
    last = X.iloc[-1]
    vix = st.slider("VIX (fear index)", 8.0, 90.0, float(last["VIX"]), 0.5)
    rr = st.slider("10Y real rate (%)", -2.0, 4.0, float(last["Real_Rate_10Y"]), 0.05)
    infl = st.slider("10Y inflation exp. (%)", 0.0, 4.0, float(last["Inflation_Exp_10Y"]), 0.05)
    if st.button("Recompute next-day output", type="secondary"):
        base = predict_day1()
        what = predict_day1({"VIX": vix, "Real_Rate_10Y": rr, "Inflation_Exp_10Y": infl})
        diff = (what["day1"] / base["day1"] - 1) * 100
        cc = st.columns(2)
        with cc[0]: metric_card("Base output", f"${base['day1']:,.2f}", "current inputs", "neu")
        with cc[1]: metric_card("What-if output", f"${what['day1']:,.2f}",
                                f"{diff:+.2f}% vs base", "up" if diff >= 0 else "down")


# --------------------------------------------------------------------------- #
# PAGE: Reports & Downloads
# --------------------------------------------------------------------------- #
def page_reports(fc):
    st.title("Reports & Downloads")
    st.caption("Rendered verbatim from the pipeline's markdown artifacts.")
    reports = {"Metrics Report": "results/metrics_report.md",
               "Walk-Forward Log": "results/evaluation_log.md",
               "Future Forecast": "results/future_forecast_report.md",
               "Data Validation": "data/data_validation_report.md"}
    st.subheader("Download artifacts")
    cols = st.columns(len(reports) + 1)
    for col, (title, rel) in zip(cols, reports.items()):
        txt = load_text(rel)
        with col:
            if txt:
                st.download_button(f"⬇ {title}", txt.encode("utf-8"),
                                   file_name=Path(rel).name, mime="text/markdown")
    with cols[-1]:
        if fc is not None:
            st.download_button("⬇ Forecast CSV", fc.to_csv().encode("utf-8"),
                               file_name="future_forecast.csv", mime="text/csv")
    st.divider()
    for tab, (title, rel) in zip(st.tabs(list(reports.keys())), reports.items()):
        with tab:
            txt = load_text(rel)
            st.markdown(txt if txt else f"`{rel}` not found — run the pipeline to generate it.")


# --------------------------------------------------------------------------- #
def main():
    inject_css()
    if not PROCESSED.exists():
        st.error("Processed dataset not found. Run `python src/data_pipeline.py` first.")
        return
    df = load_dataset(); wf = load_wf(); fc = load_forecast()
    page = sidebar(df, wf)
    if page == "Overview": page_overview(df, wf)
    elif page == "Live Inference": page_live(df)
    elif page == "Dataset Explorer": page_dataset(df)
    elif page == "Features": page_features()
    elif page == "Model": page_model(wf)
    elif page == "Walk-Forward": page_walkforward(wf)
    elif page == "Forecast": page_forecast(df, fc)
    elif page == "Reports & Downloads": page_reports(fc)


if __name__ == "__main__":
    main()
