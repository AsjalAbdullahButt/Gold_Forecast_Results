"""
config.py
=========
Single source of truth for paths and hyper-parameters. Everything downstream
(training, forecasting, the Streamlit app, the tests) imports from here so there
are no scattered magic numbers or duplicated constants.

The values can be overridden from the environment (prefix ``GOLD_``) or by
constructing :class:`Config` directly in a notebook / test, which keeps runs
reproducible and configurable without editing source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (resolved relative to the project root, i.e. the parent of ``src``)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED = PROCESSED_DIR / "gold_dataset.csv"
VALIDATION_REPORT = ROOT / "data" / "data_validation_report.md"
MODELS_DIR = ROOT / "models" / "saved_models"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

for _d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env(name: str, default, cast):
    val = os.environ.get(f"GOLD_{name}")
    return cast(val) if val is not None else default


@dataclass
class Config:
    """All tunable knobs for the pipeline. Immutable-ish; copy to experiment."""

    # -- data --------------------------------------------------------------- #
    start: str = field(default_factory=lambda: _env("START", "2005-01-01", str))

    # -- sequence model ----------------------------------------------------- #
    seq_len: int = field(default_factory=lambda: _env("SEQ_LEN", 60, int))
    hidden: int = field(default_factory=lambda: _env("HIDDEN", 64, int))
    lstm_layers: int = field(default_factory=lambda: _env("LAYERS", 2, int))
    dropout: float = field(default_factory=lambda: _env("DROPOUT", 0.2, float))
    # Bidirectional preserves the project's "Bi-LSTM" identity. It is NOT leakage
    # (every timestep in a window precedes the predicted day); set to False for a
    # strictly causal LSTM, which is the more principled choice for forecasting.
    bidirectional: bool = field(
        default_factory=lambda: _env("BIDIRECTIONAL", True, lambda s: s.lower() != "false"))

    # -- optimisation ------------------------------------------------------- #
    epochs: int = field(default_factory=lambda: _env("EPOCHS", 40, int))
    batch: int = field(default_factory=lambda: _env("BATCH", 64, int))
    lr: float = field(default_factory=lambda: _env("LR", 1e-3, float))
    patience: int = field(default_factory=lambda: _env("PATIENCE", 6, int))

    # -- evaluation & uncertainty ------------------------------------------ #
    n_windows: int = field(default_factory=lambda: _env("N_WINDOWS", 4, int))
    mc_samples: int = field(default_factory=lambda: _env("MC_SAMPLES", 200, int))
    ci: float = 0.80  # central prediction interval reported (80%)

    # -- forecasting -------------------------------------------------------- #
    horizon: int = field(default_factory=lambda: _env("HORIZON", 15, int))

    # -- reproducibility ---------------------------------------------------- #
    seed: int = field(default_factory=lambda: _env("SEED", 42, int))

    def as_dict(self) -> dict:
        return asdict(self)


# A ready-to-use default instance most callers can just import.
CFG = Config()

# The target the model actually learns: next-day log-return of the gold close.
# Prices are near-random-walk and non-stationary; log-returns are (roughly)
# stationary and mean ~0, so the model can no longer be trapped inside its
# training price range — the single biggest fix in this refactor.
TARGET_PRICE = "Gold_close"
TARGET_RETURN = "Gold_logret"
