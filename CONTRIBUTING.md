# Contributing to AURUM AI

Thanks for your interest! This project has one overriding value that every
contribution must respect:

> **Integrity over impressiveness.** We never hide a weak result behind a
> flattering metric. The naive baseline is reported next to every model, every
> time, and no change may introduce data or model leakage.

## Ground rules

1. **No leakage, ever.**
   - Scalers are fit on the **training window only**.
   - Every feature must be computed from **past information only** (rolling
     windows, lags, causal EWMAs). If you add a feature, add a test proving it
     is causal (see `tests/test_pipeline.py::test_feature_row_is_causal`).
   - The deployable model may train on all data, but it is **never scored** —
     only the walk-forward windows produce reported metrics.

2. **Keep the honesty visible.** If a new model beats naive, great — it must be
   measured the same way and reported the same way whether the news is good or
   bad.

3. **One source of truth.** The model architecture lives only in
   `src/model.py`; config lives only in `src/config.py`. Do not re-define either.

## Dev setup

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pytest -q                                            # must be green before a PR
```

## Workflow

1. Create a feature branch.
2. Make your change; add/adjust tests.
3. Run `pytest -q` and, for pipeline changes, run the relevant stage
   (`python src/train.py`) to confirm reports regenerate.
4. Run `ruff check src app.py` (optional but appreciated).
5. Open a PR describing **what changed and how you verified no leakage was
   introduced.**

## Good first issues

- Add a new causal feature (with a causality test).
- Add another classical baseline (e.g. Theta, ETS) via `src/baselines.py`.
- Add a weekly/monthly-horizon experiment where macro features may carry signal.
