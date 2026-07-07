# Future Forecast

_Generated: 2026-07-07 18:06:39_

- Last observed gold close: **4178.80** on **2026-07-07**

## Day 1 — genuine model output

The model's only true prediction is the **next trading day**, because every input feature for it is real observed history:

> **3200.12** (vs 4178.80 last close, -23.42%)

> ⚠️ **Do not trust this number.** As the walk-forward evaluation showed, this LSTM systematically **under-predicts during strong uptrends** and never beats the naive baseline. Gold has roughly doubled since 2024 into an extreme, historically rare regime, so the model — regressing toward more typical levels — prints a next-day value far below spot, which is not a plausible one-day move. The honest point forecast for tomorrow is the **naive estimate = last close = 4178.80**, which this model does not beat. This section is kept only to show the model's genuine (poor) output, not as an actionable forecast.

## Days 2–15 — HEURISTIC, not a learned forecast

To step beyond day 1 the model would need future values of oil, the USD index, real rates, inflation expectations and VIX — which it was never trained to produce. Rather than **invent** those with made-up correlation rules, this roll-forward **holds every non-target feature constant** at its last observed value. The result is a mechanical extrapolation, explicitly labelled a heuristic. **Do not read days 2+ as a model forecast.**

| Date                |   Predicted_Gold | Type                               |
|:--------------------|-----------------:|:-----------------------------------|
| 2026-07-08 00:00:00 |          3200.12 | MODEL OUTPUT                       |
| 2026-07-09 00:00:00 |          3191.12 | HEURISTIC (features held constant) |
| 2026-07-10 00:00:00 |          3188.23 | HEURISTIC (features held constant) |
| 2026-07-13 00:00:00 |          3185.75 | HEURISTIC (features held constant) |
| 2026-07-14 00:00:00 |          3183.53 | HEURISTIC (features held constant) |
| 2026-07-15 00:00:00 |          3181.58 | HEURISTIC (features held constant) |
| 2026-07-16 00:00:00 |          3179.88 | HEURISTIC (features held constant) |
| 2026-07-17 00:00:00 |          3178.42 | HEURISTIC (features held constant) |
| 2026-07-20 00:00:00 |          3177.19 | HEURISTIC (features held constant) |
| 2026-07-21 00:00:00 |          3176.15 | HEURISTIC (features held constant) |
| 2026-07-22 00:00:00 |          3175.29 | HEURISTIC (features held constant) |
| 2026-07-23 00:00:00 |          3174.58 | HEURISTIC (features held constant) |
| 2026-07-24 00:00:00 |          3173.99 | HEURISTIC (features held constant) |
| 2026-07-27 00:00:00 |          3173.51 | HEURISTIC (features held constant) |
| 2026-07-28 00:00:00 |          3173.12 | HEURISTIC (features held constant) |