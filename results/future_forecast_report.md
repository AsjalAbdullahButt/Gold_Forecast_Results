# Future Forecast

_Generated: 2026-07-07 23:10:23_

- Last observed gold close: **4178.80** on **2026-07-07**

## Day 1 — genuine model output

The model's only true prediction is the **next trading day**, because every input feature for it is real observed history:

> **4182.85** &nbsp; (80% interval **4122.94 – 4243.62**, +0.10% vs last close)

> ℹ️ The model now predicts the next-day **log-return** and reconstructs a price, so its point forecast sits sensibly next to the last close rather than regressing toward a stale training range. Even so, walk-forward evaluation shows it does **not** reliably beat the naive baseline (predict tomorrow = today) — so the interval, not the point, is the honest takeaway here.

## Days 2–15 — HEURISTIC, not a learned forecast

To step beyond day 1 the model would need future values of oil, the USD index, real rates, inflation expectations and VIX — which it was never trained to produce. Rather than **invent** those with made-up correlation rules, this roll-forward **holds every non-target feature constant** at its last observed value and widens the interval like a random walk (∝ √h). It is a mechanical extrapolation, explicitly labelled a heuristic. **Do not read days 2+ as a model forecast.**

| Date                |   Predicted_Gold |   Lower_80 |   Upper_80 | Type                               |
|:--------------------|-----------------:|-----------:|-----------:|:-----------------------------------|
| 2026-07-08 00:00:00 |          4182.85 |    4122.94 |    4243.62 | MODEL OUTPUT                       |
| 2026-07-09 00:00:00 |          4188.94 |    4104.35 |    4275.27 | HEURISTIC (features held constant) |
| 2026-07-10 00:00:00 |          4196.15 |    4092.61 |    4302.31 | HEURISTIC (features held constant) |
| 2026-07-13 00:00:00 |          4204.32 |    4084.76 |    4327.38 | HEURISTIC (features held constant) |
| 2026-07-14 00:00:00 |          4212.83 |    4079.11 |    4350.93 | HEURISTIC (features held constant) |
| 2026-07-15 00:00:00 |          4222.02 |    4075.44 |    4373.86 | HEURISTIC (features held constant) |
| 2026-07-16 00:00:00 |          4231.17 |    4072.73 |    4395.77 | HEURISTIC (features held constant) |
| 2026-07-17 00:00:00 |          4240.18 |    4070.67 |    4416.76 | HEURISTIC (features held constant) |
| 2026-07-20 00:00:00 |          4249.61 |    4069.63 |    4437.54 | HEURISTIC (features held constant) |
| 2026-07-21 00:00:00 |          4258.83 |    4068.93 |    4457.6  | HEURISTIC (features held constant) |
| 2026-07-22 00:00:00 |          4268.14 |    4068.76 |    4477.3  | HEURISTIC (features held constant) |
| 2026-07-23 00:00:00 |          4277.57 |    4069.07 |    4496.74 | HEURISTIC (features held constant) |
| 2026-07-24 00:00:00 |          4286.82 |    4069.56 |    4515.67 | HEURISTIC (features held constant) |
| 2026-07-27 00:00:00 |          4296.24 |    4070.51 |    4534.49 | HEURISTIC (features held constant) |
| 2026-07-28 00:00:00 |          4305.3  |    4071.37 |    4552.67 | HEURISTIC (features held constant) |