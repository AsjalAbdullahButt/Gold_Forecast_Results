# Future Forecast

_Generated: 2026-07-07 22:50:23_

- Last observed gold close: **4178.80** on **2026-07-07**

## Day 1 — genuine model output

The model's only true prediction is the **next trading day**, because every input feature for it is real observed history:

> **4181.70** &nbsp; (80% interval **4120.01 – 4244.33**, +0.07% vs last close)

> ℹ️ The model now predicts the next-day **log-return** and reconstructs a price, so its point forecast sits sensibly next to the last close rather than regressing toward a stale training range. Even so, walk-forward evaluation shows it does **not** reliably beat the naive baseline (predict tomorrow = today) — so the interval, not the point, is the honest takeaway here.

## Days 2–15 — HEURISTIC, not a learned forecast

To step beyond day 1 the model would need future values of oil, the USD index, real rates, inflation expectations and VIX — which it was never trained to produce. Rather than **invent** those with made-up correlation rules, this roll-forward **holds every non-target feature constant** at its last observed value and widens the interval like a random walk (∝ √h). It is a mechanical extrapolation, explicitly labelled a heuristic. **Do not read days 2+ as a model forecast.**

| Date                |   Predicted_Gold |   Lower_80 |   Upper_80 | Type                               |
|:--------------------|-----------------:|-----------:|-----------:|:-----------------------------------|
| 2026-07-08 00:00:00 |          4181.7  |    4120.01 |    4244.33 | MODEL OUTPUT                       |
| 2026-07-09 00:00:00 |          4184.73 |    4097.68 |    4273.62 | HEURISTIC (features held constant) |
| 2026-07-10 00:00:00 |          4187.85 |    4081.41 |    4297.07 | HEURISTIC (features held constant) |
| 2026-07-13 00:00:00 |          4190.99 |    4068.24 |    4317.45 | HEURISTIC (features held constant) |
| 2026-07-14 00:00:00 |          4194.29 |    4057.18 |    4336.04 | HEURISTIC (features held constant) |
| 2026-07-15 00:00:00 |          4197.49 |    4047.41 |    4353.13 | HEURISTIC (features held constant) |
| 2026-07-16 00:00:00 |          4200.81 |    4038.81 |    4369.3  | HEURISTIC (features held constant) |
| 2026-07-17 00:00:00 |          4204.14 |    4031.06 |    4384.66 | HEURISTIC (features held constant) |
| 2026-07-20 00:00:00 |          4207.6  |    4024.1  |    4399.47 | HEURISTIC (features held constant) |
| 2026-07-21 00:00:00 |          4210.94 |    4017.59 |    4413.6  | HEURISTIC (features held constant) |
| 2026-07-22 00:00:00 |          4214.06 |    4011.36 |    4427.01 | HEURISTIC (features held constant) |
| 2026-07-23 00:00:00 |          4217.58 |    4005.91 |    4440.43 | HEURISTIC (features held constant) |
| 2026-07-24 00:00:00 |          4220.97 |    4000.72 |    4453.36 | HEURISTIC (features held constant) |
| 2026-07-27 00:00:00 |          4224.13 |    3995.62 |    4465.71 | HEURISTIC (features held constant) |
| 2026-07-28 00:00:00 |          4227.55 |    3991.06 |    4478.06 | HEURISTIC (features held constant) |