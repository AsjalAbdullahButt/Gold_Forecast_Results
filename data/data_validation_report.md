# Data Validation Report

_Generated: 2026-07-07 22:59:07_

## Dataset summary

- Rows: **5,405**
- Date range: **2005-01-03 → 2026-07-07**
- Columns (10): `Gold_open, Gold_high, Gold_low, Gold_close, Gold_volume, Oil_Price, USD_Index, Real_Rate_10Y, Inflation_Exp_10Y, VIX`

## Merge & cleaning notes / sanity checks

- ✅ Strict inner-join across all 6 sources: 5362 rows survive (2005-01-03 -> 2026-07-06).
- ✅ Aligned to gold trading calendar: 5405 gold rows -> 5405 complete rows after ffill(limit=5) and dropping incomplete leading rows.
- ✅ NaNs filled per macro column (pre-ffill): {'Real_Rate_10Y': 40, 'Inflation_Exp_10Y': 40, 'VIX': 4, 'Oil_Price': 1, 'USD_Index': 2}
- ✅ Calendar gaps > 7 days: 0 (weekends/holidays expected).
- ✅ OK: Gold_close range [412.60, 5318.40] (expected [200, 7000]).
- ✅ OK: Oil_Price range [-37.63, 145.29] (expected [-40, 160]).
- ✅ OK: USD_Index range [71.33, 114.11] (expected [70, 130]).
- ✅ OK: Real_Rate_10Y range [-1.19, 3.15] (expected [-2.5, 3.5]).
- ✅ OK: Inflation_Exp_10Y range [0.04, 3.02] (expected [0.0, 4.0]).
- ✅ OK: VIX range [9.14, 82.69] (expected [8, 90]).
- ✅ Remaining NaNs: 0; infinities: 0.
- ✅ Continuity: Gold_close on 2024-12-31 = 2629.20 (reference spot close ~2624.61; futures basis differs slightly).
- ✅ Latest row: 2026-07-07 Gold_close = 4178.80.
- ✅ Saved column overview plot -> results\plots\data_validation_columns.png

## Per-column statistics

|                   |    mean |      std |    min |     25% |     50% |     75% |       max |
|:------------------|--------:|---------:|-------:|--------:|--------:|--------:|----------:|
| Gold_open         | 1515.50 |   815.24 | 412.00 | 1117.70 | 1317.40 | 1779.60 |   5415.70 |
| Gold_high         | 1523.91 |   821.73 | 413.60 | 1123.60 | 1322.70 | 1789.40 |   5586.20 |
| Gold_low          | 1506.67 |   808.02 | 410.10 | 1109.80 | 1312.50 | 1771.80 |   5301.60 |
| Gold_close        | 1515.42 |   814.88 | 412.60 | 1116.40 | 1317.40 | 1779.20 |   5318.40 |
| Gold_volume       | 4824.44 | 25913.44 |   0.00 |   38.00 |  150.00 |  543.00 | 386334.00 |
| Oil_Price         |   71.79 |    20.99 | -37.63 |   56.59 |   70.03 |   87.38 |    145.29 |
| USD_Index         |   90.47 |     9.62 |  71.33 |   81.43 |   91.85 |   98.04 |    114.11 |
| Real_Rate_10Y     |    0.91 |     1.01 |  -1.19 |    0.23 |    0.79 |    1.80 |      3.15 |
| Inflation_Exp_10Y |    2.10 |     0.40 |   0.04 |    1.86 |    2.21 |    2.36 |      3.02 |
| VIX               |   19.15 |     8.57 |   9.14 |   13.50 |   16.83 |   22.08 |     82.69 |

## Visual check

See `results/plots/data_validation_columns.png` — every column plotted over time. Confirm: gold rises to ~4,000+ in 2026; the real interest rate stays roughly within -2% to 3%; VIX spikes in 2008/2020; oil goes briefly negative in Apr-2020.

> **Gate:** modeling must not proceed if any ❌ appears above or if the plotted series look broken.
