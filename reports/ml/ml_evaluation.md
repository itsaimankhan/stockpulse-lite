# Phase 3 — Chronological Revenue Forecast Evaluation

- **Split:** Chronological (test periods: `2011-09, 2011-10, 2011-11`, train rows: `98,320`, test rows: `14,748`)
- **Naive Baseline (`lag_1_rev`):** MAE `177.42` | RMSE `1550.45` | R² `0.1054`
- **Linear Regression:** MAE `232.69` | RMSE `1541.70` | R² `0.1155`

## Limitations & Viva Notes
- Zero future leakage: all lags and rolling means are shifted strictly backward inside each `stockcode`.
- Missing months are filled on a complete monthly grid so lags never jump across inactive periods.
- No profit/margin claims are made because cost data is absent.
