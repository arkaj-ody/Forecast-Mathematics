# Forecast Mathematics — EV fleet revenue forecasting

Forecasts the fleet's **daily dashboard revenue (ex VAT)** 1–43 days ahead, with calibrated intervals for days,
weeks and calendar months, under an honest rolling-origin protocol with a sealed, ledgered holdout.

| Part | Where | What |
|---|---|---|
| I–III | `revenue_forecast.ipynb` §1–§19, `revenue_forecast_README.md` | Data reconciliation, the incumbent SARIMAX airline model, anomalies and change points, driver RPH, bottom-up RPH |
| IV | `forecast_engine/` + `revenue_forecast.ipynb` Part IV | The forecasting engine: a shared referee, seven research streams, a pre-registered selection rule |
| Research record | `research_notes/Forecasting engine/` | Pre-registered plan, ADR, one notes file per research stream (derivations, results, verification) |

## Running

```
.venv\Scripts\python.exe -m pip install -r requirements.txt
set OMP_NUM_THREADS=2
.venv\Scripts\python.exe -m forecast_engine.selftest     # the referee reproduces Part I to the penny
```

Data come from the read-only warehouse snapshot in `exports/revenue_forecast/snapshot_*.csv`. Warehouse access
needs the `DWH_*` keys in a local `.env`, which is never committed. Driver-level data and the daily dashboard are
kept out of the repository by the whitelist `.gitignore`.

## Honesty rules

- Research code sees data only up to 6 Nov 2026 (`load_daily("research")`); the holdout is physically absent.
- Every look at the holdout is appended to `exports/revenue_forecast/holdout_ledger.csv`.
- The selection rule and hypotheses were frozen before any candidate was scored; deviations are logged in the
  plan's deviations log, never edited away.
