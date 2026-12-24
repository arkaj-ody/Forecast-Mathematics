# `forecast_engine` — contract for adding a model

Run everything from the project folder with the project venv:

```
set OMP_NUM_THREADS=2
.venv\Scripts\python.exe -m forecast_engine.selftest      # reproduces Part I; writes baseline backtests
```

## Rules

1. **Never** edit `config.py`, `data.py`, `calendar.py`, `protocol.py`, `baselines.py`, `registry.py`. Put helpers
   in your own module. If the harness itself is wrong, report it; do not patch it.
2. Load data only with `load_daily("research")` (stops at 6 Nov 2026 — the holdout is absent). Never use
   `"final"`/`"everything"` and never query the warehouse during research.
3. A model is `fn(hist, horizon) -> Forecast`. Use only `hist` (cut at the origin). If you read any other file
   (e.g. `load_driver_day("research")` or `engine/snapshot_schedule_daily.csv`), slice it to
   `date <= hist.index[-1]` **inside** the model, and respect publication lags.
4. Calendar-free *bases* train on `train_log(hist, adjusted=True)` and are made holiday-capable with
   `with_overlay(base, overlay_incumbent)`. Expose them in a module-level dict `BASES = {name: base_fn}` so the
   assembly can re-pair them with a better overlay. Overlays are `fn(hist, future_index) -> (effect, sd)` (log
   scale, 0 on ordinary days); expose them in `OVERLAYS = {name: fn}`.
5. Register each candidate with `@register(name, stream=..., family=..., holiday_capable=..., description=...)`
   or `register(...)(fn)`; prefix names with your stream (`regime_`, `temporal_`, …).
6. Backtest with `protocol.run_and_save(fn, name, data)` (tune, early, festive folds; CSVs land in
   `exports/revenue_forecast/engine/backtests/`). Compare with `protocol.scoreboard(errors, "sarimax_airline_x")`
   after concatenating with `protocol.load_backtests(["sarimax_airline_x", ...])`.

## Key objects

- `protocol.train_log(hist, adjusted=False, start=TRAIN_START)` — log revenue series to the origin.
- `protocol.future_index(hist, horizon)`, `protocol.Forecast(point_log, q_log=None, info={})`.
- `protocol.per_origin_scores`, `scoreboard`, `model_confidence_set`, `combine`, `block_bootstrap_means`.
- `calendar.calendar_features`, `calendar_flag`, `calendar_adjusted`, `festive_mask`.
- `baselines.sarimax_airline_x` (incumbent), `overlay_incumbent`, `with_overlay`, `adjusted`.

pandas 3 note: slice a DatetimeIndex with `pd.Timestamp`, not `datetime.date`.
