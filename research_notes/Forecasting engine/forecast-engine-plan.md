---
title: "Forecasting engine for daily dashboard revenue — research plan"
type: plan
created: 2026-12-24
updated: 2026-12-24
status: pre-registered
author: mixed
methodology: quantitative
signed_off_by: "delegated — user instruction of 24 Dec 2026 ('completely hands-off: you will generate the results, questions and judge on the basis of what would be best for this model to forecast accurately')"
---

# Forecasting engine — research plan (pre-registered)

**Research question.** Which combination of model structure, calendar treatment and uncertainty calibration
forecasts daily dashboard revenue (ex VAT) most accurately 1–43 days ahead, at daily, weekly and monthly grain,
under the honest rolling-origin protocol of `revenue_forecast.ipynb` Part I?

**Incumbent.** `sarimax_airline_x` — calendar regression with ARIMA(0,1,1)(0,1,1)₇ errors on log revenue.
Tune fold (25 Saturday origins, 4 Apr–19 Sep 2026, 43 days each): MAE £550.24/day, MASE 1.154, weekly-total MAE
£2,159. The engine's harness reproduces these to £0.0000 (`python -m forecast_engine.selftest`).

**Overall hypothesis H₀ (pre-registered, immutable).** The engine chosen by the frozen rule below lowers tune-fold
daily MAE against the incumbent, with the 90% circular-block-bootstrap interval of the paired per-origin MAE
difference lying wholly below zero, *and* its single logged holdout MAE (7 Nov–19 Dec 2026) is no higher than the
incumbent's (£339/day).

**Falsification.** H₀ is refuted if the paired-difference interval includes or lies above zero (then the result
is reported as "not distinguishable"), or if the holdout MAE exceeds £339. Either way the result is reported;
neither the rule nor the hypothesis is edited after scores are seen. Deviations go to the Deviations Log below.

## Stream hypotheses (each falsifiable on the tune fold unless stated)

| ID | Stream | Hypothesis | Falsified if |
|---|---|---|---|
| H1 | Regime separation | Modelling working days and Wednesday rest days as separate series lowers tune MAE vs the pooled incumbent | best regime model's tune MAE ≥ incumbent's |
| H2 | Temporal aggregation | Forecasting at weekly grain and disaggregating (or reconciling daily with weekly) lowers weekly-total MAE without raising daily MAE by more than 2% | weekly-total MAE not lower, or daily MAE up > 2% |
| H3 | Capacity × yield | Forecasting online hours and RPH separately, then multiplying, lowers tune MAE vs forecasting revenue directly | product route's tune MAE ≥ direct route's with the same model class |
| H4 | Robustness | Heavy-tail-aware or outlier-robust fitting lowers tune MAE vs Gaussian fitting of the same structure | robust variant's MAE ≥ Gaussian variant's |
| H5 | Festive transfer | Pooling three Christmases (2023, 2024, 2025) lowers leave-one-season-out error of festive-day log ratios, and lowers festive-fold MAE, vs the single-season dummies | LOSO error or festive-fold MAE not lower |
| H6 | Intervals | A causal adaptive calibration reaches 80% ± 5 pp coverage in *both* regimes with a lower interval score than static empirical quantiles | coverage outside the band in either regime, or interval score not lower |
| H7 | Combination | An equal-weight combination of model-confidence-set members beats the best single member on tune MAE | combination MAE ≥ best member's |
| H8 | Residual forensics | At least one exogenous calendar structure (day of month, school holidays, month-end, paydays, …) explains incumbent residuals and lowers tune MAE when added | no such structure lowers tune MAE |

## Validation protocol (frozen)

- **Data.** Part I snapshot (`exports/revenue_forecast/snapshot_*.csv`, pulled 21 Dec 2026). Research code loads
  `forecast_engine.data.load_daily("research")`, which *physically stops at 6 Nov 2026*: the holdout is absent,
  not merely unused. No warehouse queries during research.
- **Folds.** `tune` (primary; Part I's 25 origins), `early` (secondary robustness: 12 origins 10 Jan–28 Mar 2026,
  short training, Easter), `festive` (one pseudo-origin 19 Dec 2025 whose 43 days cover Christmas 2025 and
  January 2026 — the only festive backtest available).
- **Metrics.** Daily MAE (headline, £), RMSE, bias, MASE, weekly-total MAE, working-day / Wednesday MAE, window-total
  absolute % error; for intervals coverage and Winkler interval score.
- **Comparison.** Paired per-origin MAE differences; circular block bootstrap (block 6 origins, 2,000 resamples).

## Selection rule (frozen before any candidate is scored)

1. **Pool.** Holiday-capable candidates with complete `tune`, `early` and `festive` backtests and no non-finite
   output, plus the incumbent.
2. **Model confidence set.** Hansen–Lunde–Nason T_max MCS at α = 0.25 on per-origin tune MAE.
3. **Engine point forecast.** Equal-weight log-scale combination of the MCS members, taking at most the four
   with the lowest tune MAE. If the combination's tune MAE is above the best single member's, the engine is
   that best single member.
4. **Guards.** The engine's `early`-fold MAE must not exceed the incumbent's by more than 5%, and its
   `festive`-fold MAE must not exceed the incumbent's. If a guard fails, step 3 is repeated without the member
   that most worsens the guard.
5. **Calendar overlay.** The festive/bank-holiday overlay with the lowest leave-one-season-out error (H5) is
   paired with every calendar-free base; ties go to the simpler overlay.
6. **Intervals.** The calibration with the lowest causal interval score among those meeting the coverage band
   (H6); if none meets it, the one closest to 80% coverage.
7. **Holdout.** Opened once, logged in `holdout_ledger.csv`, scored for engine, incumbent and best single model.

## Streams (tasks)

Each stream writes `forecast_engine/candidates/<stream>.py`, backtests every candidate on all three folds with
`protocol.run_and_save`, and writes `research_notes/Forecasting engine/streams/<stream>.md` (first principles,
derivations, an invented technique where established ones fall short, results, abductive reading, limitations).
Each stream is then audited by an independent verifier (leakage, reproduction, mathematics).

- [ ] S0 Prior-art survey of methods already in this project folder
- [ ] S1 Regime separation (H1)  - [ ] S2 Temporal aggregation & smoothing families (H2)
- [ ] S3 Capacity × yield (H3)  - [ ] S4 Robustness & machine-learning challengers (H4)
- [ ] S5 Festive and calendar overlay (H5)  - [ ] S6 Intervals and totals (H6)
- [ ] S7 Residual forensics and abduction (H8)
- [ ] Assembly: MCS, combination (H7), guards, holdout, final forecast, notebook Part IV, README

## Verification

- [ ] `python -m forecast_engine.selftest` reproduces Part I
- [ ] every stream audited; verifier reproduces its headline number from the saved CSVs
- [ ] holdout opened once for the engine, logged
- [ ] Part IV of `revenue_forecast.ipynb` executes end to end; outputs in `exports/revenue_forecast/engine/`
- [ ] H₀ and H1–H8 each explicitly marked confirmed, refuted or inconclusive

## Deviations log

(Appended after pre-registration; never edited retrospectively.)

- **2026-12-24 21:30 UTC — post-origin data seen by the lead researcher.** A read-only live pull
  (`forecast_engine/live.py`, into `exports/revenue_forecast/engine/live/`; Part I's snapshot untouched, no
  historical day revised) showed 20–23 Dec 2026: £6,775, £5,565, £5,149 and £4,139 (23 Dec immature, a Wednesday
  worked at near working-day level by 31 drivers although the roster shows it as a rest day). Part I had forecast
  £2,747 for 22 Dec (festive window from 22 Dec) and £707 for 23 Dec. These days lie after the frozen forecast
  origin (19 Dec). **Use:** prospective check of the 19 Dec forecasts and the live forecast from the latest mature
  day only. **Not used** for selecting the engine, the overlay or the calibrator: those follow the frozen rule
  mechanically from the research folds (the research streams never saw these days). Recorded so that any
  judgement the lead researcher makes later can be read in the light of this knowledge.
