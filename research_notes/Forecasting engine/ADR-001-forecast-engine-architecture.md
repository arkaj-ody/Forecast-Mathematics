# ADR-001: Architecture of the revenue forecasting engine

**Status:** Accepted
**Date:** 2026-12-24
**Deciders:** Arkajyoti Saha (delegated to Claude, hands-off instruction of 24 Dec 2026)

## Context

`revenue_forecast.ipynb` (Parts I–III) is a single self-contained notebook. Its forecasting code lives in cells
that depend on earlier cells' globals, so a new model can only be tried by editing the notebook, and two
experiments cannot run side by side. Part IV must compare many candidate structures (regime separation, temporal
aggregation, capacity × yield, robust fitting, festive transfer, calibrated intervals) under *exactly* Part I's
referee, in parallel, without any of them touching the sealed holdout.

## Decision

A small importable package, `forecast_engine/`, beside the notebook:

| Module | Responsibility | Owner |
|---|---|---|
| `config.py` | frozen protocol dates, folds, calendar, bootstrap settings | shared, read-only for streams |
| `data.py` | dashboard series from the snapshot; `research` mode physically stops at the holdout origin; `final` mode writes the ledger | shared |
| `calendar.py` | Part I calendar columns; causal calendar-adjusted series | shared |
| `protocol.py` | `Forecast` contract, rolling-origin backtest, metrics, block bootstrap, model confidence set, combination, persistence | shared |
| `baselines.py` | baselines, the reproduced incumbent, base + overlay composition | shared |
| `registry.py` | `@register` decorator; candidates auto-discovered | shared |
| `candidates/<stream>.py` | each research stream's models, one file per stream | that stream only |

The notebook's Part IV imports the package and explains each step with its mathematics; it does not depend on
Part I–III globals, so it runs on its own or after "Run All".

A forecast is decomposed as **base + overlay**: a calendar-free base model fitted on the calendar-adjusted series,
plus log calendar effects. Bases and overlays are validated separately (tune fold for bases, festive fold and
leave-one-season-out for overlays) and paired by rule.

## Options considered

### Option A: keep everything in notebook cells
| Dimension | Assessment |
|---|---|
| Complexity | Low at first, high as candidates multiply |
| Parallel research | Impossible (shared kernel state) |
| Reproducibility | Hidden-state risk from out-of-order cells |

### Option B: importable package + explanatory notebook (chosen)
| Dimension | Assessment |
|---|---|
| Complexity | Medium; ~600 lines of shared harness |
| Parallel research | Yes; streams own separate files |
| Reproducibility | Self-test reproduces Part I to £0.0000 |

### Option C: an external forecasting framework (sktime, Darts, statsforecast)
| Dimension | Assessment |
|---|---|
| Complexity | Low code, high dependency weight |
| Fit | None is installed; their backtesters do not implement the holdout seal, ledger or Part I metrics |

## Trade-off analysis

Option B costs a little indirection in exchange for an identical referee for every candidate, a holdout that
cannot leak by construction, and parallel streams. The self-test turns "the harness matches Part I" from a claim
into a checked fact.

## Consequences

- Easier: adding a model (one decorated function), rerunning weekly, comparing any two models with the bootstrap.
- Harder: the notebook is no longer the only place code lives; `forecast_engine/README.md` documents the contract.
- Revisit: when a known-future capacity input appears (`fact_schedule` is a retrospective roster loaded with a
  lag, so it is not one today), add it as an exogenous input under the same point-in-time rule.

## Action items

1. [x] Build harness; self-test reproduces Part I.
2. [ ] Run streams S0–S7 in parallel with independent verification.
3. [ ] Apply the frozen selection rule; open the holdout once; write Part IV.
