"""Frozen protocol constants for the forecasting engine (Part IV of revenue_forecast.ipynb).

Every date and setting that could change a conclusion lives here, so that every candidate model is judged
by exactly the same referee. The dates reproduce Part I (sections 2.2 and 10) so that Part IV scores are
directly comparable with the incumbent `sarimax_airline_x`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = PROJECT_DIR / "exports" / "revenue_forecast"
ENGINE_DIR = SNAPSHOT_DIR / "engine"
BACKTEST_DIR = ENGINE_DIR / "backtests"
LEDGER_PATH = SNAPSHOT_DIR / "holdout_ledger.csv"
NOTES_DIR = PROJECT_DIR / "research_notes" / "Forecasting engine"

HISTORY_START = pd.Timestamp("2023-02-01")
BOLT_ERA_START = pd.Timestamp("2025-05-05")
TRAIN_START = pd.Timestamp("2025-10-01")          # first full month of the Wednesday rest-day rota
VAT_BASIS_CHANGE = pd.Timestamp("2026-09-21")
VAT_DIVISOR = 1.2
VAT_ALWAYS_SOURCES = ("autocab", "cabtreasure")

HORIZON = 43
SEASON = 7
INTERVAL_LEVEL = 0.80
HORIZON_BANDS = ((1, 7), (8, 14), (15, 28), (29, 43))
TOTAL_WINDOWS = ((1, 7), (8, 14), (15, 21), (22, 28), (29, 35), (36, 42), (1, 12), (13, 43))

# Folds. "tune" reproduces Part I exactly and is the primary referee. "early" is a secondary robustness fold
# (short training windows, Easter bank holidays). "festive" is a single pseudo-origin whose 43 days cover the
# whole of Christmas 2025 and January 2026: the only way to backtest festive handling at all.
TUNE_ORIGINS = pd.date_range("2026-04-04", "2026-09-19", freq="7D")
EARLY_ORIGINS = pd.date_range("2026-01-10", "2026-03-28", freq="7D")
FESTIVE_ORIGIN = pd.Timestamp("2025-12-19")
HOLDOUT_ORIGIN = pd.Timestamp("2026-11-06")       # sealed: research data stop at this date
FORECAST_ORIGIN = pd.Timestamp("2026-12-19")      # last mature day at the time of Part I (t - 2 buffer)

FOLDS = {
    "tune": TUNE_ORIGINS,
    "early": EARLY_ORIGINS,
    "festive": pd.DatetimeIndex([FESTIVE_ORIGIN]),
}

FESTIVE_WINDOW = ((12, 22), (1, 4))
FESTIVE_PEAK_DAYS = ((12, 25), (1, 1))

# England and Wales bank holidays (gov.uk/bank-holidays.json). 2023-2024 added for the Uber-era Christmases.
BANK_HOLIDAYS = pd.DatetimeIndex(pd.to_datetime([
    "2023-01-02", "2023-04-07", "2023-04-10", "2023-05-01", "2023-05-08", "2023-05-29", "2023-08-28",
    "2023-12-25", "2023-12-26",
    "2024-01-01", "2024-03-29", "2024-04-01", "2024-05-06", "2024-05-27", "2024-08-26", "2024-12-25", "2024-12-26",
    "2025-01-01", "2025-04-18", "2025-04-21", "2025-05-05", "2025-05-26", "2025-08-25", "2025-12-25", "2025-12-26",
    "2026-01-01", "2026-04-03", "2026-04-06", "2026-05-04", "2026-05-25", "2026-08-31", "2026-12-25", "2026-12-28",
    "2027-01-01", "2027-03-26", "2027-03-29", "2027-05-03", "2027-05-31", "2027-08-30", "2027-12-27", "2027-12-28",
]))

N_BOOTSTRAP = 2000
BOOTSTRAP_BLOCK = 6
RANDOM_SEED = 20261224

assert TUNE_ORIGINS[-1] + pd.Timedelta(days=HORIZON) <= HOLDOUT_ORIGIN, "tune targets would reach the holdout"
assert HOLDOUT_ORIGIN + pd.Timedelta(days=HORIZON) == FORECAST_ORIGIN
assert len(TUNE_ORIGINS) == 25
