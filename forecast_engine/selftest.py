"""Self-test of the referee: reproduce Part I's tune scoreboard for the baselines and the incumbent, check the
holdout seal, and write the baseline backtests that every candidate is compared against.

Run from the project folder:  .venv\\Scripts\\python.exe -m forecast_engine.selftest
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .baselines import BASELINES, overlay_incumbent, with_overlay, adjusted
from .data import load_daily
from .protocol import run_and_save, scoreboard, Forecast


def main():
    data = load_daily("research")
    assert data.index[-1] == C.HOLDOUT_ORIGIN, "research data must stop at the holdout origin"
    assert data.index.max() < C.HOLDOUT_ORIGIN + pd.Timedelta(days=1)
    print(f"research data: {data.index[0]:%Y-%m-%d} .. {data.index[-1]:%Y-%m-%d} (holdout sealed)")

    results = []
    for name, fn in BASELINES.items():
        results.append(run_and_save(fn, name, data))
        print("done", name)

    # A demonstration of the base + overlay composition: ETS on the calendar-adjusted series.
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    def ets_adj(y, horizon):
        fit = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit(disp=False)
        idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
        return Forecast(fit.forecast(horizon).set_axis(idx))

    results.append(run_and_save(with_overlay(adjusted(ets_adj)), "ets_damped_adj_overlay", data))
    errors = pd.concat(results, ignore_index=True)
    board = scoreboard(errors, reference="sarimax_airline_x", fold="tune")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(board.round(3))

    part1 = pd.read_csv(C.SNAPSHOT_DIR / "tune_scoreboard.csv", index_col=0)
    for name in ["sarimax_airline_x", "seasonal_naive", "weekday_median_4w", "ets_damped"]:
        ours, theirs = board.loc[name, "MAE"], part1.loc[name, "MAE"]
        print(f"{name:>20}: engine MAE {ours:8.3f}  Part I MAE {theirs:8.3f}  diff {ours - theirs:+.4f}")
        assert abs(ours - theirs) < 0.5, f"{name} does not reproduce Part I"
    print("Referee reproduces Part I.")


if __name__ == "__main__":
    main()
