"""The referee: one backtest protocol, one set of metrics, one way to compare models.

Model contract
--------------
A model is a callable ``model(hist, horizon) -> Forecast``.

* ``hist`` is the daily frame from :func:`forecast_engine.data.load_daily`, cut at the forecast origin
  (inclusive). It holds the whole history from Feb 2023 (Uber era included, NaN where no trips), so a model
  may choose its own window; by convention models train on ``TRAIN_START..origin`` (use :func:`train_log`).
* ``Forecast.point_log`` is a Series of log revenue for the ``horizon`` days after the origin. Its exp is
  the point forecast in pounds (a median forecast; daily MAE is the headline metric).
* ``Forecast.q_log`` optionally holds log-scale quantiles, columns named by level (e.g. 0.1, 0.9).

Leakage is impossible by construction: the model receives only ``data.loc[:origin]``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import config as C
from .calendar import calendar_adjusted, calendar_flag

DAY = pd.Timedelta(days=1)


@dataclass
class Forecast:
    point_log: pd.Series
    q_log: pd.DataFrame | None = None
    info: dict = field(default_factory=dict)


Model = Callable[[pd.DataFrame, int], Forecast]


def future_index(hist: pd.DataFrame | pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(hist.index[-1] + DAY, periods=horizon, freq="D")


def train_log(hist: pd.DataFrame, adjusted: bool = False, start: pd.Timestamp = C.TRAIN_START) -> pd.Series:
    """Log dashboard revenue from `start` to the origin, daily frequency, strictly positive.
    adjusted=True replaces calendar-flagged days by a causal same-weekday counterfactual."""
    y = hist.loc[start:, "revenue"].asfreq("D")
    assert y.notna().all() and (y > 0).all(), "training window has a missing or non-positive day"
    y = np.log(y).rename("log_revenue")
    return calendar_adjusted(y) if adjusted else y


def band_of(h: int) -> str:
    for lo, hi in C.HORIZON_BANDS:
        if lo <= h <= hi:
            return f"h {lo}-{hi}"
    raise ValueError(h)


def backtest(model: Model, name: str, data: pd.DataFrame, fold: str = "tune",
             origins: pd.DatetimeIndex | None = None, horizon: int = C.HORIZON) -> pd.DataFrame:
    """Rolling-origin backtest. One row per (origin, target day). Warnings are counted into `n_warnings`."""
    origins = C.FOLDS[fold] if origins is None else origins
    frames = []
    for origin in origins:
        hist = data.loc[:origin]
        assert hist.index[-1] == origin
        targets = future_index(hist, horizon)
        actual = data["revenue"].reindex(targets)
        assert actual.notna().all(), f"missing actuals after {origin:%Y-%m-%d} (holdout sealed?)"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = model(hist.copy(), horizon)
        assert out.point_log.index.equals(targets), f"{name}: wrong forecast index at {origin:%Y-%m-%d}"
        assert np.isfinite(out.point_log.to_numpy()).all(), f"{name}: non-finite forecast at {origin:%Y-%m-%d}"
        level = hist.loc[C.TRAIN_START:, "revenue"]
        mase_scale = float(np.abs(level - level.shift(C.SEASON)).dropna().mean())
        frame = pd.DataFrame({
            "model": name, "fold": fold, "origin": origin, "date": targets, "h": np.arange(1, horizon + 1),
            "actual": actual.to_numpy(), "point_log": out.point_log.to_numpy(), "mase_scale": mase_scale,
            "n_warnings": len(caught),
        })
        if out.q_log is not None:
            for level_q in out.q_log.columns:
                frame[f"q{float(level_q):g}_log"] = out.q_log[level_q].reindex(targets).to_numpy()
        frames.append(frame)
    errors = pd.concat(frames, ignore_index=True)
    return finish_errors(errors)


def finish_errors(errors: pd.DataFrame) -> pd.DataFrame:
    """Derived columns, shared by backtests and combinations."""
    errors = errors.copy()
    errors["point"] = np.exp(errors["point_log"])
    errors["error"] = errors["actual"] - errors["point"]
    errors["log_error"] = np.log(errors["actual"]) - errors["point_log"]
    dates = pd.DatetimeIndex(errors["date"])
    errors["weekday"] = dates.day_name().str[:3]
    errors["regime"] = np.where(dates.day_of_week == 2, "Wednesday (rest day)", "working day")
    errors["band"] = [band_of(h) for h in errors["h"]]
    errors["calendar_day"] = calendar_flag(dates)
    return errors


# --------------------------------------------------------------------------------------------- scoring

def per_origin_scores(errors: pd.DataFrame, level: float = C.INTERVAL_LEVEL) -> pd.DataFrame:
    lo_col, hi_col = f"q{(1 - level) / 2:g}_log", f"q{1 - (1 - level) / 2:g}_log"
    alpha = 1 - level

    def summarise(frame):
        weekly = [abs(frame.loc[frame["h"].between(lo, lo + 6), "error"].sum()) for lo in range(1, frame["h"].max() - 5, 7)]
        work = frame["regime"] == "working day"
        row = {
            "MAE": frame["error"].abs().mean(),
            "RMSE": float(np.sqrt((frame["error"] ** 2).mean())),
            "bias": frame["error"].mean(),
            "MASE": frame["error"].abs().mean() / frame["mase_scale"].iloc[0],
            "weekly total MAE": float(np.mean(weekly)) if weekly else np.nan,
            "working-day MAE": frame.loc[work, "error"].abs().mean(),
            "Wednesday MAE": frame.loc[~work, "error"].abs().mean(),
            "window total abs % error": 100 * abs(frame["actual"].sum() / frame["point"].sum() - 1),
        }
        if lo_col in frame and hi_col in frame:
            lo_v, hi_v, y = np.exp(frame[lo_col]), np.exp(frame[hi_col]), frame["actual"]
            row["coverage"] = float(((y >= lo_v) & (y <= hi_v)).mean())
            row["interval score"] = float(((hi_v - lo_v) + (2 / alpha) * (lo_v - y).clip(lower=0)
                                           + (2 / alpha) * (y - hi_v).clip(lower=0)).mean())
        return pd.Series(row)

    return (errors.groupby(["model", "fold", "origin"]).apply(summarise, include_groups=False).reset_index())


def scoreboard(errors: pd.DataFrame, reference: str | None = "sarimax_airline_x", fold: str = "tune",
               seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    """Mean of per-origin scores, plus a circular block-bootstrap 90% interval of the paired MAE difference
    against `reference` (negative = better than the reference)."""
    errors = errors[errors["fold"] == fold]
    scores = per_origin_scores(errors)
    board = scores.groupby("model").mean(numeric_only=True)
    if reference is not None and reference in board.index and scores["origin"].nunique() > 1:
        rng = np.random.default_rng(seed)
        ref = scores[scores["model"] == reference].set_index("origin")["MAE"]
        rows = []
        for name in board.index:
            diff = (scores[scores["model"] == name].set_index("origin")["MAE"] - ref).dropna().sort_index()
            boot = block_bootstrap_means(diff.to_numpy(), C.BOOTSTRAP_BLOCK, C.N_BOOTSTRAP, rng)
            rows.append({"model": name, f"MAE - {reference}": diff.mean(),
                         "diff 5%": np.quantile(boot, 0.05), "diff 95%": np.quantile(boot, 0.95),
                         "wins vs ref": int((diff < 0).sum()), "origins": len(diff)})
        board = board.join(pd.DataFrame(rows).set_index("model"))
    return board.sort_values("MASE")


def block_bootstrap_means(values: np.ndarray, block: int, n_boot: int, rng) -> np.ndarray:
    """Circular block bootstrap of the mean of an ordered series."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return values[idx].reshape(n_boot, -1)[:, :n].mean(axis=1)


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.25, block: int = C.BOOTSTRAP_BLOCK,
                         n_boot: int = C.N_BOOTSTRAP, seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    """Hansen, Lunde and Nason (2011) model confidence set with the T_max statistic.

    losses: origins (rows, time-ordered) x models (columns), e.g. per-origin MAE. Returns each model's MCS
    p-value and whether it is in the (1 - alpha) set. A model is in the set unless the data reject, at level
    alpha, that it is as good as the best.
    """
    L = losses.sort_index().to_numpy(dtype=float)
    names = list(losses.columns)
    n = L.shape[0]
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    boot_means = L[idx].mean(axis=1)                       # (n_boot, models)
    alive = list(range(len(names)))
    pvals = {}
    running_max = 0.0
    while len(alive) > 1:
        Lm = L[:, alive].mean(axis=0)
        d_bar = Lm - Lm.mean()                              # each model's mean loss minus the set average
        bm = boot_means[:, alive]
        d_boot = bm - bm.mean(axis=1, keepdims=True)
        var = ((d_boot - d_bar) ** 2).mean(axis=0)
        var = np.where(var <= 0, np.nan, var)
        t = d_bar / np.sqrt(var)
        t_max = np.nanmax(t)
        t_boot = np.nanmax((d_boot - d_bar) / np.sqrt(var), axis=1)
        p = float((t_boot >= t_max).mean())
        worst = alive[int(np.nanargmax(t))]
        running_max = max(running_max, p)
        pvals[names[worst]] = running_max
        alive.remove(worst)
    pvals[names[alive[0]]] = 1.0
    out = pd.DataFrame({"MCS p-value": pd.Series(pvals)})
    out["mean loss"] = losses.mean()
    out[f"in {1 - alpha:.0%} MCS"] = out["MCS p-value"] >= alpha
    return out.sort_values("mean loss")


# --------------------------------------------------------------------------------------- persistence

def save_backtest(errors: pd.DataFrame) -> list:
    C.BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for (name, fold), frame in errors.groupby(["model", "fold"]):
        path = C.BACKTEST_DIR / f"{name}__{fold}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def load_backtests(names: list | None = None, folds: tuple = ("tune", "early", "festive")) -> pd.DataFrame:
    frames = []
    for path in sorted(C.BACKTEST_DIR.glob("*__*.csv")):
        name, fold = path.stem.split("__")
        if (names is None or name in names) and fold in folds:
            frames.append(pd.read_csv(path, parse_dates=["origin", "date"]))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def combine(errors: pd.DataFrame, members: list, name: str, weights: dict | None = None) -> pd.DataFrame:
    """Log-scale weighted mean of members' point forecasts (equal weights by default), on shared rows."""
    weights = weights or {m: 1.0 / len(members) for m in members}
    assert abs(sum(weights.values()) - 1) < 1e-9
    part = errors[errors["model"].isin(members)]
    wide = part.pivot_table(index=["fold", "origin", "date"], columns="model", values="point_log")
    wide = wide.dropna(subset=members)
    keys = part.drop_duplicates(["fold", "origin", "date"]).set_index(["fold", "origin", "date"])
    out = keys.loc[wide.index, ["h", "actual", "mase_scale"]].reset_index()
    out["point_log"] = sum(wide[m].to_numpy() * w for m, w in weights.items())
    out["model"] = name
    out["n_warnings"] = 0
    return finish_errors(out)


def run_and_save(model: Model, name: str, data: pd.DataFrame, folds=("tune", "early", "festive")) -> pd.DataFrame:
    """Backtest `model` on each fold, save the CSVs, and return the concatenated errors."""
    out = pd.concat([backtest(model, name, data, fold) for fold in folds], ignore_index=True)
    save_backtest(out)
    return out
