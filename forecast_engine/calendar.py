"""Calendar columns and calendar-adjusted training series.

`calendar_features` reproduces Part I section 5.3 exactly (festive working days, festive Wednesdays, the two
peak days, other bank holidays). `calendar_flag` marks every day any column touches. `calendar_adjusted`
replaces flagged training days with a causal same-weekday counterfactual, so that models without calendar
regressors (ETS, theta, ...) are not taught that Christmas is a trend or a weekday effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

CALENDAR_COLUMNS = ("festive", "festive_wednesday", "festive_peak", "bank_holiday")


def in_month_day_window(index, start_md, end_md) -> np.ndarray:
    index = pd.DatetimeIndex(index)
    md = index.month * 100 + index.day
    start, end = start_md[0] * 100 + start_md[1], end_md[0] * 100 + end_md[1]
    if start > end:
        return np.asarray((md >= start) | (md <= end))
    return np.asarray((md >= start) & (md <= end))


def festive_mask(index) -> np.ndarray:
    return in_month_day_window(index, *C.FESTIVE_WINDOW)


def calendar_features(index) -> pd.DataFrame:
    index = pd.DatetimeIndex(index)
    assert index.max() <= C.BANK_HOLIDAYS.max(), "bank-holiday list does not cover these dates"
    festive = festive_mask(index)
    wednesday = np.asarray(index.day_of_week == 2)
    peak = np.isin(index.month * 100 + index.day, [m * 100 + d for m, d in C.FESTIVE_PEAK_DAYS])
    bank = np.asarray(index.isin(C.BANK_HOLIDAYS))
    return pd.DataFrame({"festive": (festive & ~wednesday).astype(float),
                         "festive_wednesday": (festive & wednesday).astype(float),
                         "festive_peak": peak.astype(float),
                         "bank_holiday": (bank & ~festive).astype(float)}, index=index)


def calendar_flag(index) -> np.ndarray:
    """True on every day touched by any calendar column."""
    return calendar_features(index).to_numpy().any(axis=1)


def calendar_adjusted(log_y: pd.Series, weeks: int = 3) -> pd.Series:
    """Replace calendar-flagged days with the mean of up to `weeks` unflagged same-weekday values on each side.

    Causal by construction: it sees only `log_y`, which ends at the forecast origin. Near the origin only the
    earlier side exists, and then only that side is used. Unflagged days are returned unchanged.
    """
    y = log_y.copy()
    flag = pd.Series(calendar_flag(y.index), index=y.index)
    if not flag.any():
        return y
    clean = log_y.where(~flag)
    out = y.copy()
    for day in y.index[flag.to_numpy()]:
        neighbours = []
        for k in range(1, 9):
            for sign in (-1, 1):
                d = day + sign * pd.Timedelta(days=7 * k)
                if d in clean.index and pd.notna(clean.loc[d]):
                    neighbours.append((k, sign, clean.loc[d]))
        before = [v for k, s, v in sorted(neighbours) if s < 0][:weeks]
        after = [v for k, s, v in sorted(neighbours) if s > 0][:weeks]
        values = before + after
        if values:
            out.loc[day] = float(np.mean(values))
    return out
