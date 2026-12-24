"""Baselines, the Part I incumbent, and the default calendar overlay.

`sarimax_airline_x` reproduces Part I section 11 model 7 exactly (selftest.py checks the tune scoreboard).
`with_overlay` composes a calendar-free *base* model with a calendar *overlay* (log effects on calendar days):

    log R_hat(T+h) = base_hat(T+h) + overlay(T+h),

where the base is fitted on the calendar-adjusted series (calendar.calendar_adjusted), so it learns only
normal days, and the overlay carries festive and bank-holiday effects. Any base model then becomes
holiday-capable, and the two parts can be improved and validated separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import config as C
from .calendar import calendar_features
from .protocol import Forecast, future_index, train_log


def seasonal_naive(hist, horizon):
    y = train_log(hist)
    idx = future_index(y, horizon)
    vals = [y.iloc[len(y) - 7 + ((h - 1) % 7)] for h in range(1, horizon + 1)]
    return Forecast(pd.Series(vals, index=idx))


def weekday_median_4w(hist, horizon):
    y = train_log(hist)
    idx = future_index(y, horizon)
    by_wd = {d: y[y.index.day_of_week == d].iloc[-4:].median() for d in range(7)}
    return Forecast(pd.Series([by_wd[d] for d in idx.day_of_week], index=idx))


def sarimax_airline_x(hist, horizon):
    """Part I incumbent: calendar regression with ARIMA(0,1,1)(0,1,1)_7 errors on log revenue."""
    y = train_log(hist)
    idx = future_index(y, horizon)
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    if cols:
        fit = SARIMAX(y, exog=exog[cols], order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        fc = fit.get_forecast(horizon, exog=calendar_features(idx)[cols])
    else:
        fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        fc = fit.get_forecast(horizon)
    return Forecast(fc.predicted_mean.set_axis(idx), info={"result": fit, "exog_columns": cols})


def ets_damped(hist, horizon):
    y = train_log(hist)
    idx = future_index(y, horizon)
    fit = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit(disp=False)
    return Forecast(fit.forecast(horizon).set_axis(idx))


# ------------------------------------------------------------------------------------------- overlays

def overlay_incumbent(hist, future):
    """Default overlay: the calendar weights of the Part I SARIMAX, refitted at this origin.
    Returns log effects on `future` (0 on ordinary days) and their covariance-implied SD."""
    y = train_log(hist)
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    effect = pd.Series(0.0, index=future)
    sd = pd.Series(0.0, index=future)
    if not cols:
        return effect, sd
    fit = SARIMAX(y, exog=exog[cols], order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    beta = fit.params[cols]
    cov = fit.cov_params().loc[cols, cols]
    X = calendar_features(future)[cols]
    effect = X @ beta
    sd = pd.Series(np.sqrt(np.einsum("ij,jk,ik->i", X.to_numpy(), cov.to_numpy(), X.to_numpy())), index=future)
    return effect, sd


def with_overlay(base, overlay=overlay_incumbent):
    """Compose a calendar-free base model (fitted on the calendar-adjusted series) with a calendar overlay."""
    def model(hist, horizon):
        out = base(hist, horizon)
        effect, sd = overlay(hist, out.point_log.index)
        point = out.point_log + effect
        q = None if out.q_log is None else out.q_log.add(effect, axis=0)
        return Forecast(point, q, {**out.info, "overlay": effect, "overlay_sd": sd})
    model.__name__ = f"{getattr(base, '__name__', 'base')}+overlay"
    return model


def adjusted(base_on_series):
    """Turn a function f(log_series, horizon) -> Series into a base model on the calendar-adjusted series."""
    def model(hist, horizon):
        y = train_log(hist, adjusted=True)
        out = base_on_series(y, horizon)
        return out if isinstance(out, Forecast) else Forecast(out)
    model.__name__ = getattr(base_on_series, "__name__", "adjusted")
    return model


BASELINES = {
    "seasonal_naive": seasonal_naive,
    "weekday_median_4w": weekday_median_4w,
    "sarimax_airline_x": sarimax_airline_x,
    "ets_damped": ets_damped,
}
