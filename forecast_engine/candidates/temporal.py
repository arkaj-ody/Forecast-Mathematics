"""Stream S2 - temporal aggregation and smoothing families (hypothesis H2).

H2: forecasting at weekly grain and disaggregating, or reconciling daily with weekly forecasts, lowers the
weekly-total MAE without raising the daily MAE by more than 2 %.

Every model here works on log dashboard revenue. Calendar-free *bases* train on the calendar-adjusted series
(``train_log(hist, adjusted=True)``) and are made holiday-capable with ``with_overlay(base, overlay_incumbent)``;
they are exposed in ``BASES``. ``temporal_inc_reshape`` handles the calendar itself (it re-uses the incumbent's
own calendar regression) and is registered directly.

Building blocks (derivations in research_notes/Forecasting engine/streams/S2-temporal-aggregation.md):

* ``week_blocks``: origin-aligned 7-day blocks ending at the forecast origin. Each block holds every weekday
  once, so its arithmetic total is free of the weekly cycle; the future blocks coincide with the harness's
  weekly-total windows (h 1-7, 8-14, ...).
* ``robust_log_shares``: the within-week profile as the per-weekday *median* of log shares log(Y_d / W) over the
  last ``SHARE_WEEKS`` blocks. The median is the MAE-optimal functional and ignores rota swaps (a worked
  Wednesday and an idle Monday in one week), which move revenue between days but hardly move the weekly total.
* ``tv_seasonal_index``: the same robust profile, but time-varying (centred rolling median), used to
  de-seasonalise the whole history for the daily theta method.
* theta method (Assimakopoulos & Nikolopoulos 2000) in the Hyndman & Billah (2003) form: SES level plus half the
  OLS slope with the exact lag correction.
* THieF (Athanasopoulos et al. 2017) for the two-level hierarchy {week, 7 days}: closed-form WLS reconciliation.
* Invented: horizon-matched theta (drift weight and smoothing chosen by an in-sample rolling multi-step L1 loss,
  shrunk towards the classical theta values by the effective number of independent horizons).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config as C
from ..baselines import overlay_incumbent, with_overlay
from ..calendar import calendar_features
from ..protocol import Forecast, future_index, train_log
from ..registry import register

STREAM = "S2-temporal"
SHARE_WEEKS = 12          # robust profile window; the variogram rule n* = sqrt(3c/lambda) gives 8-14 weeks here
WEEK = 7


# ------------------------------------------------------------------------------------------ building blocks

def week_blocks(y: pd.Series):
    """Origin-aligned 7-day blocks of the log series `y` (the last block ends at the origin).

    Returns (log_totals, log_shares): log_totals is indexed by block end; log_shares is a (blocks x 7) frame of
    log(Y_t / W_block) with columns = calendar weekday (0 = Monday ... 6 = Sunday)."""
    n = len(y) // WEEK
    v = y.iloc[len(y) - WEEK * n:]
    level = np.exp(v.to_numpy()).reshape(n, WEEK)
    totals = level.sum(axis=1)
    shares = np.log(level / totals[:, None])
    weekday = v.index.day_of_week.to_numpy().reshape(n, WEEK)
    ends = v.index[WEEK - 1::WEEK]
    out = np.empty((n, WEEK))
    rows = np.repeat(np.arange(n), WEEK)
    out[rows, weekday.ravel()] = shares.ravel()
    return pd.Series(np.log(totals), index=ends, name="log_week_total"), pd.DataFrame(out, index=ends)


def robust_log_shares(shares: pd.DataFrame, n: int = SHARE_WEEKS) -> np.ndarray:
    """Per-weekday median of the last `n` blocks' log shares (length-7 array, weekday order Mon..Sun)."""
    return shares.iloc[-n:].median().to_numpy()


def mean_log_shares(shares: pd.DataFrame, n: int = 8) -> np.ndarray:
    """Non-robust comparator: per-weekday mean of the last `n` blocks' log shares."""
    return shares.iloc[-n:].mean().to_numpy()


def tv_seasonal_index(y: pd.Series, n: int = SHARE_WEEKS):
    """Time-varying robust weekly profile.

    For every historical block, the centred rolling median (window `n` blocks, at least 6) of each weekday's log
    share; the last n/2 blocks (whose centred window would need the future) and the forecast use the trailing
    median of the last `n` blocks. Returns (index for each day of `y`, index for each weekday of the future)."""
    _, shares = week_blocks(y)
    rolled = shares.rolling(n, center=True, min_periods=max(6, n // 2)).median()
    last = shares.iloc[-n:].median()
    rolled.iloc[-(n // 2):] = last.to_numpy()
    rolled = rolled.bfill().ffill()
    nb = len(shares)
    start = len(y) - WEEK * nb
    hist_index = np.full(len(y), np.nan)
    rows = np.repeat(np.arange(nb), WEEK)
    hist_index[start:] = rolled.to_numpy()[rows, y.index[start:].day_of_week]
    if start > 0:                                   # leading partial week: first block's profile
        hist_index[:start] = rolled.to_numpy()[0, y.index[:start].day_of_week]
    return hist_index, last.to_numpy()


def ses_mle(z: np.ndarray):
    """Simple exponential smoothing (ETS(A,N,N)) by maximum likelihood: returns (alpha, final level, residuals)."""
    fit = ETSModel(pd.Series(np.asarray(z, float)), error="add").fit(disp=False)
    return float(np.asarray(fit.params)[0]), float(np.asarray(fit.level)[-1]), np.asarray(fit.resid)


def ses_levels(z: np.ndarray, alpha: float) -> np.ndarray:
    """Filtered SES levels l_t (after observing z_t), started at l_0 = z_0."""
    out = np.empty(len(z))
    level = z[0]
    out[0] = level
    for i in range(1, len(z)):
        level = level + alpha * (z[i] - level)
        out[i] = level
    return out


def prefix_ols_slopes(z: np.ndarray) -> np.ndarray:
    """OLS slope of z_0..z_t on 0..t for every t (O(n) via running sums); NaN for t = 0."""
    n = len(z)
    t = np.arange(n, dtype=float)
    cnt = np.arange(1, n + 1, dtype=float)
    st, sz, stt, stz = np.cumsum(t), np.cumsum(z), np.cumsum(t * t), np.cumsum(t * z)
    den = cnt * stt - st ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return (cnt * stz - st * sz) / den


def theta_lag(h: np.ndarray, alpha: float, n: int) -> np.ndarray:
    """Hyndman & Billah (2003): the theta forecast is l_n + (b/2) * (h - 1 + 1/alpha - (1 - alpha)^n / alpha)."""
    return h - 1 + 1 / alpha - (1 - alpha) ** n / alpha


def theta_forecast(z: np.ndarray, steps: int, omega: float = 0.5):
    """Theta method on a non-seasonal series z: SES level + omega * OLS slope * lag term (omega = 1/2 is classical
    theta with theta-lines 0 and 2). Returns (forecast array, info)."""
    z = np.asarray(z, float)
    n = len(z)
    slope = float(np.polyfit(np.arange(n), z, 1)[0])
    alpha, level, resid = ses_mle(z)
    alpha = max(alpha, 1e-3)
    h = np.arange(1, steps + 1)
    return level + omega * slope * theta_lag(h, alpha, n), {"alpha": alpha, "slope": slope, "level": level,
                                                          "resid_var": float(np.nanmean(resid[1:] ** 2))}


def weekly_theta(log_totals: np.ndarray, weeks: int):
    return theta_forecast(log_totals, weeks, omega=0.5)


def weekly_arima_drift(log_totals: np.ndarray, weeks: int):
    """ARIMA(0,1,1) with drift on log weekly totals (a local level with a constant growth rate)."""
    fit = SARIMAX(np.asarray(log_totals, float), order=(0, 1, 1), trend="c").fit(disp=False)
    return np.asarray(fit.forecast(weeks)), {"params": dict(zip(fit.param_names, np.round(fit.params, 5)))}


def expand_weeks(weekly_log: np.ndarray, future: pd.DatetimeIndex, log_shares: np.ndarray) -> np.ndarray:
    """Disaggregate: log Y(T+h) = log W(block of h) + log share(weekday of T+h)."""
    block = np.arange(len(future)) // WEEK
    return weekly_log[block] + log_shares[future.day_of_week]


def _n_weeks(horizon: int) -> int:
    return int(np.ceil(horizon / WEEK))


# ------------------------------------------------------------------------------------------------- bases

def base_wk_theta_td(hist: pd.DataFrame, horizon: int) -> Forecast:
    """(a) Top-down: theta on log weekly totals, disaggregated by robust 12-week median log shares."""
    y = train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    log_totals, shares = week_blocks(y)
    weekly, info = weekly_theta(log_totals.to_numpy(), _n_weeks(horizon))
    point = expand_weeks(weekly, future, robust_log_shares(shares))
    return Forecast(pd.Series(point, index=future), info={"weekly_log": weekly, **info})


def base_wk_arima_td(hist: pd.DataFrame, horizon: int) -> Forecast:
    """(a) Top-down: ARIMA(0,1,1)+drift on log weekly totals, robust 12-week median log shares."""
    y = train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    log_totals, shares = week_blocks(y)
    weekly, info = weekly_arima_drift(log_totals.to_numpy(), _n_weeks(horizon))
    point = expand_weeks(weekly, future, robust_log_shares(shares))
    return Forecast(pd.Series(point, index=future), info={"weekly_log": weekly, **info})


def base_theta_daily_tv(hist: pd.DataFrame, horizon: int) -> Forecast:
    """(c) Daily theta on the series de-seasonalised by the time-varying robust weekly profile."""
    y = train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    hist_index, future_profile = tv_seasonal_index(y)
    z = y.to_numpy() - hist_index
    path, info = theta_forecast(z, horizon, omega=0.5)
    return Forecast(pd.Series(path + future_profile[future.day_of_week], index=future), info=info)


def base_stl_theta(hist: pd.DataFrame, horizon: int) -> Forecast:
    """(d) Control: robust STL (period 7) seasonal adjustment, theta on the adjusted series, last STL seasonal
    cycle carried forward. Differs from base_theta_daily_tv only in how the weekly profile is estimated."""
    y = train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    stl = STL(y, period=WEEK, robust=True).fit()
    path, info = theta_forecast((y - stl.seasonal).to_numpy(), horizon, omega=0.5)
    last = stl.seasonal.iloc[-WEEK:]
    by_weekday = pd.Series(last.to_numpy(), index=last.index.day_of_week)
    seasonal = by_weekday.reindex(future.day_of_week).to_numpy()
    return Forecast(pd.Series(path + seasonal, index=future), info=info)


def base_twoscale_theta(hist: pd.DataFrame, horizon: int) -> Forecast:
    """(b/e) Two-scale theta: equal-weight log combination of the daily-grain theta (base_theta_daily_tv) and the
    weekly-grain theta (base_wk_theta_td). Both share the robust weekly profile, so this is THieF reconciliation
    of the week node under proportional structural scaling (to first order a geometric mean of the two totals,
    each day keeping the common profile)."""
    daily = base_theta_daily_tv(hist, horizon)
    weekly = base_wk_theta_td(hist, horizon)
    point = 0.5 * daily.point_log + 0.5 * weekly.point_log
    return Forecast(point, info={"daily": daily.info, "weekly": weekly.info})


def base_wk_theta_meanshare(hist: pd.DataFrame, horizon: int) -> Forecast:
    """Ablation of base_wk_theta_td: identical weekly theta, but the profile is the non-robust mean of the last
    8 blocks' log shares. Isolates the value of the robust (median) disaggregation."""
    y = train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    log_totals, shares = week_blocks(y)
    weekly, info = weekly_theta(log_totals.to_numpy(), _n_weeks(horizon))
    point = expand_weeks(weekly, future, mean_log_shares(shares, 8))
    return Forecast(pd.Series(point, index=future), info={"weekly_log": weekly, **info})


def thief_two_level(daily_level: np.ndarray, weekly_level: np.ndarray, var_daily: np.ndarray,
                    var_weekly: np.ndarray) -> np.ndarray:
    """Closed-form WLS reconciliation for blocks of {1 week node, 7 day nodes} (S = [1'; I_7]).

    daily_level: (J, 7) base daily forecasts in pounds; weekly_level: (J,) base weekly totals in pounds;
    var_daily: (J, 7) and var_weekly: (J,) diagonal of Lambda. Returns the reconciled (J, 7) daily forecasts
        b~ = b + Lambda_b 1 (a - 1'b) / (lambda_a + 1' Lambda_b 1)."""
    gap = weekly_level - daily_level.sum(axis=1)
    share = var_daily / (var_weekly + var_daily.sum(axis=1))[:, None]
    return daily_level + share * gap[:, None]


def base_thief_wlsv(hist: pd.DataFrame, horizon: int) -> Forecast:
    """(b) THieF with variance scaling: daily base = ARIMA(0,1,1)(0,1,1)_7 on the adjusted series (the incumbent's
    error structure without calendar regressors); weekly base = weekly theta. Both converted to pounds (medians),
    reconciled per week by WLS with Lambda = in-sample one-step residual variances per node, scaled to the
    forecast level (lambda = (level * sd_log)^2)."""
    y = train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    weeks = _n_weeks(horizon)
    steps = weeks * WEEK
    fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, WEEK)).fit(disp=False)
    daily_log = np.asarray(fit.forecast(steps))
    resid = pd.Series(np.asarray(fit.resid), index=y.index).iloc[2 * WEEK + 1:]
    sd_day = resid.groupby(resid.index.day_of_week).apply(lambda r: float(np.sqrt(np.mean(r ** 2))))
    ext = pd.date_range(future[0], periods=steps, freq="D")
    sd_daily = sd_day.reindex(ext.day_of_week).to_numpy().reshape(weeks, WEEK)
    log_totals, _ = week_blocks(y)
    weekly_log, winfo = weekly_theta(log_totals.to_numpy(), weeks)
    b = np.exp(daily_log).reshape(weeks, WEEK)
    a = np.exp(weekly_log)
    lam_b = (b * sd_daily) ** 2
    lam_a = (a ** 2) * winfo["resid_var"]
    rec = thief_two_level(b, a, lam_b, lam_a)
    rec = np.maximum(rec, 0.2 * b)                 # guard: a reconciled day never falls below 20% of its base
    point = np.log(rec.ravel()[:horizon])
    return Forecast(pd.Series(point, index=future),
                    info={"weekly_share_of_gap_moved": float((lam_b.sum(1) / (lam_a + lam_b.sum(1))).mean())})


# ------------------------------------------------------------------- invented: horizon-matched theta (HMT)

HMT_ALPHAS = np.array([0.02, 0.03, 0.045, 0.065, 0.09, 0.13, 0.18, 0.25])
HMT_OMEGAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
HMT_PRIOR_WEIGHT = 2.0    # m0: prior worth two independent 43-day horizons
HMT_FIRST_ORIGIN = 28     # first in-sample origin (days)


def horizon_matched_theta(z: np.ndarray, weights: np.ndarray, steps: int, horizon_max: int = C.HORIZON):
    """Choose (alpha, omega) of the theta forecast l_t(alpha) + omega * b_t * lag(h) by minimising the in-sample
    rolling-origin, pound-weighted absolute multi-step error over h = 1..horizon_max, then shrink towards the
    classical values (alpha_MLE, omega = 1/2) with weight m / (m + m0), m = effective number of independent
    horizons in the training window. Returns (forecast, info)."""
    z = np.asarray(z, float)
    n = len(z)
    alpha_mle, _, _ = ses_mle(z)
    alpha_mle = max(alpha_mle, 1e-3)
    slopes = prefix_ols_slopes(z)
    levels = np.array([ses_levels(z, a) for a in HMT_ALPHAS])
    loss = np.zeros((len(HMT_ALPHAS), len(HMT_OMEGAS)))
    origins = np.arange(HMT_FIRST_ORIGIN, n - WEEK, WEEK)
    for t in origins:
        h = np.arange(1, min(horizon_max, n - 1 - t) + 1)
        target, w = z[t + h], weights[t + h] / weights[t + h].sum()
        for i, a in enumerate(HMT_ALPHAS):
            pred = levels[i, t] + HMT_OMEGAS[:, None] * slopes[t] * theta_lag(h, a, t + 1)[None, :]
            loss[i] += (np.abs(target[None, :] - pred) * w[None, :]).sum(axis=1)
    i, j = np.unravel_index(np.argmin(loss), loss.shape) if len(origins) else (None, None)
    m = max((n - HMT_FIRST_ORIGIN - WEEK) / horizon_max, 0.0) if len(origins) else 0.0
    lam = m / (m + HMT_PRIOR_WEIGHT)
    alpha = float(np.exp(lam * np.log(HMT_ALPHAS[i]) + (1 - lam) * np.log(alpha_mle))) if i is not None else alpha_mle
    omega = float(lam * HMT_OMEGAS[j] + (1 - lam) * 0.5) if j is not None else 0.5
    level = ses_levels(z, alpha)[-1]
    fc = level + omega * slopes[-1] * theta_lag(np.arange(1, steps + 1), alpha, n)
    return fc, {"alpha": alpha, "omega": omega, "alpha_grid": None if i is None else float(HMT_ALPHAS[i]),
                "omega_grid": None if j is None else float(HMT_OMEGAS[j]), "alpha_mle": alpha_mle, "m": m}


def base_hm_theta(hist: pd.DataFrame, horizon: int) -> Forecast:
    """(e) Invented: horizon-matched theta on the robustly de-seasonalised daily series."""
    y = train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    hist_index, future_profile = tv_seasonal_index(y)
    z = y.to_numpy() - hist_index
    path, info = horizon_matched_theta(z, np.exp(hist_index), horizon)
    return Forecast(pd.Series(path + future_profile[future.day_of_week], index=future), info=info)


# ----------------------------------------------------- shape-only: the incumbent's weekly totals re-profiled

def inc_reshape(hist: pd.DataFrame, horizon: int) -> Forecast:
    """The incumbent's own forecast (calendar regression + airline errors on unadjusted log revenue), with its
    calendar-free path aggregated to weekly totals and re-disaggregated by the robust weekly profile; the
    incumbent's calendar effects are then added back. Changes only the within-week shape, never the weekly level."""
    y = train_log(hist)
    future = future_index(y, horizon)
    weeks = _n_weeks(horizon)
    ext = pd.date_range(future[0], periods=weeks * WEEK, freq="D")
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    if cols:
        fit = SARIMAX(y, exog=exog[cols], order=(0, 1, 1), seasonal_order=(0, 1, 1, WEEK)).fit(disp=False)
        x_future = calendar_features(ext)[cols]
        full = np.asarray(fit.get_forecast(len(ext), exog=x_future).predicted_mean)
        effect = (x_future @ fit.params[cols]).to_numpy()
    else:
        fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, WEEK)).fit(disp=False)
        full = np.asarray(fit.get_forecast(len(ext)).predicted_mean)
        effect = np.zeros(len(ext))
    calendar_free = full - effect
    weekly_log = np.log(np.exp(calendar_free).reshape(weeks, WEEK).sum(axis=1))
    _, shares = week_blocks(train_log(hist, adjusted=True))
    point = expand_weeks(weekly_log, ext, robust_log_shares(shares)) + effect
    return Forecast(pd.Series(point[:horizon], index=future), info={"weekly_log": weekly_log})


# --------------------------------------------------------------------------------------------- registry

BASES = {
    "temporal_wk_theta_td": base_wk_theta_td,
    "temporal_wk_arima_td": base_wk_arima_td,
    "temporal_thief_wlsv": base_thief_wlsv,
    "temporal_theta_daily_tv": base_theta_daily_tv,
    "temporal_stl_theta": base_stl_theta,
    "temporal_twoscale_theta": base_twoscale_theta,
    "temporal_hm_theta": base_hm_theta,
    "temporal_wk_theta_meanshare": base_wk_theta_meanshare,
}

OVERLAYS: dict = {}       # this stream uses the incumbent overlay; it defines none of its own

_DESCRIPTIONS = {
    "temporal_wk_theta_td": ("temporal aggregation", "Theta (SES + half OLS drift) on log origin-aligned weekly "
                             "totals, disaggregated by 12-week median log shares; incumbent overlay."),
    "temporal_wk_arima_td": ("temporal aggregation", "ARIMA(0,1,1)+drift on log weekly totals, 12-week median log "
                             "shares; incumbent overlay."),
    "temporal_thief_wlsv": ("temporal hierarchy", "THieF: airline daily base + weekly theta, WLS reconciliation "
                            "with in-sample variance scaling in pounds; incumbent overlay."),
    "temporal_theta_daily_tv": ("smoothing", "Daily theta on the series de-seasonalised by a time-varying robust "
                                "(rolling-median) weekly profile; incumbent overlay."),
    "temporal_stl_theta": ("smoothing", "Robust STL(7) seasonal adjustment + daily theta (control for the profile "
                           "estimator); incumbent overlay."),
    "temporal_twoscale_theta": ("temporal hierarchy", "Equal-weight log combination of daily-grain and weekly-grain "
                                "theta sharing one robust profile (proportional structural THieF); incumbent overlay."),
    "temporal_hm_theta": ("smoothing (invented)", "Horizon-matched theta: drift weight and alpha by in-sample rolling "
                          "multi-step L1, shrunk to classical theta; incumbent overlay."),
    "temporal_wk_theta_meanshare": ("temporal aggregation (ablation)", "As temporal_wk_theta_td but with the "
                                    "non-robust 8-week mean of log shares."),
}

for _name, _base in BASES.items():
    _family, _text = _DESCRIPTIONS[_name]
    register(_name, stream=STREAM, family=_family, holiday_capable=True, description=_text)(
        with_overlay(_base, overlay_incumbent))

temporal_inc_reshape = register(
    "temporal_inc_reshape", stream=STREAM, family="temporal aggregation (shape only)", holiday_capable=True,
    description="Incumbent sarimax_airline_x weekly totals (calendar-free) re-disaggregated by 12-week median log "
                "shares; incumbent calendar effects added back.")(inc_reshape)

CANDIDATE_NAMES = list(BASES) + ["temporal_inc_reshape"]
