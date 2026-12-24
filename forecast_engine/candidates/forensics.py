"""Stream S7 - residual forensics and abduction (hypothesis H8).

The incumbent `sarimax_airline_x` (calendar regression with ARIMA(0,1,1)(0,1,1)_7 errors on log revenue) was
interrogated through its backtest errors (by horizon, weekday, month, origin) and its in-sample innovations on
research data. Candidate explanations were turned into testable corrections, each added to the incumbent while
keeping the same error model. Notes: research_notes/Forecasting engine/streams/S7-residual-forensics.md.

Candidates (all handle the calendar themselves through the incumbent's four calendar regressors):

* ``forensics_school``     incumbent + London school-holiday indicator (refutation test of an exogenous calendar
                           explanation; in-sample z = -0.07).
* ``forensics_payday``     incumbent + payday-window indicator (days 0-6 after the last working day of the month;
                           refutation test, in-sample z = 0.56).
* ``forensics_ao``         incumbent + regime-scaled automatic additive-outlier interventions. Rest-day swaps
                           (a Wednesday worked, a Monday rested) are transitory operational events; left in the
                           fit they leak, through the seasonal MA, into every later Monday/Wednesday forecast.
* ``forensics_slope``      incumbent with its extrapolated trend slope replaced by a robust long-window growth
                           prior per regime (the "slope transplant", an empirical-Bayes limit derived in the notes).
* ``forensics_ao_slope``   both corrections.
* ``forensics_hetero_ao_slope``  as above, but the airline model carries extra measurement noise on Wednesdays
                           only (estimated by maximum likelihood), so Wednesday noise no longer dominates the
                           likelihood that sets the smoothing parameters of the working days.
* ``forensics_ao_slope_fb``  ``forensics_ao_slope`` plus a maturity-lagged empirical-Bayes error-feedback term.

Everything is causal: each model sees only ``hist`` (cut at the origin) and refits at every origin.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config as C
from ..baselines import overlay_incumbent, with_overlay
from ..calendar import calendar_features, calendar_flag
from ..protocol import Forecast, future_index, train_log
from ..registry import register

STREAM = "S7"
ORDER, SEASONAL_ORDER = (0, 1, 1), (0, 1, 1, 7)
DAY = pd.Timedelta(days=1)

# ------------------------------------------------------------------------------------------ calendars

# London state-school holidays (most boroughs), 2025-26 and 2026-27 academic years. Each window runs from the
# Saturday before to the Sunday after, because a family holiday week includes its weekends.
SCHOOL_HOLIDAYS = (
    ("2025-10-25", "2025-11-02"),   # October half-term 2025 (27-31 Oct)
    ("2025-12-20", "2026-01-04"),   # Christmas 2025 (overlaps the festive regressors)
    ("2026-02-14", "2026-02-22"),   # February half-term (16-20 Feb)
    ("2026-03-28", "2026-04-12"),   # Easter (30 Mar-10 Apr)
    ("2026-05-23", "2026-05-31"),   # May half-term (25-29 May)
    ("2026-07-18", "2026-09-06"),   # summer (22 Jul-2 Sep)
    ("2026-10-24", "2026-11-01"),   # October half-term 2026 (26-30 Oct)
    ("2026-12-19", "2027-01-03"),   # Christmas 2026
    ("2027-02-13", "2027-02-21"),   # February half-term 2027
)


def school_holiday(index) -> np.ndarray:
    index = pd.DatetimeIndex(index)
    out = np.zeros(len(index), dtype=bool)
    for a, b in SCHOOL_HOLIDAYS:
        out |= np.asarray((index >= pd.Timestamp(a)) & (index <= pd.Timestamp(b)))
    return out


def _last_working_day(month_end: pd.Timestamp) -> pd.Timestamp:
    d = month_end
    while d.day_of_week >= 5 or d in C.BANK_HOLIDAYS:
        d -= DAY
    return d


def days_since_payday(index) -> np.ndarray:
    """Days since the most recent monthly payday (taken as the last working day of the month)."""
    index = pd.DatetimeIndex(index)
    months = pd.period_range(index.min() - pd.offsets.MonthBegin(2), index.max(), freq="M")
    paydays = pd.DatetimeIndex(sorted(_last_working_day(p.to_timestamp(how="end").normalize()) for p in months))
    pos = paydays.searchsorted(index, side="right") - 1
    return np.asarray((index - paydays[pos]).days)


def payday_window(index, days: int = 6) -> np.ndarray:
    return days_since_payday(index) <= days


# -------------------------------------------------------------------------------------- SARIMAX core

def _exog(index, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    X = calendar_features(index)
    if extra is not None:
        X = X.join(extra.reindex(index).fillna(0.0))
    return X


def _fit_sarimax(y: pd.Series, X: pd.DataFrame, hetero_wed: bool = False):
    cols = [c for c in X.columns if X[c].std() > 0]
    Xc = X[cols] if cols else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hetero_wed:
            model = WednesdayNoiseSARIMAX(y, exog=Xc, order=ORDER, seasonal_order=SEASONAL_ORDER)
        else:
            model = SARIMAX(y, exog=Xc, order=ORDER, seasonal_order=SEASONAL_ORDER)
        fit = model.fit(disp=False)
    return fit, cols


def _forecast(fit, cols, future: pd.DatetimeIndex, X_future: pd.DataFrame) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = fit.get_forecast(len(future), exog=X_future[cols] if cols else None)
    return pd.Series(np.asarray(fc.predicted_mean), index=future)


class WednesdayNoiseSARIMAX(SARIMAX):
    """Airline model whose observation equation carries extra noise on Wednesdays only:

        y_t = s_t + x_t'beta + eps_t,   eps_t ~ N(0, sigma_w^2 * 1[t is a Wednesday]),

    with s_t the usual ARIMA(0,1,1)(0,1,1)_7 signal. sigma_w^2 is the SARIMAX measurement-variance parameter,
    made time-varying (zero on the other six days). The Kalman gain on a Wednesday is then
    P/(P + sigma_w^2) instead of 1, so a noisy rest day moves the states (and hence the working-day forecasts)
    much less, and the innovation variance sigma^2 is estimated mostly from working days."""

    def __init__(self, endog, exog=None, **kwargs):
        kwargs["measurement_error"] = True
        super().__init__(endog, exog=exog, **kwargs)
        index = getattr(self.data, "row_labels", None)
        self._wed = np.asarray(pd.DatetimeIndex(index).day_of_week == 2, dtype=float)
        self._me_idx = self.param_names.index("var.measurement_error")

    def update(self, params, *args, **kwargs):
        params = super().update(params, *args, **kwargs)   # sets a constant obs_cov = var.measurement_error
        var = params[self._me_idx]
        self.ssm["obs_cov"] = (var * self._wed)[None, None, :]
        return params


def _hetero_forecast(y: pd.Series, X: pd.DataFrame, future: pd.DatetimeIndex, X_future: pd.DataFrame):
    """Fit the Wednesday-noise airline model on y extended with NaNs over the horizon and read the forecasts as
    the predictions of the missing observations (the filter cannot update there, so these are the multi-step
    forecasts). Avoids extending a model with a time-varying observation covariance."""
    cols = [c for c in X.columns if X[c].std() > 0]
    y_ext = pd.concat([y, pd.Series(np.nan, index=future)])
    X_ext = pd.concat([X[cols], X_future[cols]]) if cols else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = WednesdayNoiseSARIMAX(y_ext, exog=X_ext, order=ORDER, seasonal_order=SEASONAL_ORDER)
        fit = model.fit(disp=False)
        pred = fit.predict(start=len(y), end=len(y_ext) - 1)
    return pd.Series(np.asarray(pred), index=future), fit


# ------------------------------------------------------------------- automatic outlier interventions

def regime_of(index) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(index).day_of_week == 2)


def worked_rest_days(y: pd.Series, ratio: float = 3.0, lookback: int = 8, min_prev: int = 4) -> list:
    """Operational rule for rest-day anomalies: a non-calendar Wednesday whose revenue differs from the median of
    the previous `lookback` non-calendar Wednesdays by more than a factor `ratio` (either way). Catches worked
    rest days (rota swaps: 22 Apr, 20 May, 15 Jul 2026) and abandoned ones, which the residual rule misses
    because the Wednesday innovation scale is so wide."""
    wed = y[regime_of(y.index) & ~calendar_flag(y.index)]
    out = []
    for i in range(len(wed)):
        prev = wed.iloc[max(0, i - lookback):i]
        if len(prev) >= min_prev and abs(wed.iloc[i] - prev.median()) > np.log(ratio):
            out.append(wed.index[i])
    return out


def detect_additive_outliers(y: pd.Series, X: pd.DataFrame, k: float = 3.5, max_iter: int = 3, burn_in: int = 14,
                             max_outliers: int = 25, hetero_wed: bool = False, reversion_days: int = 0,
                             wed_ratio: float | None = None):
    """Iterative additive-outlier (AO) detection in the spirit of Chen and Liu (1993), with a regime-specific
    robust scale: one-step innovations are standardised by 1.4826 x MAD computed separately for Wednesdays and
    working days (their innovation SDs differ by a factor of about four). Calendar-flagged days are never
    flagged (the calendar regressors own them). Returns the dummy matrix (one column per AO) and the dates.

    v2 options: `reversion_days` > 0 never flags the last days before the origin (an anomaly can be called
    transitory only once the following same-weekday value has shown reversion; at the sample end an AO cannot be
    told from the first day of a level shift); `wed_ratio` adds the operational worked/abandoned rest-day rule."""
    calendar = calendar_flag(y.index)
    wed = regime_of(y.index)
    eligible = ~calendar
    eligible[:burn_in] = False
    if reversion_days:
        eligible[-reversion_days:] = False
    aos: list = []
    if wed_ratio:
        cutoff = y.index[-reversion_days] if reversion_days else y.index[-1] + DAY
        aos = [d for d in worked_rest_days(y, ratio=wed_ratio) if d >= y.index[burn_in] and d < cutoff]
    for _ in range(max_iter):
        D = pd.DataFrame({f"ao_{d:%Y%m%d}": (y.index == d).astype(float) for d in aos}, index=y.index)
        fit, _ = _fit_sarimax(y, X.join(D) if aos else X, hetero_wed=hetero_wed)
        r = pd.Series(np.asarray(fit.resid), index=y.index)
        z = pd.Series(0.0, index=y.index)
        for reg in (True, False):
            m = eligible & (wed == reg) & ~y.index.isin(aos)
            vals = r[m]
            scale = 1.4826 * float((vals - vals.median()).abs().median())
            if scale > 0:
                z[m] = (vals - vals.median()) / scale
        new = [d for d in z.index[(z.abs() > k).to_numpy()] if d not in aos]
        if not new:
            break
        new = sorted(new, key=lambda d: -abs(z[d]))[: max(0, max_outliers - len(aos))]
        aos.extend(new)
        if len(aos) >= max_outliers:
            break
    aos = sorted(aos)
    D = pd.DataFrame({f"ao_{d:%Y%m%d}": (y.index == d).astype(float) for d in aos}, index=y.index)
    return D, aos


# ---------------------------------------------------------------------------------- slope transplant

def implied_slope(point_log: pd.Series) -> float:
    """Daily trend slope implied by an airline-type forecast: the median of (f(h+7) - f(h)) / 7 over pairs of
    non-calendar days (the eventual forecast function is linear trend + fixed weekly pattern)."""
    flag = calendar_flag(point_log.index)
    v = point_log.to_numpy()
    pairs = [(v[h + 7] - v[h]) / 7 for h in range(len(v) - 7) if not flag[h] and not flag[h + 7]]
    return float(np.median(pairs)) if pairs else 0.0


def theil_sen(values: np.ndarray) -> float:
    """Theil (1950) - Sen (1968) slope of an evenly spaced series: the median of all pairwise slopes."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    t, v = np.arange(len(v))[ok], v[ok]
    if len(v) < 3:
        return np.nan
    i, j = np.triu_indices(len(v), k=1)
    return float(np.median((v[j] - v[i]) / (j - i)))


def growth_prior(y_adj: pd.Series, weeks: int = 26, min_weeks: int = 8, exclude=None) -> dict:
    """Robust long-window growth per regime, in log units per day.

    The last 7 x W days up to the origin are cut into W consecutive 7-day blocks *aligned to end at the origin*,
    so each block holds exactly one of every weekday (composition-neutral). For working days the block statistic
    is the mean log revenue of its six working days; for Wednesdays it is that block's Wednesday. The slope is
    the Theil-Sen slope across blocks divided by 7. Returns {} when fewer than `min_weeks` blocks exist."""
    n_blocks = min(weeks, len(y_adj) // 7)
    if n_blocks < min_weeks:
        return {}
    tail = y_adj.iloc[-7 * n_blocks:]
    if exclude is not None and len(exclude):
        tail = tail.where(~tail.index.isin(exclude))
    block = np.repeat(np.arange(n_blocks), 7)
    frame = pd.DataFrame({"y": tail.to_numpy(), "block": block, "wed": regime_of(tail.index)})
    work = frame[~frame.wed].groupby("block")["y"].mean().reindex(range(n_blocks)).to_numpy()
    wedv = frame[frame.wed].groupby("block")["y"].mean().reindex(range(n_blocks)).to_numpy()
    return {"working": theil_sen(work) / 7, "wednesday": theil_sen(wedv) / 7, "weeks": n_blocks}


def transplant_slope(point_log: pd.Series, prior: dict, slope_hat: float, regime_specific: bool = True) -> pd.Series:
    """Replace the extrapolated slope b_hat by the prior slope m (per regime): f'(h) = f(h) + (m - b_hat) h."""
    if not prior or not np.isfinite(prior.get("working", np.nan)):
        return point_log
    h = np.arange(1, len(point_log) + 1)
    wed = regime_of(point_log.index)
    m_work = prior["working"]
    m_wed = prior["wednesday"] if (regime_specific and np.isfinite(prior.get("wednesday", np.nan))) else m_work
    m = np.where(wed, m_wed, m_work)
    return point_log + (m - slope_hat) * h


# ------------------------------------------------------------------------------------ model builders

def _airline_extra(extra_fn):
    """Incumbent + extra exogenous columns produced by extra_fn(index) -> DataFrame."""
    def model(hist, horizon):
        y = train_log(hist)
        future = future_index(y, horizon)
        X, Xf = _exog(y.index, extra_fn(y.index)), _exog(future, extra_fn(future))
        fit, cols = _fit_sarimax(y, X)
        point = _forecast(fit, cols, future, Xf)
        info = {"exog_columns": cols}
        for c in cols:
            if c not in calendar_features(y.index[:1]).columns:
                info[f"coef_{c}"] = float(fit.params[c])
                info[f"z_{c}"] = float(fit.params[c] / fit.bse[c])
        return Forecast(point, info=info)
    return model


def forensic_airline(hist, horizon, ao: bool = True, slope: bool = True, hetero_wed: bool = False,
                     regime_specific_slope: bool = True, prior_weeks: int = 26, k: float = 3.5,
                     ao_v2: bool = False, calendar: bool = True) -> Forecast:
    """calendar=False gives a calendar-free *base*: fitted on the calendar-adjusted series with no calendar
    regressors, to be made holiday-capable with baselines.with_overlay."""
    y = train_log(hist) if calendar else train_log(hist, adjusted=True)
    future = future_index(y, horizon)
    if calendar:
        X, Xf = _exog(y.index), _exog(future)
    else:
        X, Xf = pd.DataFrame(index=y.index), pd.DataFrame(index=future)
    aos: list = []
    if ao:
        # Detection always uses the plain airline fit (fast, and the regime-specific scale already copes with
        # the Wednesday heteroscedasticity); the final fit may be the Wednesday-noise model.
        D, aos = detect_additive_outliers(y, X, k=k, hetero_wed=False, reversion_days=7 if ao_v2 else 0,
                                          wed_ratio=3.0 if ao_v2 else None)
        X = X.join(D)
        Xf = Xf.join(pd.DataFrame(0.0, index=future, columns=D.columns))
    if hetero_wed:
        point, fit = _hetero_forecast(y, X, future, Xf)
    else:
        fit, cols = _fit_sarimax(y, X)
        point = _forecast(fit, cols, future, Xf)
    info = {"aos": [f"{d:%Y-%m-%d}" for d in aos], "theta": float(fit.params.get("ma.L1", np.nan)),
            "Theta": float(fit.params.get("ma.S.L7", np.nan))}
    b_hat = implied_slope(point)
    info["slope_hat"] = b_hat
    if slope:
        # The prior is computed on the calendar-adjusted series with detected outliers removed.
        y_adj = train_log(hist, adjusted=True)
        prior = growth_prior(y_adj, weeks=prior_weeks, exclude=aos)
        info["prior"] = prior
        point = transplant_slope(point, prior, b_hat, regime_specific=regime_specific_slope)
    return Forecast(point, info=info)


# ----------------------------------------------------------------------------------- error feedback

_CACHE: dict = {}


def _cached(base, name: str, hist: pd.DataFrame, origin: pd.Timestamp, horizon: int) -> pd.Series:
    sub = hist.loc[:origin]
    key = (name, origin, horizon, round(float(sub["revenue"].sum()), 4))
    if key not in _CACHE:
        _CACHE[key] = base(sub.copy(), horizon).point_log
    return _CACHE[key]


def feedback_weight(origin_errors: pd.DataFrame, lag_weeks: float, n_eff: float) -> float:
    """Maturity-lagged empirical-Bayes weight w* = rho^L V / (V + s2 / n_eff) (derivation in the notes).

    origin_errors: rows = past origins (time-ordered), column 'e' = origin-level mean log error of that band.
    V   = between-origin variance of the persistent bias, estimated as the lag-1 autocovariance (noise-free),
    rho = lag-1 autocorrelation of the bias = autocov(2) / autocov(1) (clipped to [0, 1]),
    s2  = within-origin day-level variance (noise of one day's error)."""
    e = origin_errors["e"].to_numpy()
    if len(e) < 6:
        return 0.0
    e = e - e.mean()
    g1 = float(np.mean(e[1:] * e[:-1]))
    g2 = float(np.mean(e[2:] * e[:-2])) if len(e) > 3 else 0.0
    if g1 <= 0:
        return 0.0
    rho = float(np.clip(g2 / g1, 0.0, 1.0))
    V = g1 / max(rho, 1e-6) if rho > 0 else g1
    s2 = float(origin_errors["s2"].mean())
    w = (rho ** lag_weeks) * V / (V + s2 / max(n_eff, 1.0))
    return float(np.clip(w, 0.0, 1.0)) if np.isfinite(w) else 0.0


def with_error_feedback(base, base_name: str, past_weeks: int = 16, min_train_days: int = 56):
    """Bias-correct `base` with its own matured errors at past weekly origins (same regime and horizon band).

    For a target at horizon h in band B and regime r, the correction is w*(B, r) x the mean log error of band B,
    regime r, over the most recent past origins whose band-B targets have all matured (date <= origin). Calendar
    days are excluded from the error pool. w* comes from `feedback_weight`, estimated at each origin from the
    history of past errors, so a bias without persistence gets weight ~0 automatically."""
    def model(hist, horizon):
        T = hist.index[-1]
        out = base(hist, horizon)
        actual_log = np.log(hist["revenue"])
        rows = []
        for k in range(1, past_weeks + 1):
            o = T - pd.Timedelta(days=7 * k)
            if o < C.TRAIN_START + pd.Timedelta(days=min_train_days):
                break
            past = _cached(base, base_name, hist, o, horizon)
            hh = np.arange(1, horizon + 1)
            frame = pd.DataFrame({"date": past.index, "h": hh, "f": past.to_numpy()})
            frame = frame[frame["date"] <= T]
            if frame.empty:
                continue
            frame["e"] = actual_log.reindex(frame["date"]).to_numpy() - frame["f"]
            frame["k"] = k
            frame["wed"] = regime_of(frame["date"])
            frame = frame[~calendar_flag(frame["date"])]
            rows.append(frame)
        corr = pd.Series(0.0, index=out.point_log.index)
        weights = {}
        if rows:
            past_err = pd.concat(rows, ignore_index=True)
            past_err["band"] = [next(f"{lo}-{hi}" for lo, hi in C.HORIZON_BANDS if lo <= h <= hi) for h in past_err["h"]]
            fut_band = [next(f"{lo}-{hi}" for lo, hi in C.HORIZON_BANDS if lo <= h <= hi)
                        for h in range(1, horizon + 1)]
            fut_wed = regime_of(out.point_log.index)
            for (lo, hi) in C.HORIZON_BANDS:
                band = f"{lo}-{hi}"
                k_min = int(np.ceil(hi / 7))           # first past origin whose whole band has matured
                for reg in (False, True):
                    sel = past_err[(past_err["band"] == band) & (past_err["wed"] == reg) & (past_err["k"] >= k_min)]
                    if sel.empty:
                        continue
                    per_origin = (sel.groupby("k")["e"].agg(["mean", "var", "count"]).sort_index(ascending=False)
                                  .rename(columns={"mean": "e", "var": "s2"}))
                    # One day per origin (Wednesdays in short bands) has no within-origin variance: fall back to
                    # the pooled day-level variance, a conservative (larger) noise proxy.
                    pooled = float(sel["e"].var()) if len(sel) > 1 else np.nan
                    per_origin["s2"] = per_origin["s2"].fillna(per_origin["s2"].mean())
                    if not np.isfinite(per_origin["s2"]).all():
                        per_origin["s2"] = pooled
                    # Pool the most recent 4 matured origins for the bias estimate; robust centre (median).
                    recent = sel[sel["k"] <= k_min + 3]
                    e_bar = float(recent["e"].median())
                    n_eff = float(len(recent))
                    lag = (k_min + 1.5) + ((lo + hi) / 2) / 7  # age of the information at the target, in weeks
                    w = feedback_weight(per_origin, lag_weeks=lag, n_eff=n_eff)
                    weights[f"{band}|{'wed' if reg else 'work'}"] = w
                    mask = (np.array(fut_band) == band) & (fut_wed == reg)
                    corr[mask] = w * e_bar
        point = out.point_log + corr
        return Forecast(point, out.q_log, {**out.info, "feedback": corr, "feedback_weights": weights})
    return model


# ------------------------------------------------------------------ learned (error-regression) slope

_FC_CACHE: dict = {}


def _cached_forecast(fn, name: str, hist: pd.DataFrame, origin: pd.Timestamp, horizon: int) -> Forecast:
    sub = hist.loc[:origin]
    key = (name, origin, horizon, round(float(sub["revenue"].sum()), 4))
    if key not in _FC_CACHE:
        _FC_CACHE[key] = fn(sub.copy(), horizon)
    return _FC_CACHE[key]


def error_drift(errors: pd.Series, h: np.ndarray) -> tuple:
    """Least-squares slope of log errors on horizon *through the origin* (within one origin): D = sum(h e)/sum(h^2).

    No intercept, because an airline-type forecast is anchored to the current level: the error tends to zero as
    h -> 0, so a slope error shows up as a level error that grows with h. (A free per-origin intercept was tried
    first and threw this information away: corr(delta, d) fell from 0.34 to 0.16 at the 23 May origin.)"""
    sxx = float((h ** 2).sum())
    return (float((h * errors.to_numpy()).sum() / sxx), sxx) if sxx > 0 else (np.nan, 0.0)


def learn_transplant_gain(pairs: list, tau: float = 0.5, min_pairs: int = 3) -> tuple:
    """Posterior mean of gamma in d_k = gamma * delta_k + eps_k, eps_k ~ N(0, s^2), gamma ~ N(0, tau^2):

        gamma_hat = sum(delta_k d_k) / (sum(delta_k^2) + s^2 / tau^2),

    clipped to [0, 1] (0 = keep the model's slope, 1 = full transplant). s^2 is the residual variance of the
    unregularised fit (floored at the median of d_k^2 / 4 so that a lucky perfect fit cannot remove the prior).
    Returns (gamma_hat, n_pairs)."""
    pairs = [(dl, d) for dl, d in pairs if np.isfinite(dl) and np.isfinite(d)]
    if len(pairs) < min_pairs:
        return 0.0, len(pairs)
    delta = np.array([p[0] for p in pairs])
    d = np.array([p[1] for p in pairs])
    sdd = float((delta ** 2).sum())
    if sdd <= 0:
        return 0.0, len(pairs)
    g_ols = float((delta * d).sum() / sdd)
    s2 = float(((d - g_ols * delta) ** 2).sum() / max(len(d) - 1, 1))
    s2 = max(s2, float(np.median(d ** 2)) / 4)
    gamma = float((delta * d).sum() / (sdd + s2 / tau ** 2))
    return float(np.clip(gamma, 0.0, 1.0)), len(pairs)


def with_learned_transplant(base, base_name: str, past_weeks: int = 20, min_train_days: int = 56,
                            tau: float = 0.5, prior_weeks: int = 26):
    """Slope transplant whose strength gamma is learned causally from the base model's own matured errors.

    At origin T, for each past weekly origin o_k = T - 7k (k >= 2) the base forecast (cached), its implied slope
    b_k, the growth prior m_k (computed from data <= o_k) and the matured log errors on non-calendar working days
    are available. Under  e_k(h) = a_k + gamma (m_k - b_k) h + u,  the within-origin error drift d_k estimates
    gamma (m_k - b_k); gamma is then the Bayesian ridge slope of d_k on delta_k = m_k - b_k with prior N(0, tau^2)
    centred on 'no correction'. The forecast is f(h) + gamma (m_T - b_T) h, regime-specific m as in
    transplant_slope. With no matured evidence (e.g. the festive origin) gamma = 0 and the base is returned."""
    def model(hist, horizon):
        T = hist.index[-1]
        out = _cached_forecast(base, base_name, hist, T, horizon)
        actual_log = np.log(hist["revenue"].where(hist["revenue"] > 0))
        pairs = []
        for k in range(2, past_weeks + 1):
            o = T - pd.Timedelta(days=7 * k)
            if o < C.TRAIN_START + pd.Timedelta(days=min_train_days):
                break
            past = _cached_forecast(base, base_name, hist, o, horizon)
            fut = past.point_log
            keep = (fut.index <= T) & ~calendar_flag(fut.index) & ~regime_of(fut.index)
            if keep.sum() < 8:
                continue
            h = np.arange(1, len(fut) + 1)[keep]
            e = actual_log.reindex(fut.index[keep]).to_numpy() - fut.to_numpy()[keep]
            d, _ = error_drift(pd.Series(e), h.astype(float))
            prior_o = growth_prior(train_log(hist.loc[:o], adjusted=True), weeks=prior_weeks,
                                   exclude=pd.DatetimeIndex(past.info.get("aos", [])))
            if not prior_o:
                continue
            pairs.append((prior_o["working"] - past.info["slope_hat"], d))
        gamma, n_pairs = learn_transplant_gain(pairs, tau=tau)
        prior = growth_prior(train_log(hist, adjusted=True), weeks=prior_weeks,
                             exclude=pd.DatetimeIndex(out.info.get("aos", [])))
        point = out.point_log
        if prior and gamma > 0:
            full = transplant_slope(point, prior, out.info["slope_hat"], regime_specific=True)
            point = point + gamma * (full - point)
        return Forecast(point, out.q_log, {**out.info, "gamma": gamma, "n_pairs": n_pairs, "prior": prior})
    return model


# ------------------------------------------------------------------------------------- registration

def _school_frame(index):
    return pd.DataFrame({"school_holiday": school_holiday(index).astype(float)}, index=pd.DatetimeIndex(index))


def _payday_frame(index):
    return pd.DataFrame({"payday_window": payday_window(index).astype(float)}, index=pd.DatetimeIndex(index))


# Part II section 17.4 change points (optimal partitioning of weekly means). They were dated with data that run
# past the tune origins, so a step enters a fit only when the break is at least `CP_LAG` days before the origin
# (by then it would have been detectable); this limits, but cannot remove, the look-ahead.
PART2_CHANGE_POINTS = pd.to_datetime(["2025-12-22", "2026-02-16", "2026-06-08"])
CP_LAG = pd.Timedelta(days=28)


@register("forensics_cpstep", stream=STREAM, family="sarimax+exog", holiday_capable=True,
          description="Incumbent + level-step interventions at the Part II change points, each used only once it "
                      "is >= 28 days old at the origin (test of the change-point explanation).")
def forensics_cpstep(hist, horizon):
    T = hist.index[-1]
    usable = [c for c in PART2_CHANGE_POINTS if c <= T - CP_LAG]

    def steps(index):
        index = pd.DatetimeIndex(index)
        return pd.DataFrame({f"step_{c:%Y%m%d}": (index >= c).astype(float) for c in usable}, index=index)

    if not usable:
        return _airline_extra(lambda idx: pd.DataFrame(index=pd.DatetimeIndex(idx)))(hist, horizon)
    return _airline_extra(steps)(hist, horizon)


forensics_school = register(
    "forensics_school", stream=STREAM, family="sarimax+exog", holiday_capable=True,
    description="Incumbent + London school-holiday indicator (Sat before to Sun after each holiday); "
                "refutation test of the school-holiday explanation.")(_airline_extra(_school_frame))

forensics_payday = register(
    "forensics_payday", stream=STREAM, family="sarimax+exog", holiday_capable=True,
    description="Incumbent + payday window (0-6 days after the last working day of the month); "
                "refutation test of the payday/month-end explanation.")(_airline_extra(_payday_frame))


@register("forensics_ao", stream=STREAM, family="sarimax+intervention", holiday_capable=True,
          description="Incumbent + causal regime-scaled additive-outlier interventions (rest-day swaps etc.).")
def forensics_ao(hist, horizon):
    return forensic_airline(hist, horizon, ao=True, slope=False)


@register("forensics_slope", stream=STREAM, family="sarimax+slope-transplant", holiday_capable=True,
          description="Incumbent with its extrapolated slope replaced by a 26-week Theil-Sen growth prior per regime.")
def forensics_slope(hist, horizon):
    return forensic_airline(hist, horizon, ao=False, slope=True)


@register("forensics_ao_slope", stream=STREAM, family="sarimax+intervention+slope-transplant", holiday_capable=True,
          description="Incumbent + additive-outlier interventions + regime-specific slope transplant.")
def forensics_ao_slope(hist, horizon):
    return forensic_airline(hist, horizon, ao=True, slope=True)


@register("forensics_hetero_ao_slope", stream=STREAM, family="sarimax-hetero+intervention+slope-transplant",
          holiday_capable=True,
          description="Airline model with Wednesday-only measurement noise + outlier interventions + slope transplant.")
def forensics_hetero_ao_slope(hist, horizon):
    return forensic_airline(hist, horizon, ao=True, slope=True, hetero_wed=True)


forensics_ao_slope_fb = register(
    "forensics_ao_slope_fb", stream=STREAM, family="sarimax+intervention+slope-transplant+feedback",
    holiday_capable=True,
    description="forensics_ao_slope + maturity-lagged empirical-Bayes error feedback by regime x horizon band.")(
    with_error_feedback(forensics_ao_slope, "forensics_ao_slope"))

@register("forensics_hetero_ao2_slope", stream=STREAM, family="sarimax-hetero+intervention-v2+slope-transplant",
          holiday_capable=True,
          description="Wednesday-noise airline + AO v2 (reversion requirement, worked-rest-day rule) + slope transplant.")
def forensics_hetero_ao2_slope(hist, horizon):
    return forensic_airline(hist, horizon, ao=True, slope=True, hetero_wed=True, ao_v2=True)


@register("forensics_ao2_slope", stream=STREAM, family="sarimax+intervention-v2+slope-transplant",
          holiday_capable=True,
          description="Incumbent + AO v2 (reversion requirement, worked-rest-day rule) + slope transplant.")
def forensics_ao2_slope(hist, horizon):
    return forensic_airline(hist, horizon, ao=True, slope=True, ao_v2=True)


forensics_ao_slope_learned = register(
    "forensics_ao_slope_learned", stream=STREAM, family="sarimax+intervention+learned-slope-transplant",
    holiday_capable=True,
    description="forensics_ao + slope transplant whose strength is learned causally from matured error drifts "
                "(Bayesian ridge, prior centred on no correction).")(
    with_learned_transplant(forensics_ao, "forensics_ao"))

def forensics_ao2_slope_base(hist, horizon):
    """Calendar-free base: airline model on the calendar-adjusted series + AO v2 + slope transplant."""
    return forensic_airline(hist, horizon, ao=True, slope=True, ao_v2=True, calendar=False)


forensics_ao2_slope_overlay = register(
    "forensics_ao2_slope_overlay", stream=STREAM, family="base+overlay", holiday_capable=True,
    description="Calendar-free forensics_ao2_slope_base (adjusted series, AO v2, slope transplant) + incumbent overlay.")(
    with_overlay(forensics_ao2_slope_base, overlay_incumbent))

# The other S7 models handle the calendar themselves and register directly. The base below lets the assembly
# re-pair the best S7 structure with a better festive overlay; the slope transplant is also a correction that any
# linear-trend base can reuse.
BASES: dict = {"forensics_ao2_slope_base": forensics_ao2_slope_base}
CORRECTIONS = {"slope_transplant": transplant_slope, "growth_prior": growth_prior,
               "detect_additive_outliers": detect_additive_outliers}
