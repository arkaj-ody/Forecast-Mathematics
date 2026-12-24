"""Stream S1 - regime separation (hypothesis H1).

Working days and Wednesday rest days are two regimes whose log revenue differs by ~2.5 in level and by a factor
of ~11-15 in measurement variance. The pooled incumbent (`sarimax_airline_x`) forces one innovation variance and one
pair of MA parameters on both. Notes: research_notes/Forecasting engine/streams/S1-regime-separation.md.
Registered candidates:

* ``regime_compressed_airline`` - drop Wednesdays, model the remaining regular 6-day "working week" with an
  airline SARIMA(0,1,1)(0,1,1)_6 plus calendar regressors, map back to calendar dates; Wednesdays come from a
  robust (Huber) local level of log Wednesday revenue.
* ``regime_nan_airline`` - the daily airline (0,1,1)(0,1,1)_7 with Wednesdays set to missing (the Kalman filter
  skips them), plus the same Wednesday model.
* ``regime_incumbent_wedhub`` - ablation: the incumbent's working-day forecasts untouched, Wednesdays replaced by
  the robust Wednesday model. It isolates what separation buys on Wednesdays alone.
* ``regime_rsm`` (invented) - a *regime-switched-measurement* structural state-space model: one shared log level
  and slope, a working-day seasonal that ticks only on working days, a Wednesday offset kappa_t that is a slow
  random walk, and regime-specific measurement variances; all variances by exact-diffuse Gaussian maximum
  likelihood. The Kalman filter then decides, from the data, how much a Wednesday says about the working level.
* ``regime_rsm_hub`` / ``regime_rsm_trim_hub`` - the RSM on working days with the robust Huber Wednesday level;
  the ``trim`` variant refits after setting days with |one-step standardised innovation| > 3 to missing (these turn
  out to be rota swaps: the rest day moved to Monday/Tuesday and Wednesday was worked).
* ``regime_bsm_pooled`` - ablation for ``regime_rsm``: the same structural model class with one 7-day seasonal and
  one measurement variance (the pooled assumption), so the separation effect is measured within one model class.
* ``regime_rsm_trim_hub_adj_overlay`` - the calendar-free ``regime_rsm_trim_hub`` base with the incumbent overlay.

Also here, backtested in scratch only: horizon-matched estimation of the airline MA parameters (``hme_select``,
``compressed_airline_hme``, ``pooled_airline_hme``; refuted) and ``incumbent_despiked`` (contamination test).

Calendar-free bases (trained on ``train_log(hist, adjusted=True)``) are exposed in ``BASES``.

Every function uses only ``hist`` (cut at the forecast origin). Nothing here reads any other file.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..baselines import overlay_incumbent, sarimax_airline_x, with_overlay
from ..calendar import calendar_features, calendar_flag
from ..protocol import Forecast, future_index, train_log
from ..registry import register

STREAM = "S1-regime"
WED = 2
Z80 = float(norm.ppf(0.9))
WORK_CAL = ("festive", "festive_peak", "bank_holiday")     # calendar columns that can touch a working day
WED_CAL = ("festive_wednesday",)                           # and the one that touches a Wednesday


def _is_wed(index) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(index).day_of_week == WED)


def _live_columns(frame: pd.DataFrame, columns) -> list:
    """Calendar columns that vary in the training window (others cannot be estimated: same rule as Part I)."""
    return [c for c in columns if frame[c].std() > 0]


# ============================================================================================ Wednesday model

def huber_local_level(w: np.ndarray, alpha: float = 0.3, c: float = 1.0, burn: int = 4):
    """Robust (Huber-clipped) local level of an ordered series, filtered causally.

        m_{k+1} = m_k + alpha * psi_c(w_k - m_k),   psi_c(r) = clip(r, -c s_k, c s_k),

    where s_k is the running normalised MAD of the past one-step innovations (an initial MAD of the first
    eight values until six innovations exist). With c -> inf this is simple exponential smoothing (the steady
    state of the local-level Kalman filter with gain alpha); clipping bounds the influence of the "worked
    Wednesdays" (log spikes of +1 to +2.4) on the level, which is an M-estimate of the location of the
    predictive distribution, i.e. close to its median. Returns (level after the last value, innovations).
    """
    w = np.asarray(w, dtype=float)
    if len(w) == 0:
        raise ValueError("no Wednesdays to learn from")
    if len(w) <= burn:
        return float(np.median(w)), np.array([])
    m = float(np.median(w[:burn]))
    head = w[: min(8, len(w))]
    s0 = 1.4826 * float(np.median(np.abs(head - np.median(head)))) or 0.3
    innov = []
    for v in w[burn:]:
        r = v - m
        s = 1.4826 * float(np.median(np.abs(innov))) if len(innov) >= 6 else s0
        s = max(s, 1e-3)
        m += alpha * float(np.clip(r, -c * s, c * s))
        innov.append(r)
    return m, np.asarray(innov)


def wednesday_forecast(y: pd.Series, future: pd.DatetimeIndex, alpha: float = 0.3, c: float = 1.0,
                       adjusted: bool = False) -> tuple[pd.Series, pd.DataFrame]:
    """Log forecast for the Wednesdays in `future` (a flat robust local level), plus 80% quantiles.

    Calendar-flagged training Wednesdays (the festive ones) are excluded from the level. If `adjusted` is False
    and the training window holds festive Wednesdays, a festive-Wednesday log effect is estimated as the median
    of (log y - robust level just before the season) over them and added on future festive Wednesdays; with no
    festive Wednesday in training the effect is 0, as in the incumbent (whose column would be dropped).
    """
    wed_mask = _is_wed(y.index)
    flag = calendar_flag(y.index)
    clean = y[wed_mask & ~flag]
    level, innov = huber_local_level(clean.to_numpy(), alpha=alpha, c=c)
    fw = future[_is_wed(future)]
    point = pd.Series(level, index=fw)
    if not adjusted:
        fest_train = y[wed_mask & np.asarray(calendar_features(y.index)["festive_wednesday"] == 1)]
        if len(fest_train):
            effects = []
            for d, v in fest_train.items():
                before = clean[clean.index < d]
                if len(before) >= 4:
                    effects.append(v - huber_local_level(before.to_numpy(), alpha=alpha, c=c)[0])
            if effects:
                fest_future = np.asarray(calendar_features(fw)["festive_wednesday"] == 1)
                point = point + np.where(fest_future, float(np.median(effects)), 0.0)
    # 80% band from the empirical spread of past innovations (heavy-tailed: quantiles, not a Gaussian SD).
    if len(innov) >= 8:
        lo, hi = np.quantile(innov, [0.1, 0.9])
    else:
        lo, hi = -0.6, 0.6
    q = pd.DataFrame({0.1: point + lo, 0.9: point + hi}, index=fw)
    return point, q


# ========================================================================================= working-day models

def _compressed_airline(y: pd.Series, future: pd.DatetimeIndex, use_calendar: bool):
    """Airline SARIMA(0,1,1)(0,1,1)_6 on the working-day subsequence (every week has exactly six), with the
    calendar columns that touch working days as regressors. Returns (point, q) on the working days of `future`."""
    work = y[~_is_wed(y.index)]
    fw = future[~_is_wed(future)]
    cols = []
    if use_calendar:
        ex = calendar_features(work.index)
        cols = _live_columns(ex, WORK_CAL)
    exog = calendar_features(work.index)[cols].to_numpy() if cols else None
    exog_f = calendar_features(fw)[cols].to_numpy() if cols else None
    fit = SARIMAX(work.to_numpy(), exog=exog, order=(0, 1, 1), seasonal_order=(0, 1, 1, 6)).fit(disp=False)
    fc = fit.get_forecast(len(fw), exog=exog_f)
    point = pd.Series(np.asarray(fc.predicted_mean), index=fw)
    se = pd.Series(np.asarray(fc.se_mean), index=fw)
    q = pd.DataFrame({0.1: point - Z80 * se, 0.9: point + Z80 * se})
    return point, q, fit


def _nan_airline(y: pd.Series, future: pd.DatetimeIndex, use_calendar: bool):
    """Daily airline (0,1,1)(0,1,1)_7 with Wednesdays set to missing. The state-space SARIMAX skips missing
    observations in the Kalman filter, so Wednesday noise never enters the likelihood or the state."""
    yy = y.copy()
    yy[_is_wed(yy.index)] = np.nan
    cols = []
    if use_calendar:
        ex = calendar_features(y.index)
        ex = ex[~_is_wed(y.index)]
        cols = _live_columns(ex, WORK_CAL)
    exog = calendar_features(y.index)[cols].to_numpy() if cols else None
    exog_f = calendar_features(future)[cols].to_numpy() if cols else None
    fit = SARIMAX(yy.to_numpy(), exog=exog, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    fc = fit.get_forecast(len(future), exog=exog_f)
    point = pd.Series(np.asarray(fc.predicted_mean), index=future)
    se = pd.Series(np.asarray(fc.se_mean), index=future)
    fw = future[~_is_wed(future)]
    q = pd.DataFrame({0.1: point - Z80 * se, 0.9: point + Z80 * se}).loc[fw]
    return point.loc[fw], q, fit


def _assemble(future, work_point, work_q, wed_point, wed_q, info) -> Forecast:
    point = pd.concat([work_point, wed_point]).sort_index().reindex(future)
    q = pd.concat([work_q, wed_q]).sort_index().reindex(future)
    return Forecast(point, q, info)


def _two_regime(working, adjusted: bool):
    def model(hist, horizon):
        y = train_log(hist, adjusted=adjusted)
        future = future_index(hist, horizon)
        wp, wq, fit = working(y, future, use_calendar=not adjusted)
        dp, dq = wednesday_forecast(y, future, adjusted=adjusted)
        return _assemble(future, wp, wq, dp, dq, {"params": dict(zip(fit.param_names, fit.params))})
    return model


compressed_airline = _two_regime(_compressed_airline, adjusted=False)
nan_airline = _two_regime(_nan_airline, adjusted=False)
compressed_airline_base = _two_regime(_compressed_airline, adjusted=True)
nan_airline_base = _two_regime(_nan_airline, adjusted=True)


# ============================================= horizon-matched estimation (HME) of the airline MA parameters

HME_GRID_THETA = (-0.7, -0.8, -0.85, -0.9, -0.95, -0.98)
HME_GRID_STHETA = (-0.7, -0.8, -0.85, -0.9, -0.95, -0.98)


def airline_innovations(y: np.ndarray, theta: float, stheta: float, s: int) -> np.ndarray:
    """Conditional (CSS) innovations of (1-B)(1-B^s) y_t = (1 + theta B)(1 + stheta B^s) e_t, e = 0 before s+1."""
    n = len(y)
    e = np.zeros(n)
    w = np.zeros(n)
    w[s + 1:] = y[s + 1:] - y[s:-1] - y[1:-s] + y[:-s - 1]
    ts = theta * stheta
    for t in range(s + 1, n):
        e[t] = w[t] - theta * e[t - 1] - stheta * e[t - s] - ts * e[t - s - 1]
    return e


def airline_multistep(y: np.ndarray, e: np.ndarray, origins: np.ndarray, H: int, theta: float, stheta: float,
                      s: int) -> np.ndarray:
    """h = 1..H log forecasts from each in-sample origin index o (last observed index), vectorised over origins:
    yhat_{o+h} = yhat_{o+h-1} + yhat_{o+h-s} - yhat_{o+h-s-1} + theta e_{o+h-1} + stheta e_{o+h-s} + theta stheta
    e_{o+h-s-1}, with future innovations set to 0 and yhat = y for observed indices. Returns (len(origins), H)."""
    k = len(origins)
    back = s + 1
    Y = np.zeros((k, back + H))
    E = np.zeros((k, back + H))
    for j, o in enumerate(origins):
        Y[j, :back] = y[o - s: o + 1]
        E[j, :back] = e[o - s: o + 1]
    ts = theta * stheta
    for h in range(H):
        t = back + h
        Y[:, t] = (Y[:, t - 1] + Y[:, t - s] - Y[:, t - s - 1]
                   + theta * E[:, t - 1] + stheta * E[:, t - s] + ts * E[:, t - s - 1])
    return Y[:, back:]


def airline_multistep_exact(y: np.ndarray, origins: np.ndarray, H: int, theta: float, stheta: float,
                            s: int) -> np.ndarray:
    """As `airline_multistep`, but from the exact Kalman-filtered states of the statsmodels SARIMAX state space:
    yhat_{o+h|o} = Z T^h a_{o|o}. Unlike CSS, the initial weekday pattern is estimated (diffuse prior) rather
    than frozen at the first week's values, which matters when stheta is near -1."""
    mod = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, s))
    res = mod.filter(np.array([theta, stheta, 1.0]))
    a = res.filter_results.filtered_state[:, origins].T                     # (k, m)
    Z = np.asarray(mod.ssm["design"])[0, :, 0] if mod.ssm["design"].ndim == 3 else np.asarray(mod.ssm["design"])[0]
    T = np.asarray(mod.ssm["transition"])
    T = T[:, :, 0] if T.ndim == 3 else T
    rows, v = [], Z.copy()
    for _ in range(H):
        v = v @ T                                                            # Z T^h
        rows.append(v.copy())
    return a @ np.array(rows).T                                              # (k, H)


def hme_select(y_adj: np.ndarray, s: int, H: int, step: int, warmup: int = 60,
               grid_theta=HME_GRID_THETA, grid_stheta=HME_GRID_STHETA, exact: bool = True
               ) -> tuple[float, float, pd.DataFrame]:
    """Choose (theta, stheta) minimising the in-sample trace loss

        L(theta, stheta) = sum_o sum_{h=1}^{min(H, n-1-o)} | exp(y_{o+h}) - exp(yhat_{o+h|o}) |

    over pseudo-origins o = warmup, warmup + step, ... inside the training window: the absolute error in pounds
    of the 1..H-step forecasts, i.e. the loss the backtest scores, instead of the one-step Gaussian likelihood.
    Uses only the training series it is given (causal)."""
    n = len(y_adj)
    origins = np.arange(warmup, n - 1, step)
    level = np.exp(y_adj)
    rows = []
    for th in grid_theta:
        for sth in grid_stheta:
            if exact:
                f = airline_multistep_exact(y_adj, origins, H, th, sth, s)
            else:
                e = airline_innovations(y_adj, th, sth, s)
                f = airline_multistep(y_adj, e, origins, H, th, sth, s)
            loss, count = 0.0, 0
            for j, o in enumerate(origins):
                m = min(H, n - 1 - o)
                loss += np.abs(level[o + 1: o + 1 + m] - np.exp(f[j, :m])).sum()
                count += m
            rows.append({"theta": th, "stheta": sth, "loss": loss / count})
    table = pd.DataFrame(rows)
    best = table.loc[table["loss"].idxmin()]
    return float(best["theta"]), float(best["stheta"]), table


def _compressed_airline_hme(y: pd.Series, future: pd.DatetimeIndex, use_calendar: bool, y_adj: pd.Series):
    work_adj = y_adj[~_is_wed(y_adj.index)].to_numpy()
    th, sth, _ = hme_select(work_adj, s=6, H=37, step=6)
    work = y[~_is_wed(y.index)]
    fw = future[~_is_wed(future)]
    cols = []
    if use_calendar:
        cols = _live_columns(calendar_features(work.index), WORK_CAL)
    exog = calendar_features(work.index)[cols].to_numpy() if cols else None
    exog_f = calendar_features(fw)[cols].to_numpy() if cols else None
    mod = SARIMAX(work.to_numpy(), exog=exog, order=(0, 1, 1), seasonal_order=(0, 1, 1, 6))
    with mod.fix_params({"ma.L1": th, "ma.S.L6": sth}):
        fit = mod.fit(disp=False)
    fc = fit.get_forecast(len(fw), exog=exog_f)
    point = pd.Series(np.asarray(fc.predicted_mean), index=fw)
    se = pd.Series(np.asarray(fc.se_mean), index=fw)
    q = pd.DataFrame({0.1: point - Z80 * se, 0.9: point + Z80 * se})
    return point, q, fit, (th, sth)


def _hme_two_regime(adjusted: bool):
    def model(hist, horizon):
        y = train_log(hist, adjusted=adjusted)
        y_adj = y if adjusted else train_log(hist, adjusted=True)
        future = future_index(hist, horizon)
        wp, wq, fit, (th, sth) = _compressed_airline_hme(y, future, not adjusted, y_adj)
        dp, dq = wednesday_forecast(y, future, adjusted=adjusted)
        return _assemble(future, wp, wq, dp, dq, {"theta": th, "stheta": sth})
    return model


compressed_airline_hme = _hme_two_regime(adjusted=False)
compressed_airline_hme_base = _hme_two_regime(adjusted=True)


def pooled_airline_hme(hist, horizon):
    """Control for the 2x2 design: the incumbent's pooled daily specification (7-day season, Wednesdays in the
    likelihood, incumbent calendar columns) with (theta, stheta) chosen by the same trace loss on the pooled
    calendar-adjusted daily series. Wednesdays come from the pooled model itself."""
    y = train_log(hist)
    y_adj = train_log(hist, adjusted=True)
    th, sth, _ = hme_select(y_adj.to_numpy(), s=7, H=43, step=7)
    future = future_index(hist, horizon)
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    mod = SARIMAX(y.to_numpy(), exog=exog[cols].to_numpy() if cols else None, order=(0, 1, 1),
                  seasonal_order=(0, 1, 1, 7))
    with mod.fix_params({"ma.L1": th, "ma.S.L7": sth}):
        fit = mod.fit(disp=False)
    fc = fit.get_forecast(horizon, exog=calendar_features(future)[cols].to_numpy() if cols else None)
    return Forecast(pd.Series(np.asarray(fc.predicted_mean), index=future), info={"theta": th, "stheta": sth})


def incumbent_wedhub(hist, horizon):
    """Ablation: incumbent forecasts on working days, robust Wednesday level on Wednesdays."""
    inc = sarimax_airline_x(hist, horizon)
    y = train_log(hist)
    future = inc.point_log.index
    dp, _ = wednesday_forecast(y, future)
    point = inc.point_log.copy()
    point.loc[dp.index] = dp
    return Forecast(point, info={})


def wednesday_breaches(y: pd.Series, z: float = 3.0, alpha: float = 0.3, c: float = 1.0) -> pd.DatetimeIndex:
    """Wednesdays that breach the rest-day regime: robust standardised innovation |w_k - m_k| / s_k > z against the
    causal Huber level (same filter as `huber_local_level`). They are mostly 'worked Wednesdays' (22 Apr 2026 at
    0.98 of a working day) and near-empty ones (7 Oct 2026, GBP 25). Calendar-flagged Wednesdays are skipped."""
    wed = y[_is_wed(y.index) & ~calendar_flag(y.index)]
    w = wed.to_numpy()
    if len(w) <= 4:
        return pd.DatetimeIndex([])
    m = float(np.median(w[:4]))
    head = w[: min(8, len(w))]
    s0 = 1.4826 * float(np.median(np.abs(head - np.median(head)))) or 0.3
    innov, out = [], []
    for d, v in zip(wed.index[4:], w[4:]):
        r = v - m
        s = max(1.4826 * float(np.median(np.abs(innov))) if len(innov) >= 6 else s0, 1e-3)
        if abs(r) > z * s:
            out.append(d)
        m += alpha * float(np.clip(r, -c * s, c * s))
        innov.append(r)
    return pd.DatetimeIndex(out)


def incumbent_despiked(hist, horizon):
    """Contamination test: the incumbent's pooled specification refitted with the regime-breaching Wednesdays set
    to missing (all other Wednesdays kept in the likelihood); Wednesdays from the robust Huber level."""
    y = train_log(hist)
    future = future_index(hist, horizon)
    yy = y.copy()
    breaches = wednesday_breaches(y)
    yy.loc[breaches] = np.nan
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    fit = SARIMAX(yy.to_numpy(), exog=exog[cols].to_numpy() if cols else None, order=(0, 1, 1),
                  seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    fc = fit.get_forecast(horizon, exog=calendar_features(future)[cols].to_numpy() if cols else None)
    point = pd.Series(np.asarray(fc.predicted_mean), index=future)
    dp, _ = wednesday_forecast(y, future)
    point.loc[dp.index] = dp
    return Forecast(point, info={"breaches": list(breaches.strftime("%Y-%m-%d")),
                                 "params": dict(zip(fit.param_names, fit.params))})


# ===================================================== invented: regime-switched-measurement state space

class RegimeSwitchedMeasurementSS(MLEModel):
    """Structural model with regime-specific measurement equations (S1 invention; derivation in the notes).

    State alpha_t = (mu_t, beta_t, s_t, s_{t-1}, ..., s_{t-S+2}, kappa_t, b_1..b_K):

        working day:  y_t = mu_t + s_t   + x_t' b + eps_t,   eps_t ~ N(0, sigma2_w)
        Wednesday:    y_t = mu_t + kappa_t + x_t' b + eta_t,   eta_t ~ N(0, sigma2_d)

        mu_{t+1} = mu_t + beta_t + xi_t,  beta_{t+1} = beta_t + zeta_t           (calendar time)
        s: dummy seasonal of period S = 6 that rotates (with disturbance omega_t) only when day t+1 is a
           working day, and is held fixed across the Tuesday -> Wednesday step;
        kappa_{t+1} = kappa_t + nu_t   (the Wednesday log offset, a slow random walk);
        b: calendar coefficients, constant (zero-variance states, diffuse prior = GLS estimates).

    Six variances (sigma2_w, sigma2_d, xi, zeta, omega, nu) by exact-diffuse Gaussian ML (prediction-error
    decomposition). `pooled=True` gives the ablation: a 7-day seasonal that rotates every day, Wednesday
    measured as y = mu + s + eps with the same variance as working days, no kappa.
    """

    def __init__(self, endog, index, exog: np.ndarray | None, pooled: bool = False, slope: bool = True):
        self.pooled, self.slope = pooled, slope
        n = len(endog)
        wed = _is_wed(index)
        S = 7 if pooled else 6
        k_x = 0 if exog is None else exog.shape[1]
        i_mu, i_beta, i_s = 0, 1, 2
        i_kappa = i_s + (S - 1)
        i_b = i_kappa + (0 if pooled else 1)
        m = i_b + k_x
        k_posdef = 4 if not pooled else 3
        super().__init__(endog, k_states=m, k_posdef=k_posdef, initialization="diffuse")
        self.wed = wed
        design = np.zeros((1, m, n))
        design[0, i_mu, :] = 1.0
        if pooled:
            design[0, i_s, :] = 1.0
        else:
            design[0, i_s, ~wed] = 1.0
            design[0, i_kappa, wed] = 1.0
        if k_x:
            design[0, i_b:, :] = exog.T
        rotate = np.zeros((m, m))
        hold = np.zeros((m, m))
        for T in (rotate, hold):
            T[i_mu, i_mu] = 1.0
            T[i_mu, i_beta] = 1.0 if slope else 0.0
            T[i_beta, i_beta] = 1.0 if slope else 0.0
            if not pooled:
                T[i_kappa, i_kappa] = 1.0
            for j in range(i_b, m):
                T[j, j] = 1.0
        rotate[i_s, i_s:i_s + S - 1] = -1.0
        for j in range(1, S - 1):
            rotate[i_s + j, i_s + j - 1] = 1.0
        for j in range(S - 1):
            hold[i_s + j, i_s + j] = 1.0
        # transition[:, :, t] maps alpha_t to alpha_{t+1}: rotate iff day t+1 is a working day (pooled: always).
        nxt_wed = np.r_[wed[1:], False]
        hold_step = nxt_wed & (not pooled)
        transition = np.where((hold_step)[None, None, :], hold[:, :, None], rotate[:, :, None])
        selection = np.zeros((m, k_posdef, n))
        selection[i_mu, 0, :] = 1.0
        selection[i_beta, 1, :] = 1.0 if slope else 0.0
        selection[i_s, 2, :] = np.where(hold_step, 0.0, 1.0)
        if not pooled:
            selection[i_kappa, 3, :] = 1.0
        self["design"] = design
        self["transition"] = transition
        self["selection"] = selection
        self["obs_cov"] = np.zeros((1, 1, n))
        self["state_cov"] = np.zeros((k_posdef, k_posdef))
        self.idx = dict(mu=i_mu, beta=i_beta, s=i_s, kappa=i_kappa, b=i_b)

    @property
    def param_names(self):
        names = ["sigma2.work", "sigma2.wed", "sigma2.level", "sigma2.slope", "sigma2.seasonal"]
        if self.pooled:
            names.remove("sigma2.wed")
        else:
            names.append("sigma2.kappa")
        if not self.slope:
            names.remove("sigma2.slope")
        return names

    @property
    def start_params(self):
        start = {"sigma2.work": 0.02, "sigma2.wed": 0.3, "sigma2.level": 1e-3, "sigma2.slope": 1e-7,
                 "sigma2.seasonal": 1e-4, "sigma2.kappa": 3e-3}
        return np.array([start[k] for k in self.param_names])

    def transform_params(self, unconstrained):
        return np.exp(unconstrained)

    def untransform_params(self, constrained):
        return np.log(np.maximum(constrained, 1e-12))

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        p = dict(zip(self.param_names, params))
        h = np.full(self.nobs, p["sigma2.work"])
        if not self.pooled:
            h[self.wed] = p["sigma2.wed"]
        self["obs_cov", 0, 0, :] = h
        q = [p["sigma2.level"], p.get("sigma2.slope", 0.0), p["sigma2.seasonal"]]
        if not self.pooled:
            q.append(p["sigma2.kappa"])
        self["state_cov"] = np.diag(q)


def _rsm_forecast(hist, horizon, pooled: bool, adjusted: bool, slope: bool = True, trim: float | None = None):
    y = train_log(hist, adjusted=adjusted)
    future = future_index(hist, horizon)
    idx = y.index.append(future)
    endog = np.r_[y.to_numpy(), np.full(horizon, np.nan)]
    exog = None
    if not adjusted:
        cal = calendar_features(idx)
        cal_train = cal.iloc[: len(y)]
        cols = _live_columns(cal_train, WORK_CAL + WED_CAL)
        if cols:
            exog = cal[cols].to_numpy()
    mod = RegimeSwitchedMeasurementSS(endog, idx, exog, pooled=pooled, slope=slope)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(disp=False, maxiter=500)
    n_masked = 0
    if trim is not None:
        # Trimmed (outlier-as-missing) refit: observations whose one-step standardised innovation exceeds `trim`
        # are set to missing and the variances re-estimated. Under heavy tails this is a hard-rejection
        # M-estimator; it stops worked Wednesdays and event days from inflating sigma2.kappa and the gains.
        z = np.asarray(res.filter_results.standardized_forecasts_error[0, : len(y)])
        z[:14] = 0.0                                          # diffuse start: no reliable innovation scale
        bad = np.abs(np.nan_to_num(z)) > trim
        n_masked = int(bad.sum())
        if n_masked:
            endog2 = endog.copy()
            endog2[: len(y)][bad] = np.nan
            mod = RegimeSwitchedMeasurementSS(endog2, idx, exog, pooled=pooled, slope=slope)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = mod.fit(start_params=res.params, disp=False, maxiter=500)
    fr = res.filter_results
    point = pd.Series(np.asarray(fr.forecasts[0, len(y):]), index=future)
    se = pd.Series(np.sqrt(np.asarray(fr.forecasts_error_cov[0, 0, len(y):])), index=future)
    q = pd.DataFrame({0.1: point - Z80 * se, 0.9: point + Z80 * se})
    return Forecast(point, q, {"params": dict(zip(mod.param_names, res.params)), "llf": float(res.llf),
                               "n_masked": n_masked})


def rsm(hist, horizon):
    return _rsm_forecast(hist, horizon, pooled=False, adjusted=False)


def bsm_pooled(hist, horizon):
    return _rsm_forecast(hist, horizon, pooled=True, adjusted=False)


def rsm_base(hist, horizon):
    return _rsm_forecast(hist, horizon, pooled=False, adjusted=True)


def _with_huber_wednesday(working_model, adjusted: bool = False):
    """Replace a model's Wednesday forecasts (and quantiles) by the robust Huber Wednesday level."""
    def model(hist, horizon):
        out = working_model(hist, horizon)
        y = train_log(hist, adjusted=adjusted)
        dp, dq = wednesday_forecast(y, out.point_log.index, adjusted=adjusted)
        point = out.point_log.copy()
        point.loc[dp.index] = dp
        q = None
        if out.q_log is not None:
            q = out.q_log.copy()
            q.loc[dq.index, :] = dq.to_numpy()
        return Forecast(point, q, out.info)
    return model


def rsm_trim(hist, horizon):
    return _rsm_forecast(hist, horizon, pooled=False, adjusted=False, trim=3.0)


def rsm_trim_base(hist, horizon):
    return _rsm_forecast(hist, horizon, pooled=False, adjusted=True, trim=3.0)


rsm_hub = _with_huber_wednesday(rsm)
rsm_trim_hub = _with_huber_wednesday(rsm_trim)
rsm_hub_base = _with_huber_wednesday(rsm_base, adjusted=True)
rsm_trim_hub_base = _with_huber_wednesday(rsm_trim_base, adjusted=True)


# ================================================================================================ registry

BASES = {
    "regime_rsm_trim_hub_base": rsm_trim_hub_base,
    "regime_rsm_hub_base": rsm_hub_base,
    "regime_compressed_airline_base": compressed_airline_base,
    "regime_nan_airline_base": nan_airline_base,
}

# Exploratory models backtested in scratch only (not registered; see the notes): compressed_airline_hme,
# pooled_airline_hme, incumbent_despiked, the no-slope RSM, and the overlay versions of the other bases.

register("regime_incumbent_wedhub", stream=STREAM, family="sarima-regime", holiday_capable=True,
         description="Wednesday-only separation: incumbent on working days, robust Huber local level (with a "
                     "festive-Wednesday effect) on Wednesdays")(incumbent_wedhub)
register("regime_compressed_airline", stream=STREAM, family="sarima-regime", holiday_capable=True,
         description="Working days as a 6-day-season airline SARIMA with calendar regressors; Wednesdays from the "
                     "robust Huber local level")(compressed_airline)
register("regime_nan_airline", stream=STREAM, family="sarima-regime", holiday_capable=True,
         description="Daily airline SARIMA with Wednesdays as missing observations (Kalman skips them) and "
                     "calendar regressors; Wednesdays from the robust Huber local level")(nan_airline)
register("regime_rsm", stream=STREAM, family="state-space-regime", holiday_capable=True,
         description="Invented regime-switched-measurement structural state space: shared level/slope, "
                     "working-day seasonal, Wednesday offset random walk, regime-specific variances by ML")(rsm)
register("regime_rsm_hub", stream=STREAM, family="state-space-regime", holiday_capable=True,
         description="regime_rsm on working days, robust Huber local level on Wednesdays")(rsm_hub)
register("regime_rsm_trim_hub", stream=STREAM, family="state-space-regime", holiday_capable=True,
         description="regime_rsm with a trimmed refit (|one-step z| > 3 set to missing: rota swaps, worked "
                     "Wednesdays) on working days, robust Huber local level on Wednesdays")(rsm_trim_hub)
register("regime_bsm_pooled", stream=STREAM, family="state-space-regime", holiday_capable=True,
         description="Ablation of regime_rsm: same structural class, pooled 7-day seasonal and one "
                     "measurement variance")(bsm_pooled)
register("regime_rsm_trim_hub_adj_overlay", stream=STREAM, family="state-space-regime", holiday_capable=True,
         description="Calendar-free regime_rsm_trim_hub base on the calendar-adjusted series, with the incumbent "
                     "calendar overlay")(with_overlay(rsm_trim_hub_base, overlay_incumbent))
