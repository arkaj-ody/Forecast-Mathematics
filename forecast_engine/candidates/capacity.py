"""Stream S3 - capacity x yield (hypothesis H3).

Identity.  Dashboard revenue R, net online hours H and revenue per online hour P = R / H satisfy, every day,

    ln R_t = ln H_t + ln P_t,                      ln H_t = ln A_t + ln U_t,

where A_t is the number of *active* drivers (Bolt driver-days with more than 0.25 online hours, the attendance
rule of daily_dashboard.ipynb) and U_t = H_t / A_t is hours per active driver. A forecast of ln R can therefore
be built from forecasts of the components ("product route") instead of from the revenue history alone
("direct route"). The notes (research_notes/Forecasting engine/streams/S3-capacity-yield.md) derive when this
helps and when it hurts.

Candidates (all registered with the prefix ``capacity_``):

* ``capacity_product_airline``  - the incumbent's model class (calendar regression + ARIMA(0,1,1)(0,1,1)_7) fitted
  separately to ln H and ln P; the log forecasts are added. The pure H3 test.
* ``capacity_3way_airline``     - the same class on ln A, ln U and ln P (three-way decomposition).
* ``capacity_product_ets``      - damped additive ETS on calendar-adjusted ln H and ln P, plus the incumbent overlay
  (same class as the baseline ``ets_damped_adj_overlay``).
* ``capacity_hours_hwyf``       - airline + calendar on ln H, plus the invented *hours-weighted yield filter with a
  transient AR(1) component* (HWYF-AR) for ln P. Tailored product route.
* ``capacity_3way_hwyf``        - airline + calendar on ln A and ln U, plus HWYF-AR for ln P.
* ``capacity_bsm_direct``       - univariate basic structural model on adjusted ln R + overlay (class reference).
* ``capacity_sutse_diag`` / ``capacity_sutse_full`` - the same structural model on (ln H, ln P) jointly, with
  diagonal (independent components) or full (correlated) disturbance covariances, + overlay.

Finding (tune fold, MAE in GBP; incumbent 550.24): same-class product routes lose (airline 586.63, structural
625.58 vs 564.47 direct, ETS 557.91 vs 559.57 direct); the tailored routes win (capacity_hours_hwyf 516.69,
capacity_3way_hwyf 515.30). The gain comes from giving the yield its own model class (slow level, fixed weekday
profile, short-lived transient, hours-weighted noise), not from the finer information set. See the notes.

``BASES`` holds calendar-free versions (adjusted components, no calendar terms) for re-pairing with an overlay.

Data discipline. Only ``hist`` (cut at the origin) and the driver-day panel sliced to ``date <= origin`` are used.
The driver-day panel comes from the same snapshot as the revenue series, so a date is known at the origin.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config as C
from ..baselines import overlay_incumbent, with_overlay
from ..calendar import calendar_adjusted, calendar_features
from ..data import load_driver_day
from ..protocol import Forecast, future_index
from ..registry import register

STREAM = "S3-capacity"
ACTIVE_MIN_HOURS = 0.25          # attendance rule of daily_dashboard.ipynb: a driver worked if online > 0.25 h

# Component forecasts are logged here so that component-level accuracy can be scored after a backtest
# without refitting: rows of (model, origin, date, h, component, point_log).
COMPONENT_LOG: list = []

_ACTIVE_CACHE: dict = {}


# ------------------------------------------------------------------------------------------------ data helpers

def _active_drivers_all() -> pd.Series:
    """Daily count of active Bolt drivers from the research driver-day panel (cached; sliced by callers)."""
    if "active" not in _ACTIVE_CACHE:
        dd = load_driver_day("research")
        act = dd[dd["online_hours"] > ACTIVE_MIN_HOURS].groupby("date").size()
        _ACTIVE_CACHE["active"] = act.astype(float)
    return _ACTIVE_CACHE["active"]


def components(hist: pd.DataFrame, adjusted: bool = False) -> pd.DataFrame:
    """Log components from TRAIN_START to the origin: lnR, lnH, lnP, lnA, lnU (lnR = lnH + lnP = lnA + lnU + lnP).

    The driver-day panel is sliced to dates <= the origin *here*, so no future information can enter.
    adjusted=True applies calendar.calendar_adjusted to each component; that operator is linear with a common
    neighbour set, so the identity still holds exactly on the adjusted series."""
    origin = hist.index[-1]
    frame = hist.loc[C.TRAIN_START:, ["revenue", "online_hours"]].asfreq("D")
    assert frame.notna().all().all() and (frame > 0).all().all(), "component window has a missing or zero day"
    active = _active_drivers_all().loc[:origin].reindex(frame.index).fillna(0.0).clip(lower=1.0)
    out = pd.DataFrame(index=frame.index)
    out["lnR"] = np.log(frame["revenue"])
    out["lnH"] = np.log(frame["online_hours"])
    out["lnP"] = out["lnR"] - out["lnH"]
    out["lnA"] = np.log(active)
    out["lnU"] = out["lnH"] - out["lnA"]
    if adjusted:
        out = out.apply(calendar_adjusted)
    return out


def _log_components(name: str, origin, idx, parts: dict) -> None:
    for comp, series in parts.items():
        COMPONENT_LOG.append(pd.DataFrame({"model": name, "origin": origin, "date": idx,
                                           "h": np.arange(1, len(idx) + 1), "component": comp,
                                           "point_log": np.asarray(series, dtype=float)}))


def component_log_frame() -> pd.DataFrame:
    return pd.concat(COMPONENT_LOG, ignore_index=True) if COMPONENT_LOG else pd.DataFrame()


# ------------------------------------------------------------------------------------- the incumbent's class

def airline_x(y: pd.Series, horizon: int) -> pd.Series:
    """Calendar regression with ARIMA(0,1,1)(0,1,1)_7 errors on any log series (Part I's incumbent class)."""
    idx = future_index(y, horizon)
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cols:
            fit = SARIMAX(y, exog=exog[cols], order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
            fc = fit.get_forecast(horizon, exog=calendar_features(idx)[cols])
        else:
            fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
            fc = fit.get_forecast(horizon)
    return fc.predicted_mean.set_axis(idx)


def airline_plain(y: pd.Series, horizon: int) -> pd.Series:
    """ARIMA(0,1,1)(0,1,1)_7 without regressors (for calendar-adjusted series)."""
    idx = future_index(y, horizon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    return fit.forecast(horizon).set_axis(idx)


def ets_damped_series(y: pd.Series, horizon: int) -> pd.Series:
    idx = future_index(y, horizon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add",
                       seasonal_periods=7).fit(disp=False)
    return fit.forecast(horizon).set_axis(idx)


# ------------------------------------------------------------------------------------------- product routes

def _product(name, hist, horizon, comps, fitter, adjusted):
    X = components(hist, adjusted=adjusted)
    parts = {c: fitter(X[c], horizon) for c in comps}
    idx = future_index(X, horizon)
    point = sum(parts[c].to_numpy() for c in comps)
    _log_components(name, hist.index[-1], idx, parts)
    return Forecast(pd.Series(point, index=idx), info={"components": parts})


@register("capacity_product_airline", stream=STREAM, family="product route", holiday_capable=True,
          description="airline + calendar regression on ln H and on ln P separately; ln R = ln H + ln P")
def capacity_product_airline(hist, horizon):
    return _product("capacity_product_airline", hist, horizon, ("lnH", "lnP"), airline_x, adjusted=False)


@register("capacity_3way_airline", stream=STREAM, family="product route", holiday_capable=True,
          description="airline + calendar regression on ln A (active drivers), ln U (hours per active driver), ln P")
def capacity_3way_airline(hist, horizon):
    return _product("capacity_3way_airline", hist, horizon, ("lnA", "lnU", "lnP"), airline_x, adjusted=False)


def base_product_ets(hist, horizon):
    """Calendar-free base: damped ETS on adjusted ln H and adjusted ln P, added."""
    return _product("capacity_product_ets", hist, horizon, ("lnH", "lnP"), ets_damped_series, adjusted=True)


def base_product_airline(hist, horizon):
    """Calendar-free base: airline (no regressors) on adjusted ln H and adjusted ln P, added."""
    return _product("base_product_airline", hist, horizon, ("lnH", "lnP"), airline_plain, adjusted=True)


capacity_product_ets = register("capacity_product_ets", stream=STREAM, family="product route",
                                holiday_capable=True,
                                description="damped ETS on calendar-adjusted ln H and ln P, added, + incumbent overlay")(
    with_overlay(base_product_ets, overlay_incumbent))


BASES = {
    "capacity_product_ets": base_product_ets,
    "capacity_product_airline_adj": base_product_airline,
}


# ------------------------------------------------------------------- invented: hours-weighted yield filter

def _weekday_dummies(index, ref: int = 4) -> pd.DataFrame:
    """Six weekday indicator columns (reference = Friday by default)."""
    index = pd.DatetimeIndex(index)
    cols = {f"wd{d}": (index.day_of_week == d).astype(float) for d in range(7) if d != ref}
    return pd.DataFrame(cols, index=index)


class YieldFilter(MLEModel):
    """Hours-weighted yield filter (HWYF) for log revenue per online hour.

        p_t = mu_t + c_t + x_t' beta + e_t,   e_t ~ N(0, tau2 + kappa * Hbar / H_t)
        mu_t = mu_{t-1} + delta + eta_t,      eta_t ~ N(0, sigma2_level)        (slow yield level)
        c_t = phi c_{t-1} + zeta_t,           zeta_t ~ N(0, sigma2_transient)    (optional transient demand)

    x_t holds weekday and calendar indicators (constant coefficients), delta is an optional constant drift.
    The observation variance has a day-level part tau2 (weather, events: common to every hour) and a sampling
    part kappa / H_t (a daily RPH is the mean of H_t hourly yields), so a Wednesday with 20 online hours moves
    the yield level about a fourteenth as much as a Saturday with 270. beta, delta and the initial level are
    diffuse states (GLS inside the Kalman filter); the transient starts from its stationary law; the variances
    and phi are estimated by maximum likelihood.
    """

    def __init__(self, endog, exog, hours, drift: bool = False, ar: bool = False):
        from statsmodels.tsa.statespace.initialization import Initialization
        endog = np.asarray(endog, dtype=float)
        X = np.asarray(exog, dtype=float)
        n, k = X.shape
        self.drift, self.ar = bool(drift), bool(ar)
        self.i_c = 1 + int(self.drift)                 # index of the transient state (if any)
        self.i_x = self.i_c + int(self.ar)              # first regression state
        k_states = self.i_x + k
        init = Initialization(k_states)
        init.set((0, self.i_c), "diffuse")
        if self.ar:
            init.set((self.i_c, self.i_x), "stationary")
        init.set((self.i_x, k_states), "diffuse")
        super().__init__(endog, k_states=k_states, k_posdef=1 + int(self.ar), initialization=init)
        Z = np.zeros((1, k_states, n))
        Z[0, 0, :] = 1.0
        if self.ar:
            Z[0, self.i_c, :] = 1.0
        Z[0, self.i_x:, :] = X.T
        self.ssm["design"] = Z
        T = np.eye(k_states)
        if self.drift:
            T[0, 1] = 1.0
        self.ssm["transition"] = T
        R = np.zeros((k_states, 1 + int(self.ar)))
        R[0, 0] = 1.0
        if self.ar:
            R[self.i_c, 1] = 1.0
        self.ssm["selection"] = R
        hours = np.asarray(hours, dtype=float)
        self.rel_inv_hours = np.median(hours) / hours
        self.ssm["obs_cov"] = np.zeros((1, 1, n))
        self._scale = float(np.var(np.diff(endog))) or 1e-3

    @property
    def param_names(self):
        names = ["sigma2_level", "tau2", "kappa"]
        return names + (["sigma2_transient", "phi"] if self.ar else [])

    @property
    def start_params(self):
        s = self._scale
        if self.ar:
            return np.array([0.002 * s, 0.2 * s, 0.2 * s, 0.05 * s, 0.7])
        return np.array([0.02 * s, 0.25 * s, 0.25 * s])

    def transform_params(self, unconstrained):
        u = np.asarray(unconstrained, dtype=float)
        c = u ** 2
        if self.ar:
            c[4] = 0.98 / (1.0 + np.exp(-u[4]))         # phi in (0, 0.98)
        return c

    def untransform_params(self, constrained):
        c = np.asarray(constrained, dtype=float)
        u = np.sqrt(np.abs(c))
        if self.ar:
            x = np.clip(c[4] / 0.98, 1e-6, 1 - 1e-6)
            u[4] = np.log(x / (1 - x))
        return u

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        self.ssm["state_cov", 0, 0] = params[0]
        self.ssm["obs_cov"] = (params[1] + params[2] * self.rel_inv_hours)[None, None, :]
        if self.ar:
            self.ssm["state_cov", 1, 1] = params[3]
            self.ssm["transition", self.i_c, self.i_c] = params[4]


def yield_filter_forecast(p: pd.Series, hours: pd.Series, horizon: int, drift: bool = False, ar: bool = False,
                          calendar: bool = True, homoscedastic: bool = False):
    """Fit the HWYF on log RPH `p` (hours `hours`) and forecast `horizon` days. Returns (Series, fitted params)."""
    idx = future_index(p, horizon)
    X = _weekday_dummies(p.index)
    Xf = _weekday_dummies(idx)
    if calendar:
        cal = calendar_features(p.index)
        cols = [c for c in cal.columns if cal[c].std() > 0]
        X = X.join(cal[cols])
        Xf = Xf.join(calendar_features(idx)[cols])
    h_in = np.full(len(hours), float(np.median(hours))) if homoscedastic else hours
    mod = YieldFilter(p.to_numpy(), X.to_numpy(), np.asarray(h_in), drift=drift, ar=ar)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(disp=False, maxiter=300)
    a = res.filtered_state[:, -1]
    steps = np.arange(1, horizon + 1)
    point = a[0] + (a[1] * steps if drift else 0.0) + Xf.to_numpy() @ a[mod.i_x:]
    if ar:
        point = point + a[mod.i_c] * res.params[4] ** steps
    return pd.Series(point, index=idx), dict(zip(mod.param_names, res.params))


# ---------------------------------------------- product routes with the invented yield filter (registered)

def _hwyf_route(name, hist, horizon, hours_comps, calendar=True):
    """Hours side by the incumbent's class (airline, evolving weekday profile, implicit trend), yield side by
    the hours-weighted yield filter with a transient AR(1) component (slow level, fixed weekday profile)."""
    X = components(hist, adjusted=not calendar)
    fit_hours = airline_x if calendar else airline_plain
    parts = {c: fit_hours(X[c], horizon) for c in hours_comps}
    hours = hist.loc[C.TRAIN_START:, "online_hours"].asfreq("D")
    parts["lnP"], prm = yield_filter_forecast(X["lnP"], hours, horizon, ar=True, calendar=calendar)
    idx = future_index(X, horizon)
    point = sum(parts[c].to_numpy() for c in parts)
    _log_components(name, hist.index[-1], idx, parts)
    return Forecast(pd.Series(point, index=idx), info={"components": parts, "yield_params": prm})


@register("capacity_hours_hwyf", stream=STREAM, family="product route (tailored)", holiday_capable=True,
          description="airline+calendar on ln H; hours-weighted yield filter with transient AR(1) on ln P")
def capacity_hours_hwyf(hist, horizon):
    return _hwyf_route("capacity_hours_hwyf", hist, horizon, ("lnH",))


@register("capacity_3way_hwyf", stream=STREAM, family="product route (tailored)", holiday_capable=True,
          description="airline+calendar on ln A and ln U; hours-weighted yield filter with transient AR(1) on ln P")
def capacity_3way_hwyf(hist, horizon):
    return _hwyf_route("capacity_3way_hwyf", hist, horizon, ("lnA", "lnU"))


def base_3way_hwyf(hist, horizon):
    """Calendar-free base of capacity_3way_hwyf (adjusted components, no calendar terms)."""
    return _hwyf_route("base_3way_hwyf", hist, horizon, ("lnA", "lnU"), calendar=False)


def base_hours_hwyf(hist, horizon):
    """Calendar-free base of capacity_hours_hwyf."""
    return _hwyf_route("base_hours_hwyf", hist, horizon, ("lnH",), calendar=False)


# --------------------------------------------- multivariate structural model (SUTSE), full vs diagonal

class SUTSE(MLEModel):
    """Seemingly unrelated time-series equations (Harvey 1989, ch. 8): a basic structural model per series,

        y_t = mu_t + gamma_t + eps_t,           eps_t  ~ N(0, S_eps)
        mu_{t+1} = mu_t + b_t + eta_t,          eta_t  ~ N(0, S_eta)
        b_{t+1} = b_t + zeta_t,                 zeta_t ~ N(0, diag s_zeta)
        gamma_{t+1} = -sum_{j<6} gamma_{t-j} + omega_t,  omega_t ~ N(0, diag s_omega)   (dummy weekly seasonal)

    full=True estimates S_eps and S_eta as full 2 x 2 matrices (standard deviations and a correlation each);
    full=False forces them diagonal, which is exactly K independent univariate models (the naive product
    route). With K = 1 it is the univariate BSM. A full-covariance SUTSE is invariant to non-singular linear
    maps of y, so its forecast of ln R = ln H + ln P is the same in the (ln H, ln P) or (ln R, ln H) basis.

    Parameters (constrained space): sd_eps (K), sd_eta (K), sd_zeta (K), sd_omega (K) and, if full,
    rho_eps, rho_eta. Optimised on log sd and atanh rho.
    """
    PER = 8  # level, slope, six seasonal states

    def __init__(self, endog, full: bool = True, start=None):
        endog = np.asarray(endog, dtype=float)
        if endog.ndim == 1:
            endog = endog[:, None]
        n, K = endog.shape
        assert K <= 2
        self.K, self.full = K, bool(full) and K == 2
        P = self.PER
        super().__init__(endog, k_states=K * P, k_posdef=3 * K, initialization="diffuse")
        Z = np.zeros((K, K * P))
        T = np.zeros((K * P, K * P))
        R = np.zeros((K * P, 3 * K))
        for i in range(K):
            b = i * P
            Z[i, b] = 1.0
            Z[i, b + 2] = 1.0
            T[b, b] = T[b, b + 1] = T[b + 1, b + 1] = 1.0
            T[b + 2, b + 2:b + 8] = -1.0
            for j in range(1, 6):
                T[b + 2 + j, b + 1 + j] = 1.0
            R[b, i] = R[b + 1, K + i] = R[b + 2, 2 * K + i] = 1.0
        self.ssm["design"] = Z
        self.ssm["transition"] = T
        self.ssm["selection"] = R
        self._sd = np.array([np.nanstd(np.diff(endog[:, i], 7)) for i in range(K)])
        self._start = start

    @property
    def param_names(self):
        K = self.K
        names = ([f"sd_eps{i}" for i in range(K)] + [f"sd_eta{i}" for i in range(K)]
                 + [f"sd_zeta{i}" for i in range(K)] + [f"sd_omega{i}" for i in range(K)])
        return names + (["rho_eps", "rho_eta"] if self.full else [])

    @property
    def start_params(self):
        if self._start is not None:
            return np.asarray(self._start, dtype=float)
        sd = self._sd
        start = list(0.6 * sd) + list(0.05 * sd) + list(0.002 * sd) + list(0.05 * sd)
        return np.array(start + ([0.0, 0.0] if self.full else []))

    def transform_params(self, u):
        u = np.asarray(u, dtype=float)
        c = u.copy()
        m = 4 * self.K
        c[:m] = np.exp(u[:m])
        if self.full:
            c[m:] = np.tanh(u[m:])
        return c

    def untransform_params(self, c):
        c = np.asarray(c, dtype=float)
        u = c.copy()
        m = 4 * self.K
        u[:m] = np.log(np.maximum(np.abs(c[:m]), 1e-8))
        if self.full:
            u[m:] = np.arctanh(np.clip(c[m:], -0.999, 0.999))
        return u

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        K = self.K
        sd_eps, sd_eta = params[:K], params[K:2 * K]
        zeta, omega = params[2 * K:3 * K] ** 2, params[3 * K:4 * K] ** 2
        S_eps, S_eta = np.diag(sd_eps ** 2), np.diag(sd_eta ** 2)
        if self.full:
            S_eps[0, 1] = S_eps[1, 0] = params[4 * K] * sd_eps[0] * sd_eps[1]
            S_eta[0, 1] = S_eta[1, 0] = params[4 * K + 1] * sd_eta[0] * sd_eta[1]
        Q = np.zeros((3 * K, 3 * K))
        Q[:K, :K] = S_eta
        Q[K:2 * K, K:2 * K] = np.diag(zeta)
        Q[2 * K:, 2 * K:] = np.diag(omega)
        self.ssm["obs_cov"] = S_eps
        self.ssm["state_cov"] = Q


def _fit_quiet(mod, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mod.fit(disp=False, **kw)


def sutse_forecast(Y: pd.DataFrame, horizon: int, full: bool = True):
    """Fit by ML and forecast. The full model is started from the diagonal fit (correlations 0), so its
    likelihood can only improve on the diagonal one; a full fit that ends below it is replaced by it."""
    diag = _fit_quiet(SUTSE(Y.to_numpy(), full=False), maxiter=500)
    res = diag
    if full and Y.shape[1] == 2:
        start = np.r_[diag.params, 0.0, 0.0]
        cand = _fit_quiet(SUTSE(Y.to_numpy(), full=True, start=start), maxiter=500)
        if np.isfinite(cand.llf) and cand.llf >= diag.llf - 1e-6:
            res = cand
    fc = np.asarray(res.forecast(horizon))
    idx = future_index(Y, horizon)
    return pd.DataFrame(fc.reshape(horizon, -1), index=idx, columns=Y.columns), res


def _sutse_base(name, cols, full):
    def base(hist, horizon):
        X = components(hist, adjusted=True)
        fc, res = sutse_forecast(X[list(cols)], horizon, full=full)
        _log_components(name, hist.index[-1], fc.index, {c: fc[c] for c in cols})
        return Forecast(fc.sum(axis=1), info={"sutse_params": dict(zip(res.model.param_names, res.params))})
    base.__name__ = name
    return base


base_bsm_direct = _sutse_base("capacity_bsm_direct", ("lnR",), full=False)
base_sutse_diag = _sutse_base("capacity_sutse_diag", ("lnH", "lnP"), full=False)
base_sutse_full = _sutse_base("capacity_sutse_full", ("lnH", "lnP"), full=True)

capacity_bsm_direct = register(
    "capacity_bsm_direct", stream=STREAM, family="direct route (structural)", holiday_capable=True,
    description="univariate basic structural model (local linear trend + weekly dummy seasonal) on adjusted ln R + overlay")(
    with_overlay(base_bsm_direct, overlay_incumbent))
capacity_sutse_diag = register(
    "capacity_sutse_diag", stream=STREAM, family="product route (structural)", holiday_capable=True,
    description="two independent structural models on adjusted ln H and ln P, added, + overlay")(
    with_overlay(base_sutse_diag, overlay_incumbent))
capacity_sutse_full = register(
    "capacity_sutse_full", stream=STREAM, family="product route (structural)", holiday_capable=True,
    description="bivariate SUTSE on adjusted (ln H, ln P) with full level and irregular covariances, + overlay")(
    with_overlay(base_sutse_full, overlay_incumbent))

BASES.update({
    "capacity_hours_hwyf_adj": base_hours_hwyf,
    "capacity_3way_hwyf_adj": base_3way_hwyf,
    "capacity_bsm_direct": base_bsm_direct,
    "capacity_sutse_diag": base_sutse_diag,
    "capacity_sutse_full": base_sutse_full,
})
