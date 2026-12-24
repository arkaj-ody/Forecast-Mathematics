"""Stream S4: robustness and machine-learning challengers (hypothesis H4).

H4: heavy-tail-aware or outlier-robust fitting lowers tune-fold MAE against Gaussian fitting of the same
structure. Notes: research_notes/Forecasting engine/streams/S4-robust-and-ml.md.

Candidates (all names prefixed ``robust_``)
-------------------------------------------
* ``robust_airline_gauss``  control: airline ARIMA(0,1,1)(0,1,1)_7 by conditional least squares (CSS) on the
  calendar-adjusted log series, plus the incumbent overlay. Same code path as the robust filter with c = inf.
* ``robust_airline_wls``    control 2: the same, but each one-step error is scaled by its regime's SD
  (Wednesday rest days vs working days): Gaussian, heteroskedastic, still unbounded influence.
* ``robust_airline_huber``  invented: regime-scaled Huber-filtered airline. Innovations are clipped at
  c* sigma_r inside the recursion (so an outlier cannot enter the state), theta/Theta are Huber M-estimates, and
  the clipping constant c* = argmin_c E psi_c^2 / (E psi_c')^2 under the Student-t fitted at the origin
  (derived in the notes from the steady-state variance of the filtered level).
* ``robust_airline_clean``  outlier-cleaned incumbent: causal regime-scaled modified z > 3.5 on the
  one-step standardised innovations; flagged training days become missing (Kalman additive-outlier
  treatment) and the incumbent SARIMAX with calendar regressors is refitted (up to 3 passes).
* ``robust_airline_filtclean`` the exact-ML incumbent wrapped in an iterated regime-scaled Huber
  filter-cleaner (its robust twin). Negative result: integrator wind-up on ramps (see notes).
* ``robust_dcs_t``          score-driven (DCS/GAS) Student-t structural model: local level, constant drift and
  7 weekday effects on log revenue, regime-specific gains and scales (Wednesday vs working day), fitted by
  maximum likelihood. The drift is the full-window long difference of log weekly revenue (same for every
  score), not a likelihood parameter: one-step likelihood barely identifies it (drift ablation in the notes).
* ``robust_dcs_gauss``      the same structure with a Gaussian score (nu = inf): the H4 control for DCS-t.
* ``robust_dcs_huber``      the same structure with a Huber score whose clip constant is the derived c*(nu),
  nu taken from the DCS-t fit at the same origin (bounded but not redescending influence).
* ``robust_lad_dls``        discounted least absolute deviations (robust Brown smoothing): weighted median
  regression on level + damped slope + weekday, discount chosen causally by an inner rolling-origin backtest.
* ``robust_hgb_direct``     direct multi-horizon gradient boosting (absolute-error loss), target = log
  revenue minus a robust same-weekday anchor, causal features, horizon as a feature.

Every calendar-free base is in ``BASES`` (trained on ``train_log(hist, adjusted=True)``); the registered
holiday-capable candidates are ``with_overlay(base, overlay_incumbent)``, except ``robust_airline_clean``,
which keeps the incumbent's own calendar regressors.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy import integrate, optimize, sparse, stats
from scipy.special import expit, gammaln
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..baselines import overlay_incumbent, with_overlay
from ..calendar import calendar_features, calendar_flag
from ..protocol import Forecast, future_index, train_log
from ..registry import register

STREAM = "S4-robust"
MAD_K = 1.482602218505602          # 1 / Phi^{-1}(0.75): MAD -> SD under the normal
BURN = 29                          # one-step errors before this index are start-up transients (CSS)
SCALE_WINDOW = 182                 # days of recent one-step errors used for the regime scales


# ============================================================================================ helpers

def _is_wed(index) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(index).day_of_week == 2)


def mad_scale(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    return float(MAD_K * np.median(np.abs(x - np.median(x))))


def huber_rho(x: np.ndarray, c: float) -> np.ndarray:
    a = np.abs(x)
    if not np.isfinite(c):
        return 0.5 * x * x
    return np.where(a <= c, 0.5 * x * x, c * a - 0.5 * c * c)


def huber_variance_ratio(c: float, nu: float) -> float:
    """V(c) = E[psi_c(X)^2] / (E[psi_c'(X)])^2 for X = s T_nu, with s chosen so that MAD_K * MAD(X) = 1
    (X is measured in the same robust units as the standardised errors). Huber's asymptotic-variance
    functional; the notes show it is also the factor by which clipping scales the filtered-level variance."""
    s = 1.0 / (MAD_K * stats.t.ppf(0.75, nu))
    a = c / s                                         # clip point in T units
    p_in = 2 * stats.t.cdf(a, nu) - 1                 # E psi' = P(|X| <= c)
    inner, _ = integrate.quad(lambda u: u * u * stats.t.pdf(u, nu), -a, a, limit=200)
    e_psi2 = s * s * inner + c * c * (1 - p_in)
    return e_psi2 / (p_in * p_in)


def optimal_huber_c(nu: float, lo: float = 0.4, hi: float = 6.0) -> float:
    """c* = argmin_c V(c) under t_nu (robust units). Gaussian-like tails push c* to the upper bound."""
    nu = float(np.clip(nu, 1.2, 200.0))
    res = optimize.minimize_scalar(lambda c: huber_variance_ratio(c, nu), bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-3})
    return float(res.x)


def fit_t_dof(z: np.ndarray) -> float:
    """ML degrees of freedom of a zero-location Student-t for standardised errors z (clamped)."""
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nu, _, _ = stats.t.fit(z, floc=0.0)
    except Exception:
        nu = 5.0
    return float(np.clip(nu, 1.2, 200.0))


# ================================================================== (1-3) airline: Gaussian, WLS, Huber

def _airline_pass(y, theta, Theta, sig, c, n_future=0):
    """Airline ARIMA(0,1,1)(0,1,1)_7 one-step recursion in error-correction form, with an optional
    robust filter: the innovation fed back into the state is e*_t = sig_t psi_c(e_t / sig_t) (Huber psi),
    i.e. the observation is replaced by y*_t = yhat_t + e*_t before it enters any later prediction.
    c = inf gives the ordinary (Gaussian) CSS recursion. Returns raw one-step errors e, cleaned series y*,
    and the h-step forecasts (future innovations zero)."""
    n = len(y)
    ys = [float(v) for v in y[:8]]
    es = [0.0] * 8
    e = [0.0] * 8
    tT = theta * Theta
    inf = not math.isfinite(c)
    for t in range(8, n):
        yhat = ys[t - 1] + ys[t - 7] - ys[t - 8] + theta * es[t - 1] + Theta * es[t - 7] + tT * es[t - 8]
        et = y[t] - yhat
        if inf:
            ec = et
        else:
            lim = c * sig[t]
            ec = lim if et > lim else (-lim if et < -lim else et)
        e.append(et)
        es.append(ec)
        ys.append(yhat + ec)
    fc = []
    for k in range(n_future):
        t = n + k
        yhat = ys[t - 1] + ys[t - 7] - ys[t - 8] + theta * es[t - 1] + Theta * es[t - 7] + tT * es[t - 8]
        ys.append(yhat)
        es.append(0.0)
        fc.append(yhat)
    return np.asarray(e), np.asarray(ys[:n]), np.asarray(fc)


def _airline_objective(params, y, sig, c):
    theta, Theta = params
    e, _, _ = _airline_pass(y, theta, Theta, sig, c)
    x = e[BURN:] / sig[BURN:]
    return float(huber_rho(x, c).sum())


def _fit_airline(y, sig, c, start=None):
    bounds = [(-0.995, 0.5), (-0.995, 0.5)]
    starts = [start] if start is not None else []
    starts += [(-0.7, -0.7), (-0.95, -0.6)]
    best = None
    for s0 in starts:
        try:
            r = optimize.minimize(_airline_objective, np.asarray(s0, float), args=(y, sig, c), method="L-BFGS-B",
                                  bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            continue
    return tuple(best.x) if best is not None else (-0.7, -0.7)


def _regime_scales(e, wed, robust=True, window=SCALE_WINDOW):
    """Per-regime scale of the one-step errors over the last `window` days (after burn-in)."""
    n = len(e)
    ok = np.arange(n) >= max(BURN, n - window)
    sig = np.empty(n)
    out = {}
    for name, mask in (("wed", wed), ("work", ~wed)):
        m = ok & mask
        if m.sum() < 8:                                   # short history: use everything after burn-in
            m = (np.arange(n) >= BURN) & mask
        vals = e[m]
        s = mad_scale(vals) if robust else float(np.sqrt(np.mean(vals ** 2)))
        if not np.isfinite(s) or s <= 1e-6:
            s = float(np.std(e[BURN:])) or 0.1
        sig[mask] = s
        out[name] = s
    return sig, out


def airline_css_base(y: pd.Series, horizon: int, mode: str = "huber", c_fixed: float | None = None) -> Forecast:
    """mode: 'gauss' (homoskedastic CSS), 'wls' (regime-scaled Gaussian), 'huber' (regime-scaled robust filter)."""
    idx = future_index(y, horizon)
    v = y.to_numpy(dtype=float)
    wed = _is_wed(y.index)
    ones = np.ones(len(v))
    theta, Theta = _fit_airline(v, ones, np.inf)
    info = {"gauss_theta": theta, "gauss_Theta": Theta}
    if mode == "gauss":
        _, _, fc = _airline_pass(v, theta, Theta, ones, np.inf, horizon)
        return Forecast(pd.Series(fc, index=idx), info={**info, "theta": theta, "Theta": Theta})
    e, _, _ = _airline_pass(v, theta, Theta, ones, np.inf)
    if mode == "wls":
        for _ in range(2):
            sig, scales = _regime_scales(e, wed, robust=False, window=len(v))
            theta, Theta = _fit_airline(v, sig, np.inf, start=(theta, Theta))
            e, _, _ = _airline_pass(v, theta, Theta, sig, np.inf)
        _, _, fc = _airline_pass(v, theta, Theta, sig, np.inf, horizon)
        return Forecast(pd.Series(fc, index=idx), info={**info, "theta": theta, "Theta": Theta, "scales": scales})
    # huber
    sig, scales = _regime_scales(e, wed, robust=True)
    nu = fit_t_dof(e[BURN:] / sig[BURN:])
    c = optimal_huber_c(nu) if c_fixed is None else c_fixed
    for _ in range(2):
        theta, Theta = _fit_airline(v, sig, c, start=(theta, Theta))
        e, _, _ = _airline_pass(v, theta, Theta, sig, c)
        sig, scales = _regime_scales(e, wed, robust=True)
    _, ys, fc = _airline_pass(v, theta, Theta, sig, c, horizon)
    clipped = int((np.abs(e[BURN:]) > c * sig[BURN:]).sum())
    return Forecast(pd.Series(fc, index=idx), info={**info, "theta": theta, "Theta": Theta, "scales": scales,
                                                    "nu": nu, "c": c, "n_clipped": clipped})


def airline_gauss_base(hist, horizon):
    return airline_css_base(train_log(hist, adjusted=True), horizon, "gauss")


def airline_wls_base(hist, horizon):
    return airline_css_base(train_log(hist, adjusted=True), horizon, "wls")


def airline_huber_base(hist, horizon):
    return airline_css_base(train_log(hist, adjusted=True), horizon, "huber")


# ======================================================================= (4) outlier-cleaned incumbent

def airline_clean(hist, horizon, z_cut: float = 3.5, passes: int = 3, min_index: int = 14):
    """Incumbent SARIMAX (calendar regressors, airline errors) refitted with causally flagged training
    outliers set to missing. A day is flagged when its one-step standardised innovation has a modified z
    (median/MAD within its regime: Wednesday or working day) above `z_cut`. Calendar days are never flagged
    (their regressors explain them). Missing days are skipped by the Kalman filter, which is the
    additive-outlier (AO) intervention of Chen and Liu (1993) with one dummy per flagged day."""
    y = train_log(hist)
    idx = future_index(y, horizon)
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    X = exog[cols] if cols else None
    cal = calendar_flag(y.index)
    wed = _is_wed(y.index)
    n = len(y)
    early = np.arange(n) < min_index
    yy = y.copy()
    flagged = np.zeros(n, dtype=bool)
    fit = None
    for p in range(passes + 1):
        fit = SARIMAX(yy, exog=X, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        if p == passes:
            break
        z = np.asarray(fit.filter_results.standardized_forecasts_error[0], dtype=float)
        new = np.zeros(n, dtype=bool)
        for mask in (wed, ~wed):
            m = mask & ~early & ~flagged & np.isfinite(z)
            if m.sum() < 8:
                continue
            med = np.median(z[m])
            s = mad_scale(z[m])
            if not np.isfinite(s) or s <= 0:
                continue
            with np.errstate(invalid="ignore"):
                new |= mask & (np.abs(z - med) / s > z_cut)
        new &= ~cal & ~flagged & ~early & np.isfinite(z)
        if not new.any():
            break
        flagged |= new
        yy = y.where(~flagged)
    fc = fit.get_forecast(horizon, exog=calendar_features(idx)[cols] if cols else None)
    return Forecast(fc.predicted_mean.set_axis(idx),
                    info={"flagged": list(y.index[flagged]), "theta": float(fit.params["ma.L1"]),
                          "Theta": float(fit.params["ma.S.L7"])})


def airline_filter_clean(hist, horizon, iters: int = 3, c_fixed: float | None = None, regime: bool = True):
    """Exact-ML incumbent wrapped in an iterated robust filter-cleaner (Bruce and Martin style).

    Iterate: (i) fit the incumbent SARIMAX (calendar regressors, airline errors, exact Gaussian ML) to the
    current cleaned series y*; (ii) run the Huber-filtered airline recursion with those theta/Theta on the
    regression residual u = y - X beta, clipping each one-step error at c* sigma_r (regime scale, c* from the
    fitted t_nu), which yields a cleaned u*; (iii) y* = u* + X beta. Calendar days and the start-up days are
    never clipped. The final SARIMAX on y* gives the forecast. With the Gaussian psi this is the incumbent."""
    y = train_log(hist)
    idx = future_index(y, horizon)
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    X = exog[cols] if cols else None
    cal = calendar_flag(y.index)
    wed = _is_wed(y.index) if regime else np.zeros(len(y), dtype=bool)
    n = len(y)
    ones = np.ones(n)
    ystar = y.copy()
    info = {}
    for it in range(iters):
        fit = SARIMAX(ystar, exog=X, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        theta, Theta = float(fit.params["ma.L1"]), float(fit.params["ma.S.L7"])
        xb = (X.to_numpy() @ fit.params[cols].to_numpy()) if cols else np.zeros(n)
        u = y.to_numpy() - xb
        e0, _, _ = _airline_pass(u, theta, Theta, ones, np.inf)
        sig, scales = _regime_scales(e0, wed, robust=True)
        nu = fit_t_dof(e0[BURN:] / sig[BURN:])
        c = optimal_huber_c(nu) if c_fixed is None else c_fixed
        sig_eff = sig.copy()
        sig_eff[cal] = np.inf
        sig_eff[:BURN] = np.inf
        e, ustar, _ = _airline_pass(u, theta, Theta, sig_eff, c)
        ystar = pd.Series(ustar + xb, index=y.index, name=y.name)
        if it == 0:
            info.update({"theta_gauss": theta, "Theta_gauss": Theta})
        info.update({"nu": nu, "c": c, "scales": scales,
                     "n_clipped": int((np.abs(e) > c * sig_eff).sum())})
    fit = SARIMAX(ystar, exog=X, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    fc = fit.get_forecast(horizon, exog=calendar_features(idx)[cols] if cols else None)
    info.update({"theta": float(fit.params["ma.L1"]), "Theta": float(fit.params["ma.S.L7"])})
    return Forecast(fc.predicted_mean.set_axis(idx), info=info)


# ======================================================================= (5-6) score-driven DCS models

_DCS_INIT_DAYS = 21
DCS_PARAM_NAMES = ("k_mu_work", "k_mu_wed", "k_slope", "phi", "k_g_work", "k_g_wed", "s_work", "s_wed", "drift0",
                   "shape")


def _dcs_unpack(p, score):
    """Unconstrained vector -> (gains, damping, regime scales, initial drift, shape). shape = nu (t),
    clip constant c (huber) or inf (gauss)."""
    k_mw = expit(p[0])
    k_md = 0.5 * expit(p[1])
    k_b = 0.1 * expit(p[2])
    phi = 0.8 + 0.2 * expit(p[3])
    k_gw = expit(p[4])
    k_gd = expit(p[5])
    s_w = math.exp(p[6])
    s_d = math.exp(p[7])
    b0 = 0.01 * p[8]
    if score == "t":
        shape = 2.01 + math.exp(p[9])
    elif score == "huber":
        shape = 0.3 + math.exp(p[9])
    else:
        shape = math.inf
    return k_mw, k_md, k_b, phi, k_gw, k_gd, s_w, s_d, b0, shape


def _huber_log_norm(c: float) -> float:
    """log of the normalising constant of Huber's least-favourable density f(x) = exp(-rho_c(x)) / K(c)."""
    return math.log(math.sqrt(2 * math.pi) * (2 * stats.norm.cdf(c) - 1) + 2.0 / c * math.exp(-0.5 * c * c))


def _dcs_init(y, wd):
    """OLS on the first 21 days: level, slope and sum-to-zero weekday effects. The level and weekday effects
    start the filter; the OLS slope is only the starting value of the ML drift parameter."""
    m = min(_DCS_INIT_DAYS, len(y))
    t = np.arange(m, dtype=float)
    D = np.zeros((m, 6))
    for i in range(m):
        j = wd[i]
        if j < 6:
            D[i, j] = 1.0
        else:
            D[i, :] = -1.0
    X = np.column_stack([np.ones(m), t, D])
    b, *_ = np.linalg.lstsq(X, y[:m], rcond=None)
    g = list(b[2:]) + [-float(np.sum(b[2:]))]
    return float(b[0]), float(b[1]), g


def _dcs_run(p, y, wd, isw, score, init, horizon=0):
    """Score-driven (DCS/GAS) filter on log revenue.

    v_t = y_t - mu_t - g_{j(t),t}, and the scaled score u_t is
      gauss: u = v;   t: u = v / (1 + v^2 / (nu s_r^2));   huber: u = s_r psi_c(v / s_r)
    (each is the location score of its density times a constant, so the Gaussian case is the linear
    innovations filter). Updates: mu_{t+1} = mu_t + b_t + k_mu,r u_t;  b_{t+1} = phi b_t + k_b u_t (working
    days only);  g_j += k_g,r u_t and every other weekday effect -= k_g,r u_t / 6 (sum-to-zero).
    The log-likelihood is summed from day 21 (the start-up days fixed the initial level and weekday effects)."""
    k_mw, k_md, k_b, phi, k_gw, k_gd, s_w, s_d, b0, shape = _dcs_unpack(p, score)
    mu, _, g0 = init
    b = b0
    g = list(g0)
    off = 0.0
    n = len(y)
    ll = 0.0
    n_ll = 0
    log_sw, log_sd = math.log(s_w), math.log(s_d)
    is_t, is_h = score == "t", score == "huber"
    for t in range(n):
        j = wd[t]
        v = y[t] - mu - (g[j] - off)
        if isw[t]:
            s, km, kg, kb, ls = s_d, k_md, k_gd, 0.0, log_sd
        else:
            s, km, kg, kb, ls = s_w, k_mw, k_gw, k_b, log_sw
        if is_t:
            r = v * v / (shape * s * s)
            u = v / (1.0 + r)
            lt = -ls - 0.5 * (shape + 1.0) * math.log1p(r)
        elif is_h:
            x = v / s
            if -shape <= x <= shape:
                u = v
                lt = -ls - 0.5 * x * x
            else:
                u = shape * s if x > 0 else -shape * s
                lt = -ls - (shape * abs(x) - 0.5 * shape * shape)
        else:
            u = v
            lt = -ls - 0.5 * (v / s) ** 2
        if t >= _DCS_INIT_DAYS:
            ll += lt
            n_ll += 1
        mu_next = mu + b + km * u
        b = phi * b + kb * u
        mu = mu_next
        step = kg * u
        off += step / 6.0
        g[j] += step * 7.0 / 6.0
    if is_t:
        ll += n_ll * (gammaln((shape + 1) / 2) - gammaln(shape / 2) - 0.5 * math.log(shape * math.pi))
    elif is_h:
        ll -= n_ll * _huber_log_norm(shape)
    else:
        ll += -0.5 * n_ll * math.log(2 * math.pi)
    if horizon == 0:
        return ll
    fc = []
    gg = [gi - off for gi in g]
    start_wd = (wd[-1] + 1) % 7
    for h in range(horizon):
        fc.append(mu + gg[(start_wd + h) % 7])
        mu = mu + b
        b = phi * b
    return ll, np.asarray(fc)


def long_difference_drift(y: pd.Series, method: str = "full", span: int = 28) -> float:
    """Long-run drift of log revenue per day from log weekly revenue L_t = log sum_{k<7} R_{t-k}
    (weekday-free by construction; one outlier day moves L_t by at most a seventh of its revenue).

    method="full" (registered): (L_T - L_s) / (T - s) over the whole training window, the maximum-likelihood
    drift of a random walk with drift (the sum of first differences telescopes), chosen because a drift error
    costs h times over at horizon h while one-step likelihood barely identifies it.
    method="median": median of overlapping `span`-day growth rates (drift ablation only; biased upwards when
    growth is left-skewed, as it was in 2026)."""
    weekly = np.log(np.exp(y).rolling(7).sum()).dropna()
    if len(weekly) < 2:
        return 0.0
    if method == "full":
        return float((weekly.iloc[-1] - weekly.iloc[0]) / (len(weekly) - 1))
    growth = ((weekly - weekly.shift(span)) / span).dropna()
    return float(np.median(growth)) if len(growth) else 0.0


robust_drift = long_difference_drift


def dcs_base_series(y: pd.Series, horizon: int, score: str = "t", shape: float | None = None,
                    start: np.ndarray | None = None, drift: float | None = None) -> Forecast:
    """Fit the DCS structural model by maximum likelihood (L-BFGS-B, two starts) and forecast.
    `shape` fixes nu (t) or the clip constant c (huber); `start` (a full unconstrained vector of an earlier
    fit) replaces the two default starts by one warm start; `drift` fixes a constant drift (slope gain 0,
    phi = 1) instead of estimating an initial drift and damping by one-step likelihood."""
    idx = future_index(y, horizon)
    v = y.to_numpy(dtype=float)
    wd = list(pd.DatetimeIndex(y.index).day_of_week)
    isw = [d == 2 for d in wd]
    init = _dcs_init(v, wd)
    resid0 = np.diff(v, 7)
    wedm = np.asarray(isw[7:])
    s_w0 = max(mad_scale(resid0[~wedm]) * 0.7, 0.05)
    s_d0 = max(mad_scale(resid0[wedm]) * 0.7, 0.1)
    logit = lambda q: math.log(q / (1 - q))
    if shape is not None:
        shape0 = math.log(shape - 2.01) if score == "t" else math.log(shape - 0.3)
    else:
        shape0 = {"t": math.log(4.0 - 2.01), "huber": math.log(1.5 - 0.3), "gauss": 0.0}[score]
    p0 = np.array([logit(0.15), logit(0.02 / 0.5), logit(0.003 / 0.1), logit((0.95 - 0.8) / 0.2),
                   logit(0.10), logit(0.20), math.log(s_w0), math.log(s_d0),
                   float(np.clip(100 * init[1], -2.9, 2.9)), shape0])
    fixed = {}
    if score == "gauss" or shape is not None:
        fixed[9] = shape0
    if drift is not None:
        fixed.update({2: -np.inf, 3: np.inf, 8: 100.0 * drift})
    free_idx = [i for i in range(10) if i not in fixed]
    all_bounds = [(-8, 8)] * 6 + [(-6, 1), (-6, 2), (-3, 3), (-4, 4)]
    bounds = [all_bounds[i] for i in free_idx]

    def full_of(q):
        f = np.empty(10)
        f[free_idx] = q
        for i, val in fixed.items():
            f[i] = val
        return f

    def nll(q):
        return -_dcs_run(full_of(q), v, wd, isw, score, init)

    lo, hi = [b[0] for b in bounds], [b[1] for b in bounds]
    if start is not None:
        starts = (np.clip(np.asarray(start, float)[free_idx], lo, hi),)
    else:
        bump = np.r_[1.0, 0, 0, 1.0, 0.5, 0.5, 0, 0, 0, 0]
        starts = (p0[free_idx], (p0 + bump)[free_idx])
    best = None
    for s0 in starts:
        try:
            with np.errstate(all="ignore"):
                r = optimize.minimize(nll, s0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            continue
    full = full_of(best.x if best is not None else p0[free_idx])
    _, fc = _dcs_run(full, v, wd, isw, score, init, horizon)
    info = dict(zip(DCS_PARAM_NAMES, _dcs_unpack(full, score)))
    info["loglik"] = -float(best.fun) if best is not None else float("nan")
    info["q"] = np.asarray(full, dtype=float)
    return Forecast(pd.Series(fc, index=idx), info=info)


def dcs_t_base(hist, horizon):
    y = train_log(hist, adjusted=True)
    return dcs_base_series(y, horizon, "t", drift=robust_drift(y))


def dcs_gauss_base(hist, horizon):
    y = train_log(hist, adjusted=True)
    return dcs_base_series(y, horizon, "gauss", drift=robust_drift(y))


def dcs_huber_base(hist, horizon):
    """Huber-score DCS with the clip constant fixed at the derived optimum c* = argmin_c V(c) for the
    Student-t whose nu is estimated by the DCS-t fit at the same origin (bounded, monotone influence)."""
    y = train_log(hist, adjusted=True)
    b = robust_drift(y)
    fit_t = dcs_base_series(y, horizon, "t", drift=b)
    nu = float(fit_t.info["shape"])
    c = optimal_huber_c(nu)
    out = dcs_base_series(y, horizon, "huber", shape=c, start=fit_t.info["q"], drift=b)
    out.info.update({"nu_from_t": nu, "c_star": c})
    return out


def _dcs_states(p, y, wd, isw, score, init):
    """Run the filter and return the one-step predicted states before each update: M[t] = mu_t and
    G[t, j] = g_{j,t} (sum-to-zero offset applied). With a constant drift b (slope gain 0, phi = 1) the h-step
    forecast made after observing y_s is M[s+1] + (h - 1) b + G[s+1, j(s+h)]."""
    k_mw, k_md, k_b, phi, k_gw, k_gd, s_w, s_d, b0, shape = _dcs_unpack(p, score)
    mu, _, g0 = init
    b = b0
    g = list(g0)
    off = 0.0
    n = len(y)
    M = np.empty(n)
    G = np.empty((n, 7))
    is_t = score == "t"
    for t in range(n):
        j = wd[t]
        M[t] = mu
        G[t] = [gi - off for gi in g]
        v = y[t] - mu - (g[j] - off)
        if isw[t]:
            s, km, kg, kb = s_d, k_md, k_gd, 0.0
        else:
            s, km, kg, kb = s_w, k_mw, k_gw, k_b
        u = v / (1.0 + v * v / (shape * s * s)) if is_t else v
        mu_next = mu + b + km * u
        b = phi * b + kb * u
        mu = mu_next
        step = kg * u
        off += step / 6.0
        g[j] += step * 7.0 / 6.0
    return M, G


def dcs_multi_horizon_series(y: pd.Series, horizon: int, first_origin: int = 28) -> Forecast:
    """Invented (S4): multi-horizon gains for the regime-scaled DCS-t.

    Stage 1 is the DCS-t maximum-likelihood fit with the long-difference drift (nu, regime scales and
    Wednesday gains come from it). Stage 2 re-chooses the two working-day gains (level k_mu,work and weekday
    k_g,work) to minimise the in-sample mean absolute error in pounds over every origin s and horizon
    h = 1..43 of the training series, which is the evaluation loss itself, instead of the one-step likelihood.
    The robust t score still filters every observation; only the speed of the working-day channels changes."""
    idx = future_index(y, horizon)
    v = y.to_numpy(dtype=float)
    wd = list(pd.DatetimeIndex(y.index).day_of_week)
    wda = np.asarray(wd)
    isw = [d == 2 for d in wd]
    init = _dcs_init(v, wd)
    b = robust_drift(y)
    fit = dcs_base_series(y, horizon, "t", drift=b)
    q = np.asarray(fit.info["q"], dtype=float).copy()
    n = len(v)
    S, H = [], []
    for s in range(first_origin, n - 1):
        hmax = min(horizon, n - 1 - s)
        S.append(np.full(hmax, s))
        H.append(np.arange(1, hmax + 1))
    S, H = np.concatenate(S), np.concatenate(H)
    target = np.exp(v[S + H])
    wd_target = wda[S + H]

    def loss(x):
        qq = q.copy()
        qq[0], qq[4] = np.clip(x, -8, 8)
        M, G = _dcs_states(qq, v, wd, isw, "t", init)
        F = M[S + 1] + (H - 1) * b + G[S + 1, wd_target]
        return float(np.mean(np.abs(target - np.exp(F))))

    x0 = np.array([q[0], q[4]])
    res = optimize.minimize(loss, x0, method="Nelder-Mead",
                            options={"xatol": 0.02, "fatol": 0.05, "maxiter": 300, "initial_simplex":
                                     np.array([x0, x0 + [0.7, 0.0], x0 + [0.0, 0.7]])})
    qq = q.copy()
    qq[0], qq[4] = np.clip(res.x, -8, 8)
    _, fc = _dcs_run(qq, v, wd, isw, "t", init, horizon)
    info = dict(zip(DCS_PARAM_NAMES, _dcs_unpack(qq, "t")))
    info.update({"k_mu_work_ml": float(expit(q[0])), "k_g_work_ml": float(expit(q[4])),
                 "insample_mae_ml": loss(x0), "insample_mae_mh": float(res.fun)})
    return Forecast(pd.Series(fc, index=idx), info=info)


def dcs_t_mh_base(hist, horizon):
    return dcs_multi_horizon_series(train_log(hist, adjusted=True), horizon)


def dcs_t_mldrift_base(hist, horizon):
    """Ablation (v2): initial drift and damping estimated by one-step likelihood. Not registered."""
    return dcs_base_series(train_log(hist, adjusted=True), horizon, "t")


# =========================================================== (7) discounted LAD (robust Brown smoothing)

LAD_GRID = tuple((lam, phi) for lam in (0.97, 0.98, 0.99) for phi in (None, 0.98))


def _lad_design(dates: pd.DatetimeIndex, t_rel: np.ndarray, slope: bool) -> np.ndarray:
    wd = np.asarray(dates.day_of_week)
    D = np.zeros((len(wd), 6))
    for j in range(6):
        D[:, j] = (wd == j).astype(float)
    D[wd == 6, :] = -1.0
    cols = [np.ones(len(wd))] + ([t_rel.astype(float)] if slope else []) + [D]
    return np.column_stack(cols)


def _weighted_lad(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """argmin_b sum_t w_t |y_t - x_t b| as a linear programme (HiGHS)."""
    n, p = X.shape
    c = np.concatenate([np.zeros(p), w, w])
    A = sparse.hstack([sparse.csr_matrix(X), sparse.identity(n, format="csr"), -sparse.identity(n, format="csr")])
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    res = optimize.linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    if res.status != 0:
        b, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        return b
    return res.x[:p]


def _lad_forecast(y: pd.Series, horizon: int, lam: float, phi: float | None) -> np.ndarray:
    n = len(y)
    t_rel = np.arange(n) - (n - 1)
    slope = phi is not None
    X = _lad_design(pd.DatetimeIndex(y.index), t_rel, slope)
    w = lam ** ((n - 1) - np.arange(n))                  # discount weights lambda^(T - t)
    b = _weighted_lad(X, y.to_numpy(dtype=float), w)
    idx = future_index(y, horizon)
    hh = np.arange(1, horizon + 1)
    Xf = _lad_design(idx, hh, slope)
    if slope:
        Xf[:, 1] = np.cumsum(phi ** hh)                   # damped slope: sum_{k=1}^h phi^k
    return Xf @ b


def lad_dls_series(y: pd.Series, horizon: int, inner_origins: int = 8) -> Forecast:
    """Choose (discount, damping) by an inner rolling-origin backtest on the last `inner_origins` weeks of the
    training series itself (causal: nothing after the origin), scoring daily absolute error in pounds."""
    n = len(y)
    scores = {}
    for cfg in LAD_GRID:
        errs = []
        for k in range(1, inner_origins + 1):
            cut = n - 7 * k
            if cut < 70:
                break
            hh = min(horizon, 7 * k)
            f = _lad_forecast(y.iloc[:cut], hh, *cfg)
            a = y.iloc[cut:cut + hh].to_numpy()
            errs.append(np.abs(np.exp(a) - np.exp(f)))
        scores[cfg] = float(np.mean(np.concatenate(errs))) if errs else np.inf
    cfg = min(scores, key=scores.get) if np.isfinite(min(scores.values())) else (0.98, 0.98)
    idx = future_index(y, horizon)
    return Forecast(pd.Series(_lad_forecast(y, horizon, *cfg), index=idx), info={"config": cfg, "scores": scores})


def lad_dls_base(hist, horizon):
    return lad_dls_series(train_log(hist, adjusted=True), horizon)


# ============================================================== (8) direct gradient boosting (HGB, LAD)

def _hgb_frame(a: np.ndarray, wd: np.ndarray):
    """Origin-level causal features for every possible origin s (row s uses a[:s+1] only)."""
    n = len(a)
    nonwed = wd != 2
    anchor = np.full((n, 7), np.nan)
    last = np.full((n, 7), np.nan)
    for j in range(7):
        pos = np.flatnonzero(wd == j)
        vals = a[pos]
        med4 = pd.Series(vals).rolling(4, min_periods=2).median().to_numpy()
        k = np.searchsorted(pos, np.arange(n), side="right") - 1       # last position of weekday j <= s
        ok = k >= 0
        anchor[ok, j] = med4[k[ok]]
        last[ok, j] = vals[k[ok]]
    s_nw = pd.Series(np.where(nonwed, a, np.nan))
    m7 = s_nw.rolling(7, min_periods=5).mean().to_numpy()
    m28 = s_nw.rolling(28, min_periods=20).mean().to_numpy()
    g7 = m7 - np.r_[np.full(7, np.nan), m7[:-7]]
    g28 = m28 - np.r_[np.full(28, np.nan), m28[:-28]]
    work_anchor = np.nanmean(np.delete(anchor, 2, axis=1), axis=1)
    mom = m7 - work_anchor
    wed_rel = last[:, 2] - m7
    return anchor, last, g7, g28, mom, wed_rel


def _hgb_rows(s_arr, h_arr, wd, feats):
    anchor, last, g7, g28, mom, wed_rel = feats
    j = (wd[s_arr] + h_arr) % 7
    X = np.column_stack([h_arr, j, wd[s_arr], g7[s_arr], g28[s_arr], mom[s_arr], wed_rel[s_arr],
                         last[s_arr, j] - anchor[s_arr, j]])
    return X, anchor[s_arr, j]


def hgb_direct_series(y: pd.Series, horizon: int, min_origin: int = 27) -> Forecast:
    from sklearn.ensemble import HistGradientBoostingRegressor

    a = y.to_numpy(dtype=float)
    wd = np.asarray(pd.DatetimeIndex(y.index).day_of_week)
    n = len(a)
    feats = _hgb_frame(a, wd)
    S, H = [], []
    for s in range(min_origin, n - 1):
        hmax = min(horizon, n - 1 - s)
        S.append(np.full(hmax, s))
        H.append(np.arange(1, hmax + 1))
    S, H = np.concatenate(S), np.concatenate(H)
    X, anc = _hgb_rows(S, H, wd, feats)
    target = a[S + H] - anc
    ok = np.isfinite(target)
    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=250, max_depth=4,
                                          max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                          categorical_features=[1, 2], early_stopping=False, random_state=0)
    model.fit(X[ok], target[ok])
    hh = np.arange(1, horizon + 1)
    Xf, ancf = _hgb_rows(np.full(horizon, n - 1), hh, wd, feats)
    idx = future_index(y, horizon)
    return Forecast(pd.Series(ancf + model.predict(Xf), index=idx), info={"n_rows": int(ok.sum())})


def hgb_direct_base(hist, horizon):
    return hgb_direct_series(train_log(hist, adjusted=True), horizon)


# ============================================================================= registry and exports

BASES = {
    "robust_airline_gauss": airline_gauss_base,
    "robust_airline_wls": airline_wls_base,
    "robust_airline_huber": airline_huber_base,
    "robust_dcs_t": dcs_t_base,
    "robust_dcs_gauss": dcs_gauss_base,
    "robust_dcs_huber": dcs_huber_base,
    "robust_dcs_t_mh": dcs_t_mh_base,
    "robust_lad_dls": lad_dls_base,
    "robust_hgb_direct": hgb_direct_base,
}

_DESCRIPTIONS = {
    "robust_airline_gauss": ("airline", "H4 control: CSS airline (Gaussian, homoskedastic) on the calendar-adjusted "
                                        "log series + incumbent overlay"),
    "robust_airline_wls": ("airline", "H4 control 2: CSS airline with regime-specific (Wednesday/working) scales, "
                                      "Gaussian, + incumbent overlay"),
    "robust_airline_huber": ("airline-robust", "Invented: regime-scaled Huber-filtered airline, Huber M-estimates, "
                                               "clip constant c* = argmin E psi^2/(E psi')^2 under fitted t_nu, "
                                               "+ incumbent overlay"),
    "robust_dcs_t": ("score-driven", "DCS/GAS Student-t local level + damped slope + weekday effects, "
                                     "regime-specific gains and scales, ML + incumbent overlay"),
    "robust_dcs_gauss": ("score-driven", "H4 control for DCS-t: identical structure with Gaussian score "
                                         "(nu = inf) + incumbent overlay"),
    "robust_dcs_huber": ("score-driven", "DCS with Huber score (least-favourable density), clip fixed at derived c*(nu) with nu from the DCS-t fit: bounded, monotone influence, same structure + overlay"),
    "robust_dcs_t_mh": ("score-driven", "Invented: DCS-t whose working-day level and weekday gains are re-chosen to minimise in-sample 1-43-day absolute error in pounds (multi-horizon gains), t score and ML scales kept, + overlay"),
    "robust_lad_dls": ("quantile-regression", "Discounted LAD regression (level + damped slope + weekday), "
                                              "discount picked by inner causal backtest + incumbent overlay"),
    "robust_hgb_direct": ("machine-learning", "Direct multi-horizon HistGradientBoosting (absolute-error loss) on "
                                              "log revenue minus same-weekday median anchor + incumbent overlay"),
}

CANDIDATE_FNS = {}
for _name, _base in BASES.items():
    _fam, _desc = _DESCRIPTIONS[_name]
    _fn = with_overlay(_base, overlay_incumbent)
    _fn.__name__ = _name
    register(_name, stream=STREAM, family=_fam, holiday_capable=True, description=_desc)(_fn)
    CANDIDATE_FNS[_name] = _fn

register("robust_airline_clean", stream=STREAM, family="airline-robust", holiday_capable=True,
         description="Incumbent SARIMAX refitted with causally flagged outliers (regime modified z > 3.5 on "
                     "one-step innovations) treated as missing (Kalman AO), up to 3 passes")(airline_clean)
CANDIDATE_FNS["robust_airline_clean"] = airline_clean

register("robust_airline_filtclean", stream=STREAM, family="airline-robust", holiday_capable=True,
         description="Incumbent SARIMAX (exact ML, calendar regressors) inside an iterated regime-scaled Huber "
                     "filter-cleaner with derived c*: the robust twin of the incumbent")(airline_filter_clean)
CANDIDATE_FNS["robust_airline_filtclean"] = airline_filter_clean

OVERLAYS: dict = {}
