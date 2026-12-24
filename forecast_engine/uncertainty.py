"""Stream S6: model-agnostic interval calibration for daily forecasts and for window totals.

Every calibrator takes a backtest error frame (``protocol.backtest`` / ``load_backtests`` rows of ONE model) and
returns log-scale interval offsets that are added to any point forecast. Nothing here refits a forecasting
model, so the same calibrator serves the incumbent, a combination or any later engine.

API
---
Daily intervals::

    cal = make_calibrator("struct_conformal").fit(errors_past, now=origin, series=revenue)
    out = cal.predict(forecast_frame)            # adds lo_log, mid_log, hi_log, lower, upper (pounds)

Window totals::

    tot = make_totals("fw_struct_pooled").fit(errors_past, now=origin)
    windows = tot.predict(forecast_frame)        # one row per window of config.TOTAL_WINDOWS

* ``errors_past``: rows with columns origin, date, h, point_log, actual (or log_error). Causality is enforced
  inside ``fit``: rows whose TARGET date is after ``now`` are dropped, so a calibrator fitted at origin o uses
  only errors that had matured by o.
* ``forecast_frame``: rows with origin, date, h, point_log for the days to be given intervals; optional column
  ``overlay_sd`` (log-scale SD of a calendar overlay), which widens festive days (section (g) of the notes).
* ``series`` (optional): revenue in pounds indexed by date; only the scale-normalised score model uses it,
  and it is cut at ``now`` inside ``fit``.

Evaluation (honest, causal) is ``run_daily_stream`` (one sequential replay over a model's early+tune stream,
which records the interval each origin would have received) and ``run_totals_stream``.

Methods (see research_notes/Forecasting engine/streams/S6-intervals-and-totals.md for derivations)
---------------------------------------------------------------------------------------------------
score models  raw (Part I), raw_centred, series_scale, error_scale, struct (invented: Harvey log-|e| scale
              model with weekday x horizon structure, pooled standardised scores per regime), dep_struct
              (invented: location a_r + b_r * departure of the point from its weekday's 4-week norm, LAD per
              regime). center="zero" centres the scores with the past median but does not carry it forward.
quantiles     empirical (Part I linear quantiles) or conformal (finite-sample order statistic, optional
              exponential age weights = non-exchangeable conformal of Barber et al. 2023)
online layer  none, aci (Gibbs & Candes 2021, per tail, delayed feedback), qt (online quantile tracking =
              conformal P control, Angelopoulos et al. 2023)
other         quantile regression of log errors on regime, log h and recent volatility
totals        empirical log ratios (Part I), path bootstrap, Fenton-Wilkinson with diagonal / Ledoit-Wolf /
              structured covariance, and the invented pooled studentised calibration of the structured FW
              (optionally with the departure location and zero centre)
festive       widen_for_overlay (root-sum-square), convolved_bounds (exact), total_overlay_sd (Cauchy-Schwarz)
assembly      evaluate_calibrators, select_by_rule (plan step 6), forecast_intervals (deployment, daily + totals)

S6 defaults: RECOMMENDED_DAILY = "dep_struct_zc", RECOMMENDED_TOTALS = "fw_struct_pooled_dep_zc"; the
assembly should still run evaluate_calibrators + select_by_rule on the engine's own error stream.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .protocol import band_of

ALPHA = 1 - C.INTERVAL_LEVEL
WORK, REST = "working day", "Wednesday (rest day)"
DAY = pd.Timedelta(days=1)
# Cold-start bounds (log scale), used only when no matured error exists for a regime at all.
PRIOR = {WORK: (-0.30, 0.0, 0.30), REST: (-1.20, 0.0, 1.20)}
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


# =============================================================================================== helpers

def standardise(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the columns every calibrator needs (h, regime, band, weekday, log_error when actual is known)."""
    f = frame.copy()
    f["date"] = pd.to_datetime(f["date"])
    f["origin"] = pd.to_datetime(f["origin"])
    if "h" not in f:
        f["h"] = (f["date"] - f["origin"]).dt.days
    dates = pd.DatetimeIndex(f["date"])
    if "regime" not in f:
        f["regime"] = np.where(dates.day_of_week == 2, REST, WORK)
    if "band" not in f:
        f["band"] = [band_of(int(h)) for h in f["h"]]
    if "weekday" not in f:
        f["weekday"] = np.array(WEEKDAYS)[dates.day_of_week]
    if "log_error" not in f and "actual" in f:
        f["log_error"] = np.log(f["actual"]) - f["point_log"]
    return f


def conformal_tail(scores: np.ndarray, a: float, side: str, weights: np.ndarray | None = None) -> float:
    """Split-conformal bound for one tail at miss level `a` (finite-sample corrected).

    upper: the ceil((n+1)(1-a))-th order statistic (weighted analogue with the test point carrying weight 1
    at +infinity, Barber et al. 2023); lower: the mirror image. When the required order statistic does not
    exist (a < 1/(n+1)), the extreme score is returned (a cap; the exact method would return infinity)."""
    s = np.asarray(scores, dtype=float)
    if side == "lower":
        return -conformal_tail(-s, a, "upper", weights)
    n = len(s)
    a = float(np.clip(a, 0.0, 1.0))
    order = np.argsort(s)
    s = s[order]
    if weights is None:
        k = int(np.ceil((n + 1) * (1 - a)))
        return float(s[min(max(k, 1), n) - 1])
    w = np.asarray(weights, dtype=float)[order]
    cum = np.cumsum(w) / (w.sum() + 1.0)
    idx = int(np.searchsorted(cum, 1 - a - 1e-12))
    return float(s[min(idx, n - 1)])


def empirical_tail(scores: np.ndarray, a: float, side: str, weights: np.ndarray | None = None) -> float:
    """Plain empirical quantile (linear interpolation, as pandas/Part I); weighted by mid-point interpolation."""
    s = np.asarray(scores, dtype=float)
    q = a if side == "lower" else 1 - a
    if weights is None:
        return float(np.quantile(s, q))
    order = np.argsort(s)
    s, w = s[order], np.asarray(weights, dtype=float)[order]
    p = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, p, s))


def robust_scale(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


# =========================================================================================== score models
# A score model turns log errors into exchangeable-ish scores z = (e - loc) / scale and says over which
# columns the standardised scores are pooled. It is refitted, causally, at every issue time.

class RawScore:
    """Part I: z = e (no standardisation); scores pooled within regime x horizon band."""
    name = "raw"
    group_cols = ("regime", "band")

    def fit(self, base: pd.DataFrame, now: pd.Timestamp, series: pd.Series | None):
        return self

    def loc_scale(self, rows: pd.DataFrame):
        n = len(rows)
        return np.zeros(n), np.ones(n)

    def issue_shift(self, rows: pd.DataFrame):
        return np.zeros(len(rows))


class RawCentred(RawScore):
    """Part I cells with zero centre: scores e - median(cell) are used for the quantiles, and the interval is
    issued around the point (the cell's past median bias is not carried forward)."""
    name = "raw_centred"

    def fit(self, base, now, series):
        self.med = base.groupby(["regime", "band"])["log_error"].median().to_dict()
        return self

    def loc_scale(self, rows):
        loc = np.array([self.med.get(k, 0.0) for k in zip(rows["regime"], rows["band"])], dtype=float)
        return loc, np.ones(len(rows))

    def issue_shift(self, rows):
        return self.loc_scale(rows)[0]


class SeriesScale(RawScore):
    """(d) Scale-normalised scores: z = e / sigma(origin, regime), where sigma is a causal robust scale
    (1.4826 MAD) of the seasonal log difference log R_t - log R_{t-7} over the last 24 same-regime working
    days (28 calendar days) or the last 8 Wednesdays, up to the row's origin."""
    name = "series_scale"

    def __init__(self, work_days: int = 28, rest_weeks: int = 8):
        self.work_days, self.rest_weeks = work_days, rest_weeks
        self._cache = {}

    def fit(self, base, now, series):
        if series is None:
            # reconstruct the revenue series from the matured rows (one value per target date)
            series = base.drop_duplicates("date").set_index("date")["actual"].sort_index()
        self.dl = np.log(series.astype(float)).diff(7).dropna()
        self.dl = self.dl[self.dl.index <= now]
        self._cache = {}
        return self

    def sigma(self, origin: pd.Timestamp, regime: str) -> float:
        key = (origin, regime)
        if key not in self._cache:
            d = self.dl[self.dl.index <= origin]
            if regime == REST:
                d = d[d.index.day_of_week == 2].iloc[-self.rest_weeks:]
            else:
                d = d[(d.index.day_of_week != 2) & (d.index > origin - self.work_days * DAY)]
            s = robust_scale(d.to_numpy())
            self._cache[key] = s if np.isfinite(s) and s > 1e-3 else np.nan
        return self._cache[key]

    def loc_scale(self, rows):
        sig = np.array([self.sigma(o, r) for o, r in zip(rows["origin"], rows["regime"])], dtype=float)
        fallback = np.nanmedian(sig) if np.isfinite(sig).any() else 1.0
        sig = np.where(np.isfinite(sig), sig, fallback)
        return np.zeros(len(rows)), sig


class ErrorScale(SeriesScale):
    """(d') Scale from recent model errors: robust scale of the log errors (all horizons) of the same regime
    whose target fell in the 28 days up to the row's origin."""
    name = "error_scale"

    def fit(self, base, now, series):
        self.base = base[["date", "regime", "log_error"]]
        self._cache = {}
        return self

    def sigma(self, origin, regime):
        key = (origin, regime)
        if key not in self._cache:
            b = self.base
            part = b[(b["regime"] == regime) & (b["date"] <= origin) & (b["date"] > origin - 28 * DAY)]
            s = robust_scale(part["log_error"].to_numpy()) if len(part) >= 6 else np.nan
            self._cache[key] = s if np.isfinite(s) and s > 1e-3 else np.nan
        return self._cache[key]


class StructScale(RawScore):
    """Invented (S6): structured heteroscedastic score model.

    Location: the regime median m_r of past log errors. Scale: Harvey's (1976) multiplicative
    heteroscedasticity model fitted by least squares on log absolute deviations,

        log(|e_i - m_r| + delta) = sum_d gamma_d 1{weekday_i = d} + beta_r log h_i + error,

    so that sigma_i = exp(fitted value) carries a weekday effect (seven levels, the rest-day Wednesday among
    them) and a regime-specific horizon growth. The scores z_i = (e_i - m_r) / sigma_i are pooled over ALL
    horizons and weekdays of a regime, so each regime's quantiles rest on every past error of that regime
    instead of one regime x band cell. The unknown constant E log|Z| cancels, because the bounds are
    quantiles of the same standardised scores."""
    name = "struct"
    group_cols = ("regime",)

    def __init__(self, delta: float = 0.01, min_rows: int = 40, center: str = "median"):
        self.delta, self.min_rows, self.center = delta, min_rows, center

    def _design(self, rows):
        wd = pd.Categorical(rows["weekday"], categories=WEEKDAYS)
        X = pd.get_dummies(wd).to_numpy(dtype=float)
        logh = np.log(rows["h"].to_numpy(dtype=float))
        rest = (rows["regime"] == REST).to_numpy()
        return np.column_stack([X, logh * ~rest, logh * rest])

    def fit(self, base, now, series):
        self.med = base.groupby("regime")["log_error"].median().to_dict()
        self.coef = None
        if len(base) >= self.min_rows:
            dev = np.abs(base["log_error"].to_numpy() - base["regime"].map(self.med).to_numpy())
            X = self._design(base)
            keep = X[:, :7].sum(axis=0) > 0
            cols = np.r_[keep, np.ones(X.shape[1] - 7, dtype=bool)]
            coef, *_ = np.linalg.lstsq(X[:, cols], np.log(dev + self.delta), rcond=None)
            full = np.zeros(X.shape[1])
            full[cols] = coef
            # unseen weekdays get the mean weekday level
            if (~keep).any():
                full[:7][~keep] = full[:7][keep].mean()
            self.coef = full
        return self

    def loc_scale(self, rows):
        loc = rows["regime"].map(self.med).fillna(0.0).to_numpy(dtype=float)
        if self.coef is None:
            return loc, np.ones(len(rows))
        return loc, np.exp(self._design(rows) @ self.coef)

    def issue_shift(self, rows):
        """center="zero": scores are still centred at the past median when computed, but the issued interval
        is not shifted by it (the past median bias is not carried forward). Returns the shift to subtract."""
        if self.center != "zero":
            return np.zeros(len(rows))
        return rows["regime"].map(self.med).fillna(0.0).to_numpy(dtype=float)


def departure(rows: pd.DataFrame, series: pd.Series | None, base: pd.DataFrame | None = None, k: int = 4) -> np.ndarray:
    """Departure of each point forecast from the recent norm of its own weekday, known at the row's origin:
    dep_i = point_log_i - median(log R over the last k same-weekday days up to origin_i).
    The series is cut at each row's origin, so the feature is causal. Without a series, the matured actuals
    of `base` are used. If `rows` carries an `overlay` column (log calendar effect), the departure is measured
    on the calendar-free part point_log - overlay: a known festive dip is not an over-extrapolation."""
    if series is None:
        series = base.drop_duplicates("date").set_index("date")["actual"].sort_index()
    ly = np.log(series.astype(float).where(series > 0)).dropna()
    by_dow = {d: ly[ly.index.day_of_week == d] for d in range(7)}
    cache = {}
    out = np.empty(len(rows))
    point = rows["point_log"].to_numpy(dtype=float)
    if "overlay" in rows:
        point = point - rows["overlay"].fillna(0.0).to_numpy(dtype=float)
    for i, (o, dt, p) in enumerate(zip(rows["origin"], rows["date"], point)):
        key = (o, dt.day_of_week)
        if key not in cache:
            s = by_dow[dt.day_of_week]
            s = s[s.index <= o].iloc[-k:]
            cache[key] = float(s.median()) if len(s) else np.nan
        out[i] = p - cache[key]
    return np.where(np.isfinite(out), out, 0.0)


class DepartureStruct(StructScale):
    """Invented (S6): departure-conditioned structured scores.

    Location mu_i = a_r + b_r dep_i, a least-absolute-deviation (median) regression per regime of past log
    errors on the forecast's departure from its weekday's 4-week norm (abduction: forecasts that jump away
    from the recent norm are partly reversed, so the error distribution is shifted against the jump).
    Scale: the Harvey model of StructScale fitted to |e - mu|, with |dep| as an extra regressor. Scores
    z = (e - mu)/sigma are pooled per regime."""
    name = "dep_struct"

    def __init__(self, delta: float = 0.01, min_rows: int = 40, k: int = 4, scale_dep: bool = True,
                 fixed_b: dict | None = None, center: str = "median"):
        super().__init__(delta, min_rows, center)
        self.k, self.scale_dep, self.fixed_b = k, scale_dep, fixed_b or {}

    def _design(self, rows):
        X = super()._design(rows)
        if self.scale_dep:
            X = np.column_stack([X, np.abs(rows["_dep"].to_numpy())])
        return X

    def _with_dep(self, rows):
        if "_dep" not in rows:
            rows = rows.assign(_dep=departure(rows, self.series, self.base, self.k))
        return rows

    def fit(self, base, now, series):
        self.series, self.base = series, base
        base = self._with_dep(base)
        self.ab = {}
        for r, g in base.groupby("regime"):
            a, b = float(g["log_error"].median()), 0.0
            if r in self.fixed_b:                 # e.g. b = -1: centre on the weekday norm, not on the point
                b = float(self.fixed_b[r])
                a = float((g["log_error"] - b * g["_dep"]).median())
            elif len(g) >= 30 and g["_dep"].std() > 1e-6:
                from statsmodels.regression.quantile_regression import QuantReg
                try:
                    fit = QuantReg(g["log_error"].to_numpy(), np.column_stack([np.ones(len(g)), g["_dep"]])).fit(q=0.5, max_iter=5000)
                    a, b = float(fit.params[0]), float(fit.params[1])
                except Exception:                                   # pragma: no cover
                    pass
            self.ab[r] = (a, b)
        mu = self._mu(base)
        self.med = {r: 0.0 for r in self.ab}
        resid = base.assign(log_error=base["log_error"] - mu)
        # StructScale.fit centres at the regime median of the residuals; keep that (close to 0)
        StructScale.fit(self, resid, now, series)
        self._resid_med = dict(self.med)
        return self

    def _mu(self, rows):
        ab = np.array([self.ab.get(r, (0.0, 0.0)) for r in rows["regime"]])
        return ab[:, 0] + ab[:, 1] * rows["_dep"].to_numpy()

    def loc_scale(self, rows):
        rows = self._with_dep(rows)
        loc0, scale = StructScale.loc_scale(self, rows)
        return self._mu(rows) + loc0, scale

    def issue_shift(self, rows):
        if self.center != "zero":
            return np.zeros(len(rows))
        rows = self._with_dep(rows)
        a = np.array([self.ab.get(r, (0.0, 0.0))[0] for r in rows["regime"]])
        return a + rows["regime"].map(self.med).fillna(0.0).to_numpy(dtype=float)


SCORE_MODELS = {"raw": RawScore, "raw_centred": RawCentred, "series_scale": SeriesScale, "error_scale": ErrorScale, "struct": StructScale,
                "dep_struct": DepartureStruct}


# ============================================================================================ calibrators

class Calibrator:
    """Daily interval calibrator = score model + quantile rule + optional online layer.

    quantile: "empirical" (linear quantiles, Part I) or "conformal" (finite-sample order statistics).
    halflife: age half-life in days of exponential weights on past scores (None = equal weights).
    online:   None, "aci" (adaptive conformal inference: per-tail miss levels a_lo, a_hi updated
              a <- a + gamma (alpha/2 - miss) when a target matures) or "qt" (online quantile tracking:
              per-tail bounds updated by gradient steps on the pinball loss, step lr x spread).
    state:    "group" (one online state per pooling group, e.g. regime x band) or "regime".
    """

    def __init__(self, score: str = "raw", quantile: str = "empirical", online: str | None = None,
                 gamma: float = 0.02, lr: float = 0.05, halflife: float | None = None, state: str = "group",
                 level: float = C.INTERVAL_LEVEL, min_n: int = 8, name: str | None = None, **score_kw):
        self.score_name, self.quantile, self.online = score, quantile, online
        self.gamma, self.lr, self.halflife, self.state_mode = gamma, lr, halflife, state
        self.level, self.alpha, self.min_n = level, 1 - level, min_n
        self.score_kw = score_kw
        self.name = name or "+".join(p for p in [score, quantile, online and f"{online}"] if p)
        self.history = None

    # ------------------------------------------------------------------ fit / predict (deployment API)
    def fit(self, past: pd.DataFrame, now=None, series: pd.Series | None = None) -> "Calibrator":
        past = standardise(past)
        now = past["date"].max() if now is None else pd.Timestamp(now)
        # rows of origins before `now` are re-issued during the replay; their errors are hidden (NaN) unless
        # the target had matured by `now`, so the replay sees exactly what was known at each step
        issue = past[past["origin"] < now].copy()
        unmatured = issue["date"] > now
        issue.loc[unmatured, ["log_error", "actual"]] = np.nan
        past = past[(past["date"] <= now) & past["log_error"].notna()]
        self.now = now
        self.series = None if series is None else series[series.index <= now]
        self.past = past.sort_values(["origin", "date"]).reset_index(drop=True)
        self.state = {}
        if self.online:
            self._replay(record=False, stream=issue.sort_values(["origin", "date"]))
        return self

    def predict(self, frame: pd.DataFrame, overlay_sd=None, overlay_tau: float = 0.0) -> pd.DataFrame:
        f = standardise(frame)
        lo, mid, hi = self._issue(f, self.past, self.now)
        sd = None
        if overlay_sd is not None:
            sd = np.asarray(overlay_sd, dtype=float)
        elif "overlay_sd" in f:
            sd = f["overlay_sd"].fillna(0.0).to_numpy(dtype=float)
        if sd is not None:
            on = sd > 0
            sd_tot = np.where(on, np.sqrt(sd ** 2 + overlay_tau ** 2), 0.0)
            lo, hi = widen_for_overlay(lo, mid, hi, sd_tot, self.level)
        f["lo_log"], f["mid_log"], f["hi_log"] = f["point_log"] + lo, f["point_log"] + mid, f["point_log"] + hi
        f["lower"], f["upper"] = np.exp(f["lo_log"]), np.exp(f["hi_log"])
        return f

    # ----------------------------------------------------------------------------------- internals
    def _score_model(self, base, now):
        model = SCORE_MODELS[self.score_name](**self.score_kw)
        return model.fit(base, now, self.series)

    def _tail(self, z, a, side, w):
        rule = conformal_tail if self.quantile == "conformal" else empirical_tail
        return rule(z, a, side, w)

    def _state_key(self, group):
        return group[:1] if self.state_mode == "regime" else group

    def _issue(self, rows: pd.DataFrame, base_all: pd.DataFrame, at: pd.Timestamp):
        """Bounds (log offsets lo, mid, hi) for `rows`, using only base rows matured by `at`."""
        base = base_all[base_all["date"] <= at]
        n = len(rows)
        lo, mid, hi = np.empty(n), np.empty(n), np.empty(n)
        if len(base) == 0:
            for i, r in enumerate(rows["regime"]):
                lo[i], mid[i], hi[i] = PRIOR[r]
            return lo, mid, hi
        model = self._score_model(base, at)
        bl, bs = model.loc_scale(base)
        z_all = (base["log_error"].to_numpy() - bl) / bs
        w_all = None
        if self.halflife:
            age = (at - base["date"]).dt.days.to_numpy(dtype=float)
            w_all = 0.5 ** (age / self.halflife)
        rl, rs = model.loc_scale(rows)
        rl = rl - model.issue_shift(rows)
        gcols = list(model.group_cols)
        base_keys = list(zip(*[base[c] for c in gcols]))
        row_keys = list(zip(*[rows[c] for c in gcols]))
        base_regime = base["regime"].to_numpy()
        cache = {}
        a0 = self.alpha / 2
        for i, key in enumerate(row_keys):
            skey = self._state_key(key)
            st = self.state.get(skey)
            if self.online == "aci":
                a_lo, a_hi = (st["a_lo"], st["a_hi"]) if st else (a0, a0)
                a_lo, a_hi = float(np.clip(a_lo, 0, 0.5)), float(np.clip(a_hi, 0, 0.5))
            else:
                a_lo = a_hi = a0
            ck = (key, round(a_lo, 6), round(a_hi, 6))
            if ck not in cache:
                mask = np.fromiter((k == key for k in base_keys), bool, len(base_keys))
                if mask.sum() < self.min_n:                     # fall back to the regime pool
                    mask = base_regime == rows["regime"].iloc[i]
                if mask.sum() < 2:
                    cache[ck] = None
                else:
                    z, w = z_all[mask], (None if w_all is None else w_all[mask])
                    cache[ck] = (self._tail(z, a_lo, "lower", w), empirical_tail(z, 0.5, "upper", w),
                                 self._tail(z, a_hi, "upper", w))
            b = cache[ck]
            if b is None:
                lo[i], mid[i], hi[i] = PRIOR[rows["regime"].iloc[i]]
                continue
            lo[i], mid[i], hi[i] = rl[i] + rs[i] * b[0], rl[i] + rs[i] * b[1], rl[i] + rs[i] * b[2]
            if self.online == "qt":
                if st is None and ("n_" + str(key)) not in cache:
                    cache["n_" + str(key)] = int(sum(k == key for k in base_keys))
                if st is None and cache["n_" + str(key)] < self.min_n:
                    continue                      # not enough data in the group yet: keep the static bound
                if st is None:
                    st = {"q_lo": lo[i] - rl[i], "q_hi": hi[i] - rl[i], "eta": None, "scale_ref": rs[i]}
                    self.state[skey] = st
                # tracked bounds live on the raw log-error scale relative to loc; rescale by scale ratio
                ratio = rs[i] / st["scale_ref"] if st["scale_ref"] > 0 else 1.0
                lo[i], hi[i] = rl[i] + st["q_lo"] * ratio, rl[i] + st["q_hi"] * ratio
        return lo, mid, hi

    def _update(self, key, e, lo, hi):
        skey = self._state_key(key)
        a0 = self.alpha / 2
        miss_lo, miss_hi = float(e < lo), float(e > hi)
        if self.online == "aci":
            st = self.state.setdefault(skey, {"a_lo": a0, "a_hi": a0})
            st["a_lo"] = float(np.clip(st["a_lo"] + self.gamma * (a0 - miss_lo), 0.0, 0.5))
            st["a_hi"] = float(np.clip(st["a_hi"] + self.gamma * (a0 - miss_hi), 0.0, 0.5))
        elif self.online == "qt":
            st = self.state.get(skey)
            if st is None:
                return
            if st["eta"] is None:
                st["eta"] = self.lr * max(st["q_hi"] - st["q_lo"], 1e-3)
            st["q_lo"] += st["eta"] * (a0 - miss_lo)
            st["q_hi"] += st["eta"] * (miss_hi - a0)

    def _replay(self, record: bool, stream: pd.DataFrame | None = None):
        """Sequential causal replay. At each origin (ascending): first every pending row whose target matured
        by that origin updates the online state (in target-date order), then the origin's rows are issued
        with the current state and the score quantiles of rows matured by the origin. With record=True the
        issued bounds of every row of `stream` are returned: they are exactly what fit(past<=origin) followed
        by predict(rows of origin) gives (checked in the notes)."""
        rows_all = self.past if stream is None else stream
        base_all = self.past if stream is None else stream[stream["log_error"].notna()]
        if not record:
            base_all = self.past
        gcols = list(SCORE_MODELS[self.score_name].group_cols)
        pending = []          # (date, key, e, lo, hi)
        out = []
        for origin, rows in rows_all.groupby("origin", sort=True):
            pending.sort(key=lambda p: p[0])
            still = []
            for p in pending:
                if p[0] <= origin:
                    self._update(p[1], p[2], p[3], p[4])
                else:
                    still.append(p)
            pending = still
            lo, mid, hi = self._issue(rows, base_all, origin)
            keys = list(zip(*[rows[c] for c in gcols]))
            for j, (d, e) in enumerate(zip(rows["date"], rows["log_error"])):
                if np.isfinite(e):
                    pending.append((d, keys[j], e, lo[j], hi[j]))
            if record:
                out.append(pd.DataFrame({"lo_off": lo, "mid_off": mid, "hi_off": hi}, index=rows.index))
        end = self.now if (stream is None or not record) else rows_all["date"].max()
        for p in sorted(pending, key=lambda p: p[0]):
            if p[0] <= end:
                self._update(p[1], p[2], p[3], p[4])
        return pd.concat(out) if record else None


class QuantRegCalibrator(Calibrator):
    """(e) Linear quantile regression of log errors at tau = alpha/2 and 1 - alpha/2 on
    [1, Wednesday, log h, Wednesday x log h, log sigma_series(origin, regime)], refitted at each origin."""

    def __init__(self, level=C.INTERVAL_LEVEL, min_rows: int = 120, dep: bool = False, name="quantreg"):
        super().__init__(score="raw", quantile="empirical", level=level, name=name)
        self.min_rows, self.dep = min_rows, dep

    def _X(self, rows, scale_model, base=None):
        _, sig = scale_model.loc_scale(rows)
        rest = (rows["regime"] == REST).to_numpy(dtype=float)
        logh = np.log(rows["h"].to_numpy(dtype=float))
        cols = [np.ones(len(rows)), rest, logh, rest * logh, np.log(sig)]
        if self.dep:
            d = departure(rows, self.series, base)
            cols += [d * (1 - rest), d * rest]
        return np.column_stack(cols)

    def _issue(self, rows, base_all, at):
        base = base_all[base_all["date"] <= at]
        if len(base) < self.min_rows:
            return Calibrator._issue(self, rows, base_all, at)
        from statsmodels.regression.quantile_regression import QuantReg
        sm = SeriesScale().fit(base, at, self.series)
        Xb, Xr = self._X(base, sm, base), self._X(rows, sm, base)
        y = base["log_error"].to_numpy()
        out = []
        for tau in (self.alpha / 2, 0.5, 1 - self.alpha / 2):
            try:
                fit = QuantReg(y, Xb).fit(q=tau, max_iter=5000)
                out.append(Xr @ fit.params)
            except Exception:                                      # pragma: no cover
                return Calibrator._issue(self, rows, base_all, at)
        lo, mid, hi = out
        return np.minimum(lo, mid), mid, np.maximum(hi, mid)


# =========================================================================== festive overlay uncertainty

def widen_for_overlay(lo, mid, hi, sd, level: float = C.INTERVAL_LEVEL):
    """(g) Add an independent N(0, sd^2) calendar-overlay error to a calibrated error with bounds lo < mid < hi.
    Each side is treated as a half-normal with SD (bound - mid)/z and combined in quadrature:
    lo' = mid - sqrt((mid - lo)^2 + (z sd)^2), hi' = mid + sqrt((hi - mid)^2 + (z sd)^2), z = Phi^-1(1 - a/2).
    Exact for Gaussian errors; `convolved_bounds` gives the exact answer for an empirical error sample."""
    z = stats.norm.ppf(1 - (1 - level) / 2)
    lo, mid, hi, sd = (np.asarray(x, dtype=float) for x in (lo, mid, hi, sd))
    return mid - np.sqrt((mid - lo) ** 2 + (z * sd) ** 2), mid + np.sqrt((hi - mid) ** 2 + (z * sd) ** 2)


def convolved_bounds(scores, sd: float, level: float = C.INTERVAL_LEVEL):
    """Exact quantiles of e + d with e ~ empirical(scores) and d ~ N(0, sd^2): solve
    F(x) = mean_i Phi((x - e_i)/sd) = p by bisection (a Gaussian-kernel smoothed empirical CDF)."""
    s = np.asarray(scores, dtype=float)
    a = 1 - level
    if sd <= 0:
        return float(np.quantile(s, a / 2)), float(np.quantile(s, 1 - a / 2))

    def solve(p):
        lo_x, hi_x = s.min() - 8 * sd, s.max() + 8 * sd
        for _ in range(80):
            m = 0.5 * (lo_x + hi_x)
            if stats.norm.cdf((m - s) / sd).mean() < p:
                lo_x = m
            else:
                hi_x = m
        return 0.5 * (lo_x + hi_x)
    return solve(a / 2), solve(1 - a / 2)


def total_overlay_sd(points, sd) -> float:
    """Log-scale SD that calendar-weight uncertainty adds to a window total. With w_h = P_h / sum P and the
    delta method, Var = w' X Cov(beta) X' w <= (sum_h w_h sd_h)^2 by Cauchy-Schwarz, with equality when the
    days share one coefficient (perfect correlation). Returns that upper bound."""
    p, s = np.asarray(points, dtype=float), np.asarray(sd, dtype=float)
    return float((p / p.sum() * s).sum())


# ================================================================================================ totals

def _windows(frame_h_max: int, windows=C.TOTAL_WINDOWS):
    return [(lo, hi) for lo, hi in windows if hi <= frame_h_max]


class TotalsCalibrator:
    """Base for window-total intervals. predict(frame) -> one row per window with forecast total F,
    log offsets lo, hi (interval = F exp(lo) .. F exp(hi)), lower and upper in pounds."""
    name = "totals"

    def __init__(self, level=C.INTERVAL_LEVEL, windows=C.TOTAL_WINDOWS):
        self.level, self.alpha, self.windows = level, 1 - level, tuple(windows)

    def fit(self, past, now=None, series: pd.Series | None = None):
        past = standardise(past)
        now = past["date"].max() if now is None else pd.Timestamp(now)
        self.now = now
        self.series = None if series is None else series[series.index <= now]
        self.past = past[(past["date"] <= now) & past["log_error"].notna()].copy()
        self.past["point"] = np.exp(self.past["point_log"])
        self._fit()
        return self

    def _fit(self):
        pass

    def matured_paths(self, lo, hi):
        """Past origins whose whole window h in [lo, hi] has matured: dict origin -> frame of those rows."""
        cache = self.__dict__.setdefault("_paths", {})
        if (lo, hi) not in cache:
            out = {}
            for origin, g in self.past.groupby("origin"):
                part = g[g["h"].between(lo, hi)]
                if len(part) == hi - lo + 1:
                    out[origin] = part.sort_values("h")
            cache[(lo, hi)] = out
        return cache[(lo, hi)]

    def predict(self, frame):
        f = standardise(frame).sort_values("h")
        f["point"] = np.exp(f["point_log"])
        rows = []
        for lo, hi in _windows(int(f["h"].max()), self.windows):
            part = f[f["h"].between(lo, hi)]
            F = part["point"].sum()
            qlo, qhi = self._bounds(part, lo, hi)
            rows.append({"origin": part["origin"].iloc[0], "window": f"h {lo}-{hi}", "lo": lo, "hi": hi,
                         "forecast": F, "lo_log": qlo, "hi_log": qhi,
                         "lower": F * np.exp(qlo), "upper": F * np.exp(qhi)})
        return pd.DataFrame(rows)


class TotalsEmpirical(TotalsCalibrator):
    """Part I: quantiles of log(actual total / forecast total) over past matured windows."""
    name = "empirical"

    def _bounds(self, part, lo, hi):
        paths = self.matured_paths(lo, hi)
        if len(paths) < 3:
            return -0.25, 0.25
        r = np.array([np.log(p["actual"].sum() / p["point"].sum()) for p in paths.values()])
        return float(np.quantile(r, self.alpha / 2)), float(np.quantile(r, 1 - self.alpha / 2))


class TotalsPathBootstrap(TotalsCalibrator):
    """Resample whole past error paths and apply them to the CURRENT point path:
    r_o' = log(sum_h P_h exp(e_{o',h}) / sum_h P_h), quantiles over matured origins o'."""
    name = "path_bootstrap"

    def _bounds(self, part, lo, hi):
        paths = self.matured_paths(lo, hi)
        if len(paths) < 3:
            return -0.25, 0.25
        P = part["point"].to_numpy()
        r = np.array([np.log((P * np.exp(p["log_error"].to_numpy())).sum() / P.sum()) for p in paths.values()])
        return float(np.quantile(r, self.alpha / 2)), float(np.quantile(r, 1 - self.alpha / 2))


def fenton_wilkinson(P: np.ndarray, cov: np.ndarray, mu: np.ndarray | None = None):
    """Lognormal moment match of A = sum_h P_h exp(e_h), e ~ N(mu, cov):
    M1 = sum P_h exp(mu_h + S_hh/2), M2 = sum_hk P_h P_k exp(mu_h + mu_k + (S_hh + S_kk)/2 + S_hk),
    s^2 = log(M2 / M1^2), m = log M1 - s^2/2. Returns (m - log sum P, s): the log-ratio location and scale."""
    P = np.asarray(P, dtype=float)
    mu = np.zeros(len(P)) if mu is None else np.asarray(mu, dtype=float)
    d = np.diag(cov)
    a = P * np.exp(mu + d / 2)
    M1 = a.sum()
    M2 = float(a @ np.exp(cov) @ a)
    s2 = max(np.log(M2 / M1 ** 2), 1e-10)
    return float(np.log(M1) - s2 / 2 - np.log(P.sum())), float(np.sqrt(s2))


class StructuredCovariance:
    """Invented (S6): a parsimonious covariance for the 43 log errors of one origin,

        Cov(e_h, e_k) = A_c + B_c min(h, k)                      (h != k, pair class c in {WW, RR, WR})
        Var(e_h)      = A_c + B_c h + D_{weekday(h)}             (c = WW or RR)

    A_c is the variance of the level error common to all horizons, B_c the variance per day of a random-walk
    drift of the level after the origin, D_d the weekday's idiosyncratic noise. A_c, B_c come from a weighted
    least-squares fit of within-origin cross products e_h e_k on [1, min(h, k)] over ALL matured pairs of all
    past origins (not only complete windows); errors are first centred at the regime median and winsorised at
    4 robust SDs. Positive semidefiniteness is enforced by eigenvalue clipping."""

    def __init__(self, winsor: float = 4.0):
        self.winsor = winsor

    def fit(self, past: pd.DataFrame):
        p = past.copy()
        med = p.groupby("regime")["log_error"].median()
        sc = p.groupby("regime")["log_error"].apply(lambda x: robust_scale(x.to_numpy()))
        m, s = p["regime"].map(med), p["regime"].map(sc)
        p["u"] = np.clip(p["log_error"] - m, -self.winsor * s, self.winsor * s)
        self.med = med.to_dict()
        acc = {c: [] for c in ("WW", "RR", "WR")}
        for _, g in p.groupby("origin"):
            h = g["h"].to_numpy()
            u = g["u"].to_numpy()
            rest = (g["regime"] == REST).to_numpy()
            i, j = np.triu_indices(len(h), 1)
            prod = u[i] * u[j]
            mn = np.minimum(h[i], h[j])
            cls = np.where(rest[i] & rest[j], "RR", np.where(~rest[i] & ~rest[j], "WW", "WR"))
            for c in acc:
                k = cls == c
                acc[c].append(np.column_stack([mn[k], prod[k]]))
        self.AB = {}
        for c, parts in acc.items():
            arr = np.vstack(parts) if parts else np.empty((0, 2))
            if len(arr) < 20:
                self.AB[c] = (0.0, 0.0)
                continue
            X = np.column_stack([np.ones(len(arr)), arr[:, 0]])
            coef, *_ = np.linalg.lstsq(X, arr[:, 1], rcond=None)
            A, B = float(coef[0]), float(coef[1])
            if B < 0:
                A, B = float(arr[:, 1].mean()), 0.0
            self.AB[c] = (max(A, 0.0), max(B, 0.0))
        # idiosyncratic weekday variances
        self.D = {}
        for wd, g in p.groupby("weekday"):
            c = "RR" if wd == "Wed" else "WW"
            A, B = self.AB[c]
            self.D[wd] = float(max((g["u"] ** 2).mean() - (A + B * g["h"]).mean(), 0.1 * (g["u"] ** 2).mean()))
        self.D_default = float(np.mean([v for k, v in self.D.items() if k != "Wed"])) if self.D else 0.02
        return self

    def matrix(self, rows: pd.DataFrame) -> np.ndarray:
        h = rows["h"].to_numpy(dtype=float)
        rest = (rows["regime"] == REST).to_numpy()
        mn = np.minimum.outer(h, h)
        A = np.empty_like(mn)
        B = np.empty_like(mn)
        rr, ww = np.logical_and.outer(rest, rest), np.logical_and.outer(~rest, ~rest)
        for c, mask in (("RR", rr), ("WW", ww), ("WR", ~(rr | ww))):
            A[mask], B[mask] = self.AB[c]
        S = A + B * mn
        diag = np.array([self.D.get(w, self.D_default) for w in rows["weekday"]])
        S[np.diag_indices_from(S)] += diag
        vals, vecs = np.linalg.eigh(S)
        return (vecs * np.clip(vals, 1e-8, None)) @ vecs.T

    def mean(self, rows):
        return rows["regime"].map(self.med).fillna(0.0).to_numpy(dtype=float)


class TotalsFW(TotalsCalibrator):
    """Fenton-Wilkinson window totals.

    cov="diagonal": independent errors with per-weekday variances (a strawman that ignores correlation);
    cov="ledoit_wolf": Ledoit-Wolf shrinkage of the sample covariance of complete matured windows;
    cov="structured": StructuredCovariance (all matured pairs).
    pooled=False: Gaussian bounds loc +/- z s. pooled=True (invented): studentise every matured past window
    of every configured window length, z = (log(A/F) - loc) / s with that origin's own point path, pool the
    z over windows and origins, and use their conformal quantiles: bounds loc + s [z_lo, z_hi]."""

    def __init__(self, cov: str = "structured", pooled: bool = False, use_mean: bool = True,
                 location: str = "median", center: str = "median", **kw):
        super().__init__(**kw)
        self.cov, self.pooled, self.use_mean, self.location, self.center = cov, pooled, use_mean, location, center
        self.name = (f"fw_{cov}" + ("_pooled" if pooled else "") + ("_dep" if location == "dep" else "")
                     + ("_zc" if center == "zero" else ""))

    def _fit(self):
        self.loc_model = None
        if self.location == "dep" and len(self.past) > 60:
            # daily location mu_h = a_r + b_r dep_h (working days learn b, Wednesdays centred on their norm)
            # center="zero" uses the daily dep_struct_zc specification (slopes learned in both regimes);
            # otherwise the norm_struct specification (Wednesdays centred on their 4-week norm)
            spec = dict(center="zero") if self.center == "zero" else dict(fixed_b={REST: -1.0})
            self.loc_model = DepartureStruct(scale_dep=False, **spec).fit(self.past, self.now, self.series)
        if self.cov in ("structured", "diagonal"):
            self.sc = StructuredCovariance().fit(self.past) if len(self.past) > 30 else None
        self.z = None
        if self.pooled:
            zs = []
            for lo, hi in self.windows:
                for origin, part in self.matured_paths(lo, hi).items():
                    out = self._loc_scale(part, lo, hi)
                    if out is None:
                        continue
                    loc, s = out
                    zs.append((np.log(part["actual"].sum() / part["point"].sum()) - loc) / s)
            self.z = np.array(zs) if len(zs) >= 10 else None

    def _loc_scale(self, part, lo, hi, issue: bool = False):
        """FW location and scale of log(A/F). With center="zero" and issue=True the location omits the past
        median error (intercept): the studentised scores are centred with it, the issued interval is not."""
        P = part["point"].to_numpy()
        if self.cov == "ledoit_wolf":
            from sklearn.covariance import LedoitWolf
            paths = self.matured_paths(lo, hi)
            if len(paths) < 4:
                return None
            E = np.vstack([p["log_error"].to_numpy() for p in paths.values()])
            mu = E.mean(axis=0) if self.use_mean else np.zeros(E.shape[1])
            cov = LedoitWolf().fit(E).covariance_
            return fenton_wilkinson(P, cov, mu)
        if self.sc is None:
            return None
        cov = self.sc.matrix(part)
        if self.cov == "diagonal":
            cov = np.diag(np.diag(cov))
        mu = self.sc.mean(part) if self.use_mean else None
        if self.loc_model is not None:
            mu = self.loc_model.loc_scale(part)[0]
        if issue and self.center == "zero":
            if self.loc_model is not None:
                mu = mu - self.loc_model.issue_shift(part)
            else:
                mu = None
        return fenton_wilkinson(P, cov, mu)

    def _bounds(self, part, lo, hi):
        out = self._loc_scale(part, lo, hi, issue=True)
        if out is None:
            return -0.25, 0.25
        loc, s = out
        if self.pooled and self.z is not None:
            return (loc + s * conformal_tail(self.z, self.alpha / 2, "lower"),
                    loc + s * conformal_tail(self.z, self.alpha / 2, "upper"))
        zq = stats.norm.ppf(1 - self.alpha / 2)
        return loc - zq * s, loc + zq * s


TOTALS = {
    "empirical": lambda: TotalsEmpirical(),
    "path_bootstrap": lambda: TotalsPathBootstrap(),
    "fw_diagonal": lambda: TotalsFW("diagonal"),
    "fw_ledoit_wolf": lambda: TotalsFW("ledoit_wolf"),
    "fw_structured": lambda: TotalsFW("structured"),
    "fw_ledoit_wolf_pooled": lambda: TotalsFW("ledoit_wolf", pooled=True),
    "fw_struct_pooled": lambda: TotalsFW("structured", pooled=True),
    "fw_struct_pooled_dep": lambda: TotalsFW("structured", pooled=True, location="dep"),
    "fw_struct_pooled_zc": lambda: TotalsFW("structured", pooled=True, center="zero"),
    "fw_struct_pooled_dep_zc": lambda: TotalsFW("structured", pooled=True, location="dep", center="zero"),
}


def make_totals(name: str) -> TotalsCalibrator:
    return TOTALS[name]()


# ======================================================================================== registry of daily

CALIBRATORS = {
    # (a) Part I static empirical quantiles by regime x band (expanding window, causal)
    "static_empirical": lambda: Calibrator("raw", "empirical", name="static_empirical"),
    # (b) split conformal with regime x band scores (finite-sample order statistics)
    "split_conformal": lambda: Calibrator("raw", "conformal", name="split_conformal"),
    "split_conformal_decay": lambda: Calibrator("raw", "conformal", halflife=56, name="split_conformal_decay"),
    # (c) adaptive conformal inference, per tail, per regime x band ("per-band") or shared per regime
    #     across horizon bands ("multi-horizon")
    "aci_band": lambda: Calibrator("raw", "conformal", "aci", gamma=0.02, name="aci_band"),
    "aci_regime": lambda: Calibrator("raw", "conformal", "aci", gamma=0.02, state="regime", name="aci_regime"),
    "aci_band_g005": lambda: Calibrator("raw", "conformal", "aci", gamma=0.005, name="aci_band_g005"),
    "aci_band_g05": lambda: Calibrator("raw", "conformal", "aci", gamma=0.05, name="aci_band_g05"),
    "qtrack_band": lambda: Calibrator("raw", "empirical", "qt", lr=0.05, name="qtrack_band"),
    # (d) scale-normalised conformal
    "series_scale_conformal": lambda: Calibrator("series_scale", "conformal", name="series_scale_conformal"),
    "error_scale_conformal": lambda: Calibrator("error_scale", "conformal", name="error_scale_conformal"),
    # (e) quantile regression
    "quantreg": lambda: QuantRegCalibrator(),
    # invented: structured heteroscedastic pooled conformal, alone and with ACI per regime
    "struct_conformal": lambda: Calibrator("struct", "conformal", name="struct_conformal"),
    "struct_aci": lambda: Calibrator("struct", "conformal", "aci", gamma=0.02, name="struct_aci"),
    "struct_conformal_decay": lambda: Calibrator("struct", "conformal", halflife=56, name="struct_conformal_decay"),
    # invented: departure-conditioned structured conformal, alone and with ACI per regime; QR with departure
    "dep_struct_conformal": lambda: Calibrator("dep_struct", "conformal", name="dep_struct_conformal"),
    "dep_struct_aci": lambda: Calibrator("dep_struct", "conformal", "aci", gamma=0.02, name="dep_struct_aci"),
    "quantreg_dep": lambda: QuantRegCalibrator(dep=True, name="quantreg_dep"),
    "dep_struct_noscale": lambda: Calibrator("dep_struct", "conformal", scale_dep=False, name="dep_struct_noscale"),
    # Wednesdays centred on their own 4-week norm (b = -1), working days learn b
    "norm_struct_conformal": lambda: Calibrator("dep_struct", "conformal", scale_dep=False, fixed_b={REST: -1.0},
                                                name="norm_struct_conformal"),
    # zero-centre variants: the past median error (intercept) is used to centre the scores but is NOT carried
    # into the issued interval (abduction: past bias did not persist, corr -0.22)
    "struct_conformal_zc": lambda: Calibrator("struct", "conformal", center="zero", name="struct_conformal_zc"),
    "dep_struct_zc": lambda: Calibrator("dep_struct", "conformal", scale_dep=False, center="zero", name="dep_struct_zc"),
    "split_conformal_zc": lambda: Calibrator("raw_centred", "conformal", name="split_conformal_zc"),
}


class RegimeComposite:
    """Route each regime to its own calibrator (both are fitted on the same past rows; each predicts only its
    regime's rows). Used to pair the best working-day rule with the best rest-day rule."""

    def __init__(self, parts: dict, name: str):
        self.parts, self.name = parts, name
        self.level = next(iter(parts.values())).level
        self.online = None

    def fit(self, past, now=None, series=None):
        for cal in self.parts.values():
            cal.fit(past, now, series)
        return self

    def predict(self, frame, overlay_sd=None, overlay_tau: float = 0.0):
        f = standardise(frame)
        outs = []
        for regime, cal in self.parts.items():
            mask = (f["regime"] == regime).to_numpy()
            if mask.any():
                sd = None if overlay_sd is None else np.asarray(overlay_sd)[mask]
                outs.append(cal.predict(f[mask], sd, overlay_tau))
        return pd.concat(outs).loc[f.index]


COMPOSITES = {
    "dep_struct_work+split_conformal_wed": lambda: RegimeComposite(
        {WORK: CALIBRATORS["dep_struct_conformal"](), REST: CALIBRATORS["split_conformal"]()},
        "dep_struct_work+split_conformal_wed"),
    "dep_struct_work+norm_wed": lambda: RegimeComposite(
        {WORK: CALIBRATORS["dep_struct_conformal"](), REST: CALIBRATORS["norm_struct_conformal"]()},
        "dep_struct_work+norm_wed"),
}


def make_calibrator(name: str):
    return CALIBRATORS[name]() if name in CALIBRATORS else COMPOSITES[name]()


# ============================================================================================ evaluation

def run_daily_stream(errors: pd.DataFrame, calibrator: Calibrator, eval_origins=None,
                     series: pd.Series | None = None) -> pd.DataFrame:
    """Causal evaluation over one model's chronological error stream (e.g. early + tune folds).

    For each origin o the interval of every row of o is built from errors whose target date is <= o only.
    Online calibrators are replayed sequentially (identical to fit(past<=o).predict(rows of o)); static
    ones are refitted at each origin. Returns the stream rows with lower/upper and score columns."""
    if isinstance(calibrator, RegimeComposite):
        outs = [run_daily_stream(errors, cal, eval_origins, series).query("regime == @regime")
                for regime, cal in calibrator.parts.items()]
        out = pd.concat(outs).sort_values(["origin", "date"])
        out["calibrator"] = calibrator.name
        return out
    stream = standardise(errors).sort_values(["origin", "date"]).reset_index(drop=True)
    calibrator.series = series
    calibrator.now = stream["date"].max()
    calibrator.past = stream
    calibrator.state = {}
    if calibrator.online:
        bounds = calibrator._replay(record=True, stream=stream)
    else:
        parts = []
        for origin, rows in stream.groupby("origin", sort=True):
            lo, mid, hi = calibrator._issue(rows, stream, origin)
            parts.append(pd.DataFrame({"lo_off": lo, "mid_off": mid, "hi_off": hi}, index=rows.index))
        bounds = pd.concat(parts)
    out = stream.join(bounds)
    out["lower"] = np.exp(out["point_log"] + out["lo_off"])
    out["upper"] = np.exp(out["point_log"] + out["hi_off"])
    out["calibrator"] = calibrator.name
    if eval_origins is not None:
        out = out[out["origin"].isin(pd.DatetimeIndex(eval_origins))]
    return add_interval_scores(out, calibrator.level)


def add_interval_scores(frame: pd.DataFrame, level: float = C.INTERVAL_LEVEL) -> pd.DataFrame:
    a = 1 - level
    f = frame.copy()
    y, lo, hi = f["actual"], f["lower"], f["upper"]
    f["covered"] = (y >= lo) & (y <= hi)
    f["winkler"] = (hi - lo) + (2 / a) * (lo - y).clip(lower=0) + (2 / a) * (y - hi).clip(lower=0)
    ly, llo, lhi = np.log(y), np.log(lo), np.log(hi)
    f["log_winkler"] = (lhi - llo) + (2 / a) * (llo - ly).clip(lower=0) + (2 / a) * (ly - lhi).clip(lower=0)
    f["log_width"] = lhi - llo
    return f


def summarise_daily(scored: pd.DataFrame, by=("calibrator",)) -> pd.DataFrame:
    def one(g):
        w, r = g[g["regime"] == WORK], g[g["regime"] == REST]
        return pd.Series({
            "coverage": g["covered"].mean(), "coverage work": w["covered"].mean(), "coverage Wed": r["covered"].mean(),
            "below work": (w["actual"] < w["lower"]).mean(), "above work": (w["actual"] > w["upper"]).mean(),
            "below Wed": (r["actual"] < r["lower"]).mean(), "above Wed": (r["actual"] > r["upper"]).mean(),
            "winkler": g["winkler"].mean(), "winkler work": w["winkler"].mean(), "winkler Wed": r["winkler"].mean(),
            "log winkler work": w["log_winkler"].mean(), "log winkler Wed": r["log_winkler"].mean(),
            "log width work": w["log_width"].mean(), "log width Wed": r["log_width"].mean(),
            "rows": len(g)})
    return scored.groupby(list(by)).apply(one, include_groups=False)


def coverage_by(scored: pd.DataFrame, cols=("calibrator", "regime", "band")) -> pd.DataFrame:
    return scored.groupby(list(cols))["covered"].mean().unstack(cols[-1])


def paired_bootstrap(scored: pd.DataFrame, reference: str, metric: str = "winkler", seed: int = C.RANDOM_SEED,
                     regime: str | None = None) -> pd.DataFrame:
    """Per-origin mean `metric`, paired against `reference`, circular block bootstrap (block 6 origins,
    2,000 resamples) 90% interval of the mean difference (negative = better than the reference)."""
    from .protocol import block_bootstrap_means
    s = scored if regime is None else scored[scored["regime"] == regime]
    per = s.groupby(["calibrator", "origin"])[metric].mean().unstack("calibrator").sort_index()
    rng = np.random.default_rng(seed)
    rows = []
    for name in per.columns:
        diff = (per[name] - per[reference]).dropna().to_numpy()
        boot = block_bootstrap_means(diff, C.BOOTSTRAP_BLOCK, C.N_BOOTSTRAP, rng)
        rows.append({"calibrator": name, f"{metric} - ref": diff.mean(), "diff 5%": np.quantile(boot, 0.05),
                     "diff 95%": np.quantile(boot, 0.95), "origins": len(diff)})
    return pd.DataFrame(rows).set_index("calibrator")


def run_totals_stream(errors: pd.DataFrame, factory, eval_origins, series: pd.Series | None = None):
    """Causal evaluation of a totals calibrator: at each evaluation origin o, fit on rows with date <= o and
    predict the windows of origin o. Returns one row per (origin, window) with actual total and scores."""
    stream = standardise(errors)
    rows = []
    for origin in pd.DatetimeIndex(eval_origins):
        cal = factory().fit(stream, now=origin, series=series)
        frame = stream[stream["origin"] == origin]
        pred = cal.predict(frame)
        for _, r in pred.iterrows():
            part = frame[frame["h"].between(r["lo"], r["hi"])]
            rows.append({**r.to_dict(), "actual": part["actual"].sum(), "totals": cal.name})
    out = pd.DataFrame(rows)
    return add_totals_scores(out)


def add_totals_scores(out, level=C.INTERVAL_LEVEL):
    a = 1 - level
    out = out.copy()
    y, lo, hi = out["actual"], out["lower"], out["upper"]
    out["covered"] = (y >= lo) & (y <= hi)
    out["winkler"] = (hi - lo) + (2 / a) * (lo - y).clip(lower=0) + (2 / a) * (y - hi).clip(lower=0)
    out["rel_width"] = (hi - lo) / out["forecast"]
    return out


def sum_of_daily_bounds(scored_daily: pd.DataFrame, windows=C.TOTAL_WINDOWS) -> pd.DataFrame:
    """Naive reference: a window's interval = (sum of daily lower bounds, sum of daily upper bounds)."""
    rows = []
    for origin, g in scored_daily.groupby("origin"):
        for lo, hi in windows:
            part = g[g["h"].between(lo, hi)]
            rows.append({"origin": origin, "window": f"h {lo}-{hi}", "lo": lo, "hi": hi,
                         "forecast": part["point"].sum() if "point" in part else np.exp(part["point_log"]).sum(),
                         "lower": part["lower"].sum(), "upper": part["upper"].sum(),
                         "actual": part["actual"].sum(), "totals": "sum_of_daily_bounds"})
    return add_totals_scores(pd.DataFrame(rows))


# ================================================================================ assembly convenience

# Shortlist for the assembly (S6 recommendation): the Part I reference, the pre-specified conformal rules, one
# ACI (kept as a documented negative control) and the invented structured / departure-conditioned family.
# Excluded after the S6 tests (significantly worse than static on 4-5 of 5 model streams): series/error-scale
# normalisation, quantile tracking, decay-weighted split conformal and the other ACI variants.
DEFAULT_SHORTLIST = ("static_empirical", "split_conformal", "split_conformal_zc", "aci_band", "quantreg",
                     "struct_conformal", "struct_conformal_zc", "dep_struct_conformal", "dep_struct_zc",
                     "norm_struct_conformal", "dep_struct_work+norm_wed", "dep_struct_work+split_conformal_wed")
RECOMMENDED_DAILY = "dep_struct_zc"          # S6 default if the engine's own stream is not evaluated
RECOMMENDED_TOTALS = "fw_struct_pooled_dep_zc"  # S6 default for window totals (conservative: 86-92% coverage)


def evaluate_calibrators(errors: pd.DataFrame, series: pd.Series | None = None, names=DEFAULT_SHORTLIST,
                         eval_origins=C.TUNE_ORIGINS, folds=("early", "tune")) -> tuple:
    """Causal evaluation of several calibrators on one model's backtest (early+tune stream by default).
    Returns (summary per calibrator on `eval_origins`, scored rows)."""
    e = errors[errors["fold"].isin(folds)] if "fold" in errors else errors
    scored = []
    for name in names:
        s = run_daily_stream(e, make_calibrator(name), series=series)
        s["calibrator"] = name
        scored.append(s)
    scored = pd.concat(scored, ignore_index=True)
    part = scored[scored["origin"].isin(pd.DatetimeIndex(eval_origins))]
    return summarise_daily(part), part


def select_by_rule(summary: pd.DataFrame, band: float = 0.05, target: float = C.INTERVAL_LEVEL) -> str:
    """Plan step 6 (frozen): the calibrator with the lowest causal interval score among those whose coverage
    is within target +/- band in BOTH regimes; if none qualifies, the one closest to target coverage
    (largest of the two regimes' absolute gaps, smallest wins)."""
    ok = summary[(summary["coverage work"] - target).abs().le(band) & (summary["coverage Wed"] - target).abs().le(band)]
    if len(ok):
        return str(ok["winkler"].idxmin())
    gap = np.maximum((summary["coverage work"] - target).abs(), (summary["coverage Wed"] - target).abs())
    return str(gap.idxmin())


def forecast_intervals(errors: pd.DataFrame, forecast_frame: pd.DataFrame, series: pd.Series | None = None,
                       daily: str = RECOMMENDED_DAILY, totals: str = RECOMMENDED_TOTALS, overlay_tau: float = 0.0,
                       windows=C.TOTAL_WINDOWS) -> tuple:
    """Deployment: daily and window-total intervals for one forecast.

    errors: the engine's matured backtest errors (all folds' ordinary rows, e.g. early + tune [+ holdout]).
    forecast_frame: origin, date, h, point_log, and optionally overlay (log calendar effect) and overlay_sd.
    overlay_tau: between-season SD of the festive effect (section (g)); added in quadrature to overlay_sd on
    every day with a non-zero overlay. Totals that touch calendar days are widened by the Cauchy-Schwarz
    bound sum_h w_h s_h (root-sum-square with the calibrated total interval, centred at its midpoint).
    Returns (daily frame with lower/upper, totals frame with lower/upper)."""
    origin = pd.Timestamp(forecast_frame["origin"].iloc[0])
    cal = make_calibrator(daily).fit(errors, now=origin, series=series)
    day = cal.predict(forecast_frame, overlay_tau=overlay_tau)
    tot = make_totals(totals)
    tot.windows = tuple(windows)
    tot = tot.fit(errors, now=origin, series=series)
    win = tot.predict(forecast_frame)
    if "overlay_sd" in forecast_frame:
        f = standardise(forecast_frame).sort_values("h")
        sd = f["overlay_sd"].fillna(0.0).to_numpy(dtype=float)
        on = sd > 0
        if "overlay" in f:
            on |= f["overlay"].fillna(0.0).to_numpy() != 0
        s_tot = np.where(on, np.sqrt(sd ** 2 + overlay_tau ** 2), 0.0)
        pts = np.exp(f["point_log"].to_numpy())
        hs = f["h"].to_numpy()
        add = np.array([total_overlay_sd(pts[(hs >= lo) & (hs <= hi)], s_tot[(hs >= lo) & (hs <= hi)])
                        for lo, hi in zip(win["lo"], win["hi"])])
        mid = 0.5 * (win["lo_log"] + win["hi_log"])
        win["lo_log"], win["hi_log"] = widen_for_overlay(win["lo_log"], mid, win["hi_log"], add, cal.level)
        win["lower"], win["upper"] = win["forecast"] * np.exp(win["lo_log"]), win["forecast"] * np.exp(win["hi_log"])
        win["overlay_sd_total"] = add
    return day, win
