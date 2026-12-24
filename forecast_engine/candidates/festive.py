"""Stream S5 -- festive and calendar overlay (hypothesis H5).

A *calendar overlay* is a function ``overlay(hist, future_index) -> (effect_log, sd_log)`` that returns, for every
future day, the log-ratio of revenue on that day to the revenue a calendar-free base model would forecast for an
ordinary day (0 on ordinary days), together with the predictive SD of that log-ratio. This module pools every
Christmas in the revenue history (2023 and 2024 in the Uber era, 2025 in the Bolt era) and every non-festive bank
holiday, instead of reading festive weights off a single season as Part I does.

Model (derived in research_notes/Forecasting engine/streams/S5-festive-calendar-overlay.md, section 2)
-----------------------------------------------------------------------------------------------------
For season s (the Christmas of year s) and day t in the window 18 Dec .. 18 Jan, let r_{s,t} be log revenue minus
a same-weekday reference fitted on clean weeks either side of the window (weekday intercepts + one common linear
trend, 17 Nov..14 Dec and 19 Jan..15 Feb). Then

    r_{s,t} = mu_{d(t)} + beta * w_s(t) * 1[working, core]          (weekday-amplitude compression)
              + kappa * q_s * 1[Wednesday, core]                      (rest-day participation channel)
              + a_{s,d(t)} + u_s + e_{s,t},

    a_{s,d} ~ N(0, tau_c^2)   season x day-type effect,
    u_s     ~ N(0, tau_s^2)   season-wide depth shift,
    e_{s,t} ~ N(0, V_{s,t})   daily noise + reference noise (known; from the season's clean weeks).

w_s(t) is the log weekday index of t's weekday (centred on the working-day mean); q_s = (a_Tue + a_Thu)/2 - a_Wed
is the depth of the Wednesday rest day in log points. Variance components are estimated by a two-equation method
of moments (Henderson method III / generalised DerSimonian-Laird); fixed effects by GLS with a weak N(0, 1) ridge
prior. The prediction for a new season is x' theta_hat, with variance x' Cov x + tau_c^2 + tau_s^2. With
het="scaled" (the selected option) the two variance components are phi_c * sigma_s^2 and phi_s * sigma_s^2, i.e.
proportional to each season's daily noise variance (a small fleet's festive behaviour is noisier).

Selected by leave-one-season-out (SPEC_BEST): taxonomy coarse6e1w (pre 18-21 Dec, run-up 22-23 Dec, Christmas Eve,
peak 25 Dec / 1 Jan, shoulder 26 Dec / 2 Jan, holiday weekday, holiday weekend, recovery 5-18 Jan), Wednesday
channel "const" (a constant festive-Wednesday uplift gamma on top of mu_d, applied to every Wednesday in
22 Dec..4 Jan, whether or not it is an eve), no beta, no kappa, no drift. The beta and kappa terms remain as tested
alternatives (SPEC_PART is the refuted participation channel).

Bank holidays outside the festive window are pooled the same way (types: Good Friday, bank-holiday Monday), with a
random-walk discount chosen by prequential likelihood on the holidays in hist (mode "auto").

Everything is computed from ``hist`` only (cut at the origin), so at the festive-fold origin (19 Dec 2025) only the
2023 and 2024 seasons are available, and at the final origin all three.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config as C
from ..baselines import with_overlay
from ..calendar import calendar_features, festive_mask
from ..protocol import Forecast, future_index, train_log
from ..registry import register

STREAM = "festive"
DAY = pd.Timedelta(days=1)
WORKING = (0, 1, 3, 4, 5, 6)                 # Mon, Tue, Thu..Sun (Wednesday = 2 is the rota rest day)

# Season geometry (month, day). The analysis window and the two clean reference windows either side of it.
WINDOW = ((12, 18), (1, 18))
REF_PRE = ((11, 17), (12, 14))
REF_POST = ((1, 19), (2, 15))
CORE = ((12, 22), (1, 4))                     # Part I festive window: the rota may be relaxed only here


# ------------------------------------------------------------------------------------------ data hygiene

def clean_log(hist: pd.DataFrame) -> pd.Series:
    """Log dashboard revenue with impossible days removed (NaN): no revenue, or a load glitch where online hours
    exist but revenue per online hour is below GBP 2.5 (e.g. 14 Dec 2023: GBP 5.8 on 51 h)."""
    y = hist["revenue"].astype(float)
    h = hist["online_hours"].astype(float) if "online_hours" in hist else pd.Series(np.nan, index=hist.index)
    glitch = (h > 3) & (y / h < 2.5)
    ok = (y > 0) & ~glitch.fillna(False)
    return np.log(y.where(ok))


def _md(ts) -> int:
    return ts.month * 100 + ts.day


def season_dates(year: int, window) -> pd.DatetimeIndex:
    (m0, d0), (m1, d1) = window
    y0 = year if m0 >= 11 else year + 1
    y1 = year if m1 >= 11 else year + 1
    return pd.date_range(pd.Timestamp(y0, m0, d0), pd.Timestamp(y1, m1, d1), freq="D")


def season_of(ts: pd.Timestamp) -> int:
    """The Christmas season a date belongs to (Dec -> that year, Jan/Feb -> previous year)."""
    return ts.year if ts.month >= 7 else ts.year - 1


def is_core(ts) -> bool:
    md = _md(ts)
    return md >= 1222 or md <= 104


# ------------------------------------------------------------------------------------------- taxonomies

def tax_semantic(ts) -> str | None:
    m, d = ts.month, ts.day
    if m == 12:
        if 18 <= d <= 21:
            return "pre18_21"
        if d in (22, 23):
            return "d22_23"
        if d == 24:
            return "eve"
        if d == 25:
            return "xmas"
        if d == 26:
            return "boxing"
        if 27 <= d <= 30:
            return "d27_30"
        if d == 31:
            return "nye"
    if m == 1:
        if d == 1:
            return "nyd"
        if d == 2:
            return "jan2"
        if d in (3, 4):
            return "jan3_4"
        if 5 <= d <= 11:
            return "rec1"
        if 12 <= d <= 18:
            return "rec2"
    return None


def tax_semantic_core(ts) -> str | None:
    """Semantic types inside the Part I window only (no pre-Christmas or recovery types)."""
    return tax_semantic(ts) if is_core(ts) else None


def tax_coarse(ts) -> str | None:
    """Five coarse types: pre-week, run-up (22-24), peak (25 Dec, 1 Jan), holiday (26-31, 2-4), recovery."""
    m, d = ts.month, ts.day
    if m == 12 and 18 <= d <= 21:
        return "pre18_21"
    if m == 12 and d in (22, 23, 24):
        return "runup"
    if (m, d) in ((12, 25), (1, 1)):
        return "peak"
    if (m == 12 and d >= 26) or (m == 1 and d <= 4):
        return "holiday"
    if m == 1 and 5 <= d <= 18:
        return "recovery"
    return None


def tax_coarse6(ts) -> str | None:
    """Coarse types with the two 'shoulder' days after each peak (26 Dec, 2 Jan) split from the holiday block."""
    m, d = ts.month, ts.day
    if (m, d) in ((12, 26), (1, 2)):
        return "shoulder"
    return tax_coarse(ts)


def tax_coarse6r(ts) -> str | None:
    """coarse6 with the recovery fortnight split into its two weeks (5-11 Jan, 12-18 Jan)."""
    t = tax_coarse6(ts)
    if t == "recovery":
        return "rec1" if ts.day <= 11 else "rec2"
    return t


def tax_coarse6w(ts) -> str | None:
    """coarse6 with the holiday block split into weekend (Sat/Sun) and weekday days: a discrete form of the
    weekday-amplitude compression."""
    t = tax_coarse6(ts)
    if t == "holiday":
        return "holiday_we" if ts.day_of_week >= 5 else "holiday_wd"
    return t


def tax_coarse6e(ts) -> str | None:
    """coarse6 with the two eves (24 and 31 Dec) as their own type."""
    if (ts.month, ts.day) in ((12, 24), (12, 31)):
        return "eves"
    return tax_coarse6(ts)


def tax_coarse6e1(ts) -> str | None:
    """coarse6 with Christmas Eve alone split from the run-up."""
    if (ts.month, ts.day) == (12, 24):
        return "eve"
    return tax_coarse6(ts)


def tax_coarse6e1w(ts) -> str | None:
    """coarse6e1 with the holiday block split into weekend and weekday days."""
    if (ts.month, ts.day) == (12, 24):
        return "eve"
    return tax_coarse6w(ts)


def tax_part1(ts) -> str | None:
    """Part I: one festive working-day effect, plus an extra effect on the two peak days."""
    if not is_core(ts):
        return None
    return "peak" if (ts.month, ts.day) in ((12, 25), (1, 1)) else "festive"


def tax_date(ts) -> str | None:
    """Every calendar date 18 Dec .. 18 Jan its own effect (the most flexible taxonomy)."""
    md = _md(ts)
    if md >= 1218 or md <= 118:
        return f"{ts.month:02d}{ts.day:02d}"
    return None


TAXONOMIES = {"semantic": tax_semantic, "semantic_core": tax_semantic_core, "coarse": tax_coarse,
              "coarse6": tax_coarse6, "coarse6r": tax_coarse6r, "coarse6w": tax_coarse6w,
              "coarse6e": tax_coarse6e, "coarse6e1": tax_coarse6e1, "coarse6e1w": tax_coarse6e1w,
              "part1": tax_part1, "date": tax_date}


# ------------------------------------------------------------------------------------ season references

@dataclass
class SeasonRef:
    year: int
    a: dict                      # weekday -> intercept (log)
    b: float                     # common trend per week (log)
    t_mid: pd.Timestamp
    sigma2: dict                 # "work"/"wed" -> daily noise variance
    xtx_inv: np.ndarray
    n: int

    def level(self, ts) -> float:
        return self.a[ts.day_of_week] + self.b * (ts - self.t_mid).days / 7.0

    def ref_var(self, ts) -> float:
        x = np.zeros(8)
        x[ts.day_of_week] = 1.0
        x[7] = (ts - self.t_mid).days / 7.0
        return float(x @ self.xtx_inv @ x)

    def w(self, wd: int) -> float:
        return self.a[wd] - np.mean([self.a[k] for k in WORKING])

    @property
    def q(self) -> float:
        return (self.a[1] + self.a[3]) / 2 - self.a[2]


def _weekday_trend_fit(ly: pd.Series, flagged: np.ndarray, use_trend: bool = True):
    """OLS of log revenue on weekday intercepts (+ common weekly trend) with one 4-MAD trimming pass."""
    keep = ly.notna().to_numpy() & ~flagged
    t = ly.index[keep]
    v = ly.to_numpy()[keep]
    if len(t) < 14 or len(set(t.day_of_week)) < 7:
        return None
    t_mid = t[0] + (t[-1] - t[0]) / 2
    X = np.zeros((len(t), 8))
    X[np.arange(len(t)), t.day_of_week] = 1.0
    X[:, 7] = (t - t_mid).days / 7.0 if use_trend else 0.0
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(X, v, rcond=None)
        res = v - X @ coef
        bad = np.zeros(len(v), dtype=bool)
        for grp in (np.asarray(t.day_of_week == 2), np.asarray(t.day_of_week != 2)):   # regime-specific MAD
            if grp.sum() >= 4:
                g = res[grp]
                mad = 1.4826 * np.median(np.abs(g - np.median(g)))
                bad[grp] = np.abs(g - np.median(g)) > 4 * max(mad, 1e-6)
        if not bad.any():
            break
        X, v, t = X[~bad], v[~bad], t[~bad]
    if len(set(t.day_of_week)) < 7:
        return None
    coef, *_ = np.linalg.lstsq(X, v, rcond=None)
    res = v - X @ coef
    wed = np.asarray(t.day_of_week == 2)
    n_w, n_d = int((~wed).sum()), int(wed.sum())
    p_share = 8.0 / len(v)
    s_work = float((res[~wed] ** 2).sum() / max(n_w * (1 - p_share), 1.0))
    s_wed = float((res[wed] ** 2).sum() / max(n_d * (1 - p_share), 1.0)) if n_d else np.nan
    xtx = X.T @ X
    if not use_trend:
        xtx[7, 7] = 1.0
    return dict(a={k: float(coef[k]) for k in range(7)}, b=float(coef[7]) if use_trend else 0.0, t_mid=t_mid,
                sigma2={"work": s_work, "wed": s_wed}, xtx_inv=np.linalg.pinv(xtx), n=len(v))


def season_reference(ly: pd.Series, year: int, flagged: pd.Series) -> SeasonRef | None:
    """Same-weekday reference for season `year` from the clean weeks before and after the window. Requires both
    windows to be observed (a season is used only once it is complete in hist)."""
    pre, post = season_dates(year, REF_PRE), season_dates(year, REF_POST)
    if post[-1] > ly.index[-1] or pre[0] < ly.index[0]:
        return None
    idx = pre.append(post)
    fit = _weekday_trend_fit(ly.reindex(idx), flagged.reindex(idx).fillna(True).to_numpy())
    if fit is None:
        return None
    return SeasonRef(year=year, **fit)


def recent_reference(ly: pd.Series, weeks: int = 8) -> SeasonRef | None:
    """The same weekday structure (w, q) estimated on the last `weeks` weeks before the origin (no trend)."""
    idx = ly.index[-7 * weeks:]
    flagged = np.asarray(idx.isin(C.BANK_HOLIDAYS) | festive_mask(idx))
    fit = _weekday_trend_fit(ly.reindex(idx), flagged, use_trend=False)
    if fit is None:
        return None
    return SeasonRef(year=-1, **fit)


# --------------------------------------------------------------------------------- observation table

def festive_observations(hist: pd.DataFrame, taxonomy: str = "semantic") -> pd.DataFrame:
    """One row per (completed season, day in the 18 Dec..18 Jan window) with the log ratio r, its noise
    variance V, the weekday index w, the rest-day depth q and the day type."""
    ly = clean_log(hist)
    flagged = pd.Series(ly.index.isin(C.BANK_HOLIDAYS) | festive_mask(ly.index), index=ly.index)
    tax = TAXONOMIES[taxonomy]
    rows = []
    for year in range(ly.index[0].year, ly.index[-1].year + 1):
        ref = season_reference(ly, year, flagged)
        if ref is None:
            continue
        for ts in season_dates(year, WINDOW):
            if ts not in ly.index or pd.isna(ly.loc[ts]):
                continue
            wd = ts.day_of_week
            reg = "wed" if wd == 2 else "work"
            rows.append({"season": year, "date": ts, "wd": wd, "is_wed": wd == 2, "core": is_core(ts),
                         "dtype": tax(ts), "r": float(ly.loc[ts] - ref.level(ts)),
                         "V": ref.sigma2[reg] * (1.0 + ref.ref_var(ts)),
                         "w": ref.w(wd) if wd != 2 else 0.0, "q": ref.q, "s2": ref.sigma2["work"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- the estimator

@dataclass
class Spec:
    taxonomy: str = "semantic"
    wed: str = "part"            # none | const | eve | part | part1
    beta: bool = True            # weekday-amplitude compression on core working days
    wed_types: bool = True       # day-type effects apply to Wednesdays too
    prior_sd: float = 1.0        # ridge prior on every fixed effect (log points)
    drift: float = 0.0           # random-walk discount: extra variance per season of age (log points^2)
    het: str = "scaled"          # none (fixed effect) | additive (tau^2) | scaled (phi * season noise variance)
    last_k: int = 0              # use only the last k completed seasons (0 = all); last_k=1 = single-season dummies

    @property
    def key(self):
        return (self.taxonomy, self.wed, self.beta, self.wed_types, self.prior_sd, self.drift, self.het, self.last_k)


@dataclass
class HierFit:
    spec: Spec
    columns: list
    theta: np.ndarray
    cov: np.ndarray
    tau_c: float
    tau_s: float
    n: int
    seasons: list
    info: dict = field(default_factory=dict)


def design(frame: pd.DataFrame, spec: Spec, columns: list | None = None):
    """Design matrix for observation rows (or future rows) under `spec`. Returns (X, columns)."""
    types = frame["dtype"]
    if spec.taxonomy == "part1":
        cols = ["festive", "peak", "festive_wednesday"] if columns is None else columns
        X = np.zeros((len(frame), len(cols)))
        for i, (_, row) in enumerate(frame.iterrows()):
            if pd.isna(row["dtype"]):
                continue
            if row["is_wed"]:
                X[i, cols.index("festive_wednesday")] = 1.0
            else:
                X[i, cols.index("festive")] = 1.0
            if row["dtype"] == "peak":
                X[i, cols.index("peak")] = 1.0
        return X, cols
    if columns is None:
        tlist = sorted({t for t in types if pd.notna(t)})
        cols = [f"mu:{t}" for t in tlist]
        if spec.beta:
            cols.append("beta")
        if spec.wed in ("const", "eve", "part"):
            cols.append({"const": "gamma_wed", "eve": "gamma_eve", "part": "kappa"}[spec.wed])
    else:
        cols = columns
    X = np.zeros((len(frame), len(cols)))
    pos = {c: j for j, c in enumerate(cols)}
    for i, (_, row) in enumerate(frame.iterrows()):
        t = row["dtype"]
        if pd.isna(t):
            continue
        if (not row["is_wed"]) or spec.wed_types:
            j = pos.get(f"mu:{t}")
            if j is not None:
                X[i, j] = 1.0
        if row["core"] and row["is_wed"]:
            if "gamma_wed" in pos:
                X[i, pos["gamma_wed"]] = 1.0
            if "gamma_eve" in pos and (row["date"].month, row["date"].day) in ((12, 24), (12, 31)):
                X[i, pos["gamma_eve"]] = 1.0
            if "kappa" in pos:
                X[i, pos["kappa"]] = row["q"]
        if row["core"] and not row["is_wed"] and "beta" in pos:
            X[i, pos["beta"]] = row["w"]
    return X, cols


def _residual_maker(X, w0, prior_prec):
    XtW = X.T * w0
    A = XtW @ X + np.diag(prior_prec)
    Ainv = np.linalg.pinv(A)
    M = np.diag(w0) - (w0[:, None] * X) @ Ainv @ XtW
    p_eff = float(np.trace(Ainv @ (XtW @ X)))
    return M, p_eff


def fit_hier(obs: pd.DataFrame, spec: Spec) -> HierFit:
    """GLS + method-of-moments variance components (see module docstring)."""
    obs = obs.reset_index(drop=True)
    X, cols = design(obs, spec)
    use = X.any(axis=1) if spec.taxonomy != "part1" else X.any(axis=1)
    obs, X = obs[use].reset_index(drop=True), X[use]
    r = obs["r"].to_numpy()
    seasons = sorted(obs["season"].unique())
    latest = max(seasons) if seasons else 0
    V = obs["V"].to_numpy() + spec.drift * (latest + 1 - obs["season"].to_numpy())
    n = len(r)
    cells = (obs["season"].astype(str) + "|" + obs["dtype"].astype(str)).to_numpy()
    ucell = sorted(set(cells))
    Zc = (cells[:, None] == np.array(ucell)[None, :]).astype(float)
    Zs = (obs["season"].to_numpy()[:, None] == np.array(seasons)[None, :]).astype(float)
    if spec.het == "scaled":
        # heterogeneity proportional to the season's daily noise variance (fleet-size scaling): column j of Z is
        # multiplied by the noise SD of its season, so tau_c, tau_s become dimensionless ratios phi_c, phi_s.
        s2_obs = obs["s2"].to_numpy()
        Zc = Zc * np.sqrt(s2_obs)[:, None]
        Zs = Zs * np.sqrt(s2_obs)[:, None]
    prior_prec = np.full(len(cols), 1.0 / spec.prior_sd ** 2)
    w0 = 1.0 / V
    M, p = _residual_maker(X, w0, prior_prec)
    Q = float(r @ M @ r)
    if spec.het == "none":                       # fixed-effect pooling (what Part I's dummies would do on 2+ seasons)
        Qs, tc, ts_ = np.nan, 0.0, 0.0
    elif len(seasons) > 1:
        Xs = np.hstack([X, Zs[:, 1:]])
        Ms, ps = _residual_maker(Xs, w0, np.r_[prior_prec, np.full(len(seasons) - 1, 1e-6)])
        Qs = float(r @ Ms @ r)
        tc = max(0.0, (Qs - (n - ps)) / max(np.trace(Zc.T @ Ms @ Zc), 1e-9))
        ts_ = max(0.0, (Q - (n - p) - tc * np.trace(Zc.T @ M @ Zc)) / max(np.trace(Zs.T @ M @ Zs), 1e-9))
    else:
        Qs = np.nan
        tc = max(0.0, (Q - (n - p)) / max(np.trace(Zc.T @ M @ Zc), 1e-9))
        ts_ = 0.0
    Sigma = np.diag(V) + tc * Zc @ Zc.T + ts_ * Zs @ Zs.T
    Si = np.linalg.inv(Sigma)
    A = X.T @ Si @ X + np.diag(prior_prec)
    cov = np.linalg.inv(A)
    theta = cov @ (X.T @ Si @ r)
    return HierFit(spec, cols, theta, cov, tc, ts_, n, seasons, {"Q": Q, "Qs": Qs, "p": p})


def predict_frame(fit: HierFit, frame: pd.DataFrame):
    """Mean and predictive SD of the log ratio for rows of `frame` (a new season)."""
    X, _ = design(frame, fit.spec, fit.columns)
    mean = X @ fit.theta
    var = np.einsum("ij,jk,ik->i", X, fit.cov, X)
    touched = X.any(axis=1)
    scale = frame["s2"].to_numpy() if fit.spec.het == "scaled" else 1.0
    var = var + touched * (fit.tau_c + fit.tau_s) * scale
    return mean, np.sqrt(var), touched


def loso(hist: pd.DataFrame, spec: Spec, seasons=None, train_rule: str = "others") -> pd.DataFrame:
    """Leave-one-season-out prediction of festive log ratios. train_rule: 'others' (all other seasons),
    'nearest' (the single nearest other season: Part I's single-season approach), 'past' (earlier seasons only)."""
    obs = festive_observations(hist, spec.taxonomy)
    seasons = sorted(obs["season"].unique()) if seasons is None else seasons
    out = []
    for s in seasons:
        others = [x for x in sorted(obs["season"].unique()) if x != s]
        if train_rule == "nearest":
            others = [min(others, key=lambda x: (abs(x - s), -x))]
        elif train_rule == "past":
            others = [x for x in others if x < s]
        if not others:
            continue
        fit = fit_hier(obs[obs["season"].isin(others)], spec)
        test = obs[obs["season"] == s].reset_index(drop=True)
        mean, sd, touched = predict_frame(fit, test)
        part = test[["season", "date", "wd", "is_wed", "core", "dtype", "r", "V", "s2"]].copy()
        part["pred"], part["pred_sd"], part["touched"] = mean, sd, touched
        part["train"] = ",".join(map(str, others))
        out.append(part)
    res = pd.concat(out, ignore_index=True)
    res["err"] = res["r"] - res["pred"]
    return res


# ------------------------------------------------------------------------------------- bank holidays

def bank_holiday_observations(hist: pd.DataFrame) -> pd.DataFrame:
    """Log ratio of every non-festive bank holiday in hist to its clean same-weekday neighbours (up to 3 either
    side, within 5 weeks, causal: only days in hist), with a local noise variance."""
    ly = clean_log(hist)
    flagged = pd.Series(ly.index.isin(C.BANK_HOLIDAYS) | festive_mask(ly.index), index=ly.index)
    rows = []
    for b in C.BANK_HOLIDAYS[(C.BANK_HOLIDAYS >= ly.index[0]) & (C.BANK_HOLIDAYS <= ly.index[-1])]:
        if festive_mask([b])[0] or pd.isna(ly.get(b, np.nan)):
            continue
        before, after = [], []
        for k in range(1, 6):
            for sgn, bucket in ((-1, before), (1, after)):
                d = b + sgn * 7 * k * DAY
                if d in ly.index and not flagged.loc[d] and pd.notna(ly.loc[d]) and len(bucket) < 3:
                    bucket.append(float(ly.loc[d]))
        vals = before + after
        if len(vals) < 2:
            continue
        win = ly.loc[b - 56 * DAY:b + 56 * DAY]
        win = win[~flagged.reindex(win.index).to_numpy()]
        d7 = (win - win.shift(7, freq="D").reindex(win.index)).dropna()
        sig = 1.4826 * np.median(np.abs(d7 - d7.median())) / np.sqrt(2) if len(d7) >= 8 else 0.3
        kind = "good_friday" if b.day_of_week == 4 else ("bh_monday" if b.day_of_week == 0 else "bh_other")
        rows.append({"date": b, "kind": kind, "r": float(ly.loc[b] - np.mean(vals)),
                     "V": float(sig ** 2 * (1 + 1 / len(vals))), "n_ref": len(vals)})
    return pd.DataFrame(rows)


DRIFT_GRID = (0.0, 0.02, 0.05, 0.1, 0.3, 1.0)
BH_PRIOR_SD = 0.5


def _bh_pool(r, V, dates, at, drift):
    """Random-walk-discounted precision-weighted mean of past occurrences, evaluated at time `at`."""
    age = (at - pd.DatetimeIndex(dates)).days.to_numpy() / 365.25
    Vd = V + drift * np.maximum(age, 0)
    w = 1 / Vd
    mu0 = (w * r).sum() / w.sum()
    Qb = float((w * (r - mu0) ** 2).sum())
    tau2 = max(0.0, (Qb - (len(r) - 1)) / max(w.sum() - (w ** 2).sum() / w.sum(), 1e-9)) if len(r) > 1 else 0.0
    ws = 1 / (Vd + tau2)
    prior = 1.0 / BH_PRIOR_SD ** 2
    mu = (ws * r).sum() / (ws.sum() + prior)
    return float(mu), float(1 / (ws.sum() + prior)), tau2


def select_bh_drift(obs: pd.DataFrame) -> float:
    """Prequential (one-step-ahead) maximum likelihood choice of the random-walk discount: each holiday is
    predicted from the earlier ones of its kind, and the drift with the highest summed log predictive density
    wins. Uses only the holidays in `obs` (all in hist), so the choice is causal."""
    best, best_ll = 0.0, -np.inf
    obs = obs.sort_values("date").reset_index(drop=True)
    for drift in DRIFT_GRID:
        ll = 0.0
        for i, row in obs.iterrows():
            prev = obs.iloc[:i]
            prev = prev[prev["kind"] == row["kind"]]
            if len(prev) == 0:
                mu, var, tau2 = 0.0, BH_PRIOR_SD ** 2, 0.0
            else:
                mu, var, tau2 = _bh_pool(prev["r"].to_numpy(), prev["V"].to_numpy(), prev["date"], row["date"], drift)
            pv = var + tau2 + row["V"]
            ll += -0.5 * (np.log(2 * np.pi * pv) + (row["r"] - mu) ** 2 / pv)
        if ll > best_ll:
            best, best_ll = drift, ll
    return best


def bank_holiday_effects(hist: pd.DataFrame, mode: str = "auto", drift: float = 0.04):
    """Pooled effect (mean, sd, info) per bank-holiday kind. mode: 'pool' (exchangeable random effects,
    DerSimonian-Laird), 'drift' (random-walk discount: an occurrence k years old gets extra variance k * drift),
    'auto' (drift chosen by prequential likelihood on the holidays in hist), 'none'."""
    obs = bank_holiday_observations(hist)
    out = {}
    if mode == "none" or obs.empty:
        return out
    origin = hist.index[-1]
    if mode == "auto":
        drift = select_bh_drift(obs)
    elif mode == "pool":
        drift = 0.0
    for kind in ("good_friday", "bh_monday", "bh_other"):
        part = obs[obs["kind"] == kind]
        if part.empty:
            continue
        mu, var_mu, tau2 = _bh_pool(part["r"].to_numpy(), part["V"].to_numpy(), part["date"], origin, drift)
        out[kind] = (mu, float(np.sqrt(var_mu + tau2)), {"n": len(part), "tau2": tau2, "drift": drift})
    return out


# ------------------------------------------------------------------------------------------ overlays

def _future_frame(future: pd.DatetimeIndex, taxonomy: str, rref: SeasonRef | None) -> pd.DataFrame:
    tax = TAXONOMIES[taxonomy]
    w = {wd: (rref.w(wd) if rref is not None else 0.0) for wd in WORKING}
    q = rref.q if rref is not None else 0.0
    return pd.DataFrame({"date": future, "wd": future.day_of_week, "is_wed": future.day_of_week == 2,
                         "core": [is_core(t) for t in future], "dtype": [tax(t) for t in future],
                         "w": [w.get(t.day_of_week, 0.0) for t in future], "q": q,
                         "s2": rref.sigma2["work"] if rref is not None else 0.01})


def _absorption(future: pd.DatetimeIndex, taxonomy: str, origin: pd.Timestamp, memory: int = 7) -> np.ndarray:
    """Partial-absorption factor for blocks outside the Part I window (pre-Christmas days, recovery weeks).

    Those days are NOT calendar-adjusted in the base's training series, so when the origin lies inside such a
    block the base's local level already carries part of the block's effect. Approximating the base's level by
    the mean of the last `memory` days, the share already absorbed is (days of that block among the last
    `memory` days) / memory, and the overlay applies only the remaining (1 - share) of the effect. Core days are
    replaced by neighbours in the base's training series, so they are never absorbed (factor 1)."""
    tax = TAXONOMIES[taxonomy]
    recent = pd.date_range(origin - (memory - 1) * DAY, origin, freq="D")
    factor = np.ones(len(future))
    for i, t in enumerate(future):
        typ = tax(t)
        if typ is None or (isinstance(typ, float) and np.isnan(typ)) or is_core(t):
            continue
        seen = sum(1 for d in recent if season_of(d) == season_of(t) and not is_core(d) and tax(d) == typ)
        factor[i] = 1.0 - seen / memory
    return factor


_FIT_CACHE: dict = {}


def _cached_fit(hist: pd.DataFrame, spec: Spec) -> HierFit | None:
    key = (hist.index[-1], len(hist), float(np.nansum(hist["revenue"].to_numpy())), spec.key)
    if key not in _FIT_CACHE:
        obs = festive_observations(hist, spec.taxonomy)
        if spec.last_k and not obs.empty:
            obs = obs[obs["season"].isin(sorted(obs["season"].unique())[-spec.last_k:])]
        _FIT_CACHE[key] = fit_hier(obs, spec) if not obs.empty else None
    return _FIT_CACHE[key]


_BH_CACHE: dict = {}


def _cached_bh(hist: pd.DataFrame, mode: str):
    key = (hist.index[-1], len(hist), float(np.nansum(hist["revenue"].to_numpy())), mode)
    if key not in _BH_CACHE:
        _BH_CACHE[key] = bank_holiday_effects(hist, mode=mode)
    return _BH_CACHE[key]


def make_overlay(spec: Spec, bh_mode: str = "auto", name: str | None = None):
    """Build an overlay fn(hist, future) -> (effect, sd) from a festive spec and a bank-holiday mode."""
    def overlay(hist, future):
        future = pd.DatetimeIndex(future)
        effect = pd.Series(0.0, index=future)
        sd = pd.Series(0.0, index=future)
        fit = _cached_fit(hist, spec)
        if fit is not None:
            ly = clean_log(hist)
            frame = _future_frame(future, spec.taxonomy, recent_reference(ly))
            mean, s, touched = predict_frame(fit, frame)
            mean = mean * _absorption(future, spec.taxonomy, hist.index[-1])
            effect[:] = np.where(touched, mean, 0.0)
            sd[:] = np.where(touched, s, 0.0)
        if bh_mode != "none":
            bh = _cached_bh(hist, bh_mode)
            for t in future:
                if t in C.BANK_HOLIDAYS and not festive_mask([t])[0]:
                    kind = "good_friday" if t.day_of_week == 4 else ("bh_monday" if t.day_of_week == 0 else "bh_other")
                    if kind in bh:
                        effect[t] += bh[kind][0]
                        sd[t] = np.sqrt(sd[t] ** 2 + bh[kind][1] ** 2)
        return effect, sd
    overlay.__name__ = name or f"overlay_{spec.taxonomy}_{spec.wed}"
    return overlay


# Selected by leave-one-season-out (scratch/festive/loso_board2.csv, loso_grid3..5.csv): coarse6 types with
# Christmas Eve split from the run-up and the holiday block split into weekend and weekday days (coarse6e1w), a
# constant festive-Wednesday uplift on top of the day-type effects, heterogeneity scaled by season noise, no drift.
# Lowest LOSO MAE on both criteria (0.184 log points over the 2024 and 2025 hold-outs, 0.238 over all three);
# coarse6e1 (0.188) is the one-standard-error-rule alternative, coarse6 (0.195) the plain one.
SPEC_BEST = Spec(taxonomy="coarse6e1w", wed="const", beta=False, het="scaled")
SPEC_E1 = Spec(taxonomy="coarse6e1", wed="const", beta=False, het="scaled")      # one-SE-rule alternative
SPEC_C6 = Spec(taxonomy="coarse6", wed="const", beta=False, het="scaled")        # plain coarse6
SPEC_EVE = Spec(taxonomy="coarse6e1w", wed="eve", beta=False, het="scaled")     # reading A (uplift = eve)
SPEC_PART = Spec(taxonomy="coarse6e1w", wed="part", beta=False, het="scaled")   # participation channel kappa*q
SPEC_PART1 = Spec(taxonomy="part1", wed="part1", beta=False, het="none")        # Part I dummies, pooled (fixed effect)

OVERLAYS = {
    "festive_hier": make_overlay(SPEC_BEST, "auto", "festive_hier"),
    "festive_hier_nobh": make_overlay(SPEC_BEST, "none", "festive_hier_nobh"),
    "festive_hier_e1": make_overlay(SPEC_E1, "auto", "festive_hier_e1"),
    "festive_hier_c6": make_overlay(SPEC_C6, "auto", "festive_hier_c6"),
    "festive_hier_eve": make_overlay(SPEC_EVE, "auto", "festive_hier_eve"),
    "festive_hier_part": make_overlay(SPEC_PART, "auto", "festive_hier_part"),
    "festive_pooled_part1": make_overlay(SPEC_PART1, "pool", "festive_pooled_part1"),
}


# --------------------------------------------------------------------------------------------- bases

def base_sarima_adj(hist, horizon):
    """Incumbent structure without calendar regressors: ARIMA(0,1,1)(0,1,1)_7 on calendar-adjusted log revenue."""
    y = train_log(hist, adjusted=True)
    idx = future_index(y, horizon)
    fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    return Forecast(fit.get_forecast(horizon).predicted_mean.set_axis(idx))


def base_ets_adj(hist, horizon):
    """Damped additive-trend, additive-seasonal ETS on calendar-adjusted log revenue."""
    y = train_log(hist, adjusted=True)
    idx = future_index(y, horizon)
    fit = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit(disp=False)
    return Forecast(fit.forecast(horizon).set_axis(idx))


def base_snaive_adj(hist, horizon):
    """Seasonal naive on calendar-adjusted log revenue (last clean week repeated)."""
    y = train_log(hist, adjusted=True)
    idx = future_index(y, horizon)
    return Forecast(pd.Series([y.iloc[len(y) - 7 + ((h - 1) % 7)] for h in range(1, horizon + 1)], index=idx))


BASES = {"festive_sarima_adj": base_sarima_adj, "festive_ets_adj": base_ets_adj,
         "festive_snaive_adj": base_snaive_adj}


# ----------------------------------------------------------------------------------------- candidates

FESTIVE_COLUMNS = ("festive", "festive_wednesday", "festive_peak")


def incumbent_festive_transplant(hist, horizon):
    """Part I's SARIMAX (calendar regression + ARIMA(0,1,1)(0,1,1)_7 on log revenue) with only its festive part
    replaced: the festive dummies still absorb past festive days in training, but in the forecast they are set to
    zero and the pooled hierarchical festive overlay (no bank holidays) is added. The in-model bank-holiday
    coefficient is kept. Identical to the incumbent on any window without festive or near-festive days."""
    y = train_log(hist)
    idx = future_index(y, horizon)
    exog = calendar_features(y.index)
    cols = [c for c in exog.columns if exog[c].std() > 0]
    if cols:
        fit = SARIMAX(y, exog=exog[cols], order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        xf = calendar_features(idx)[cols].copy()
        for c in FESTIVE_COLUMNS:
            if c in xf:
                xf[c] = 0.0
        point = fit.get_forecast(horizon, exog=xf).predicted_mean.set_axis(idx)
    else:
        fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        point = fit.get_forecast(horizon).predicted_mean.set_axis(idx)
    effect, sd = OVERLAYS["festive_hier_nobh"](hist, idx)
    return Forecast(point + effect, info={"overlay": effect, "overlay_sd": sd, "exog_columns": cols})


register("festive_incumbent_hier", stream=STREAM, family="sarimax+overlay", holiday_capable=True,
         description="Incumbent SARIMAX with its festive component replaced by the pooled hierarchical festive "
                     "overlay (2023-2025 Christmases, coarse6e1w types, constant festive-Wednesday uplift); "
                     "in-model bank-holiday coefficient kept")(incumbent_festive_transplant)

festive_sarima_adj_hier = with_overlay(base_sarima_adj, OVERLAYS["festive_hier"])
register("festive_sarima_adj_hier", stream=STREAM, family="sarima+overlay", holiday_capable=True,
         description="ARIMA(0,1,1)(0,1,1)_7 on calendar-adjusted log revenue + pooled hierarchical festive overlay "
                     "+ random-walk-pooled bank holidays (prequential drift)")(festive_sarima_adj_hier)

festive_ets_adj_hier = with_overlay(base_ets_adj, OVERLAYS["festive_hier"])
register("festive_ets_adj_hier", stream=STREAM, family="ets+overlay", holiday_capable=True,
         description="Damped ETS on calendar-adjusted log revenue + pooled hierarchical festive overlay "
                     "+ random-walk-pooled bank holidays (prequential drift)")(festive_ets_adj_hier)
