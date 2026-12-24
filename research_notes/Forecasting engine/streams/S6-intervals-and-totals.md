---
title: "S6 — Intervals and totals: calibrating the engine's uncertainty"
type: stream-notes
stream: S6
hypothesis: H6
created: 2026-12-24
module: forecast_engine/uncertainty.py
scratch: exports/revenue_forecast/engine/scratch/S6/
status: complete
---

# S6 — Intervals and totals

## 1. Question and hypothesis

The engine has to state how wrong each daily forecast may be (an 80% interval per day), and also how wrong a
**total** may be: each 7-day block, the rest of December and January (`config.TOTAL_WINDOWS`). Part I of
`revenue_forecast.ipynb` (§13) used *static empirical quantiles*. These are the 10th and 90th percentiles of
past log errors, taken per regime (working day or rest-day Wednesday) and horizon band. Each window total got its
own percentiles, read from 25 past log ratios of actual to forecast total. The model's own SARIMAX intervals
had covered working days 97% of the time and Wednesdays 56%, so Part I abandoned them.

**H6 (pre-registered).** *A causal adaptive calibration reaches 80% ± 5 pp coverage in both regimes (working days
and Wednesdays) with a lower interval score than static empirical quantiles.* It is falsified if coverage falls
outside 75–85% in either regime, or if the interval score is not lower.

Three sub-questions follow from the assignment:

- (a)–(e) which daily calibrator is best, and does *adaptivity in time* (conformal feedback) help?
- (f) can window totals use all the daily errors, through their estimated covariance, and not just 25 window
  ratios?
- (g) how should the uncertainty of a festive overlay be added to the calibrated error?

"Causal" is made strict. At evaluation origin $o$, a calibrator may use an error $(o', t)$ only if its **target**
date satisfies $t \le o$. The evaluation stream is the early and tune backtests, in origin order (37 Saturday
origins, 10 Jan – 19 Sep 2026). The headline is the 25 tune origins, with the early fold as warm-up. Each tune
origin is scored using only errors that had matured by that date.

## 2. First principles and derivations (deduction)

### 2.1 What an interval is here, and how it is scored

Let $\hat y_{o,h}$ be the log point forecast made at origin $o$ for day $t=o+h$, and $e_{o,h}=\ln R_t-\hat y_{o,h}$
its log error. Any calibrator in this stream returns two log offsets $L_{o,h}<U_{o,h}$, and the interval in pounds
is $\big[e^{\hat y+L},\,e^{\hat y+U}\big]$. Working in logs is forced by the data. The SD of revenue in pounds grows
with its level (corr +0.86), but the SD of its log does not. Errors are multiplicative, so the offsets carry
across the doubling of revenue during 2026.

The **Winkler (interval) score** at level $1-\alpha$ ($\alpha=0.2$) for outcome $y$ is

$$S_\alpha(l,u;y)=(u-l)+\tfrac{2}{\alpha}(l-y)_+ +\tfrac{2}{\alpha}(y-u)_+ .$$

Write the pinball loss as $\rho_\tau(x)=x(\tau-\mathbf 1\{x<0\})$. A case check (inside, below, above) shows

$$S_\alpha(l,u;y)=\tfrac{2}{\alpha}\big[\rho_{\alpha/2}(y-l)+\rho_{1-\alpha/2}(y-u)\big].$$

So $S_\alpha$ is a sum of two pinball losses. Its expectation is minimised by $l=F^{-1}(\alpha/2)$ and
$u=F^{-1}(1-\alpha/2)$, the true conditional quantiles. The score is therefore **proper**: no strategy beats
honest quantiles. Quantiles are equivariant under the monotone map $e\mapsto e^{\hat y+e}$, so the optimal bounds
in pounds are the exponentiated optimal log offsets. The pound score (the one in `protocol.per_origin_scores`)
weights each day by its revenue level. Working days, Saturdays most of all, therefore dominate it.
Rest-day Wednesdays are about 8% of a normal day in level, but they still contribute through rare spikes. A
worked Wednesday at £3,766 against a forecast near £400 costs about $10\times£3{,}000$ of penalty per covering
origin.

### 2.2 Split conformal: the exchangeable baseline

Let the scores $s_1,\dots,s_n,s_{n+1}$ be exchangeable (their joint law is invariant to permutation). Then
$$\Pr\big(s_{n+1}\le s_{(\lceil (n+1)(1-a)\rceil)}\big)\ \ge\ 1-a .$$
The rank of $s_{n+1}$ is uniform on $\{1,\dots,n+1\}$ (Vovk et al. 2005; Lei et al. 2018). Use signed scores
$s=e$ and one tail at $a=\alpha/2$ on each side. By the union bound the two-sided interval then covers with
probability at least $1-\alpha$. Static empirical quantiles are the same order statistics without the $+1$.
For the Wednesday $\times$ band cells ($n\approx 40$–$80$) the correction is not negligible. Exchangeability
fails here, because the error law drifts (Wednesday errors average $+0.36$ in the early fold and $-0.26$ in the
tune fold). The guarantee is then lost. **Non-exchangeable conformal** (Barber, Candès, Ramdas and Tibshirani
2023) weights score $i$ by $w_i$, with the test point at weight 1. It obtains

$$\Pr(\text{cover})\ \ge\ 1-\alpha-\sum_i \tilde w_i\, d_{TV}\big(R(Z),R(Z^{i})\big),$$

where $\tilde w_i=w_i/(1+\sum_j w_j)$ and $Z^{i}$ swaps the test point with point $i$. Exponential age weights
(half-life $H$ days) buy robustness to slow drift at the price of a smaller effective sample.

### 2.3 Adaptive conformal inference with delayed feedback (method c)

Gibbs and Candès (2021) feed the conformal quantile function a moving level $a_t$:
$$a_{t+1}=a_t+\gamma\,(a^\ast-m_t),\qquad m_t=\mathbf 1\{\text{miss}\},\quad a^\ast=\alpha/2\ \text{per tail}.$$
In a 43-day forecast the miss indicator of target $t$ is known only at $t$. The bound for target $t$ was set
with the state at its origin, up to 43 days earlier. Index the updates in maturity order, $k=1,\dots,K$, and
telescope:
$$\frac1K\sum_{k=1}^K m_k-a^\ast=\frac{a_1-a_{K+1}}{\gamma K}.$$

**Range of $a$ under delay.** Use the exact convention that $a\le 0$ gives an infinite bound (no miss possible)
and $a\ge 1$ an empty one. Let $D$ be the largest number of issued-but-unmatured rows sharing a state. After the
last downward crossing of $0$, only rows issued before the crossing can still miss. There are at most $D$ of
them, each lowering $a$ by less than $\gamma$, so $a\ge-\gamma D$. Symmetrically $a\le 1+\gamma D$. Hence

$$\Big|\frac1K\sum_k m_k-a^\ast\Big|\ \le\ \frac{1+2\gamma D}{\gamma K}.$$

This is a long-run guarantee that holds for *any* sequence, adversarial included. But it is the delay that
inflates the slack, by $2\gamma D$. With weekly origins and the per-band state for $h\in[29,43]$, about six
origins are pending at any time, each with fifteen rows, so $D\approx 90$. With $\gamma=0.02$ the numerator is
$\approx 4.6$. A tune-fold state sees $K\approx 100$–$450$ updates, so the bound is $\approx 0.5$–$2.3$: vacuous.
**Deduction:** in this sample ACI is pre-asymptotic. Its value must come from *tracking*, which needs misses to
be serially predictable. If misses are not predictable, the moving level adds variance to the bounds, of order
$\gamma D$, and a proper score punishes that. Two implementation notes follow. First, each tail has its own $a$,
so a one-sided drift (bias) is corrected on the side that misses. Second, $a$ is projected onto $[0,0.5]$ and
$a=0$ returns the extreme past score instead of $\pm\infty$. This projection makes the bound approximate.

**Quantile tracking** (online gradient descent on the pinball loss: Angelopoulos, Candès and Tibshirani 2023,
"conformal P control") updates the bounds themselves:
$q^{\rm hi}\leftarrow q^{\rm hi}+\eta(m^{\rm hi}-a^\ast)$ and $q^{\rm lo}\leftarrow q^{\rm lo}+\eta(a^\ast-m^{\rm lo})$.
The step is $\eta=0.05\times$ the initial 10–90% spread. The same telescoping gives
$|\bar m-a^\ast|\le(2B+2\eta(1+D))/(\eta K)$ for scores bounded by $B$, with the same delay penalty.

### 2.4 Scale-normalised conformal (method d): when dividing by a scale helps

Suppose $e_{o,h}=\sigma_o\varepsilon_{o,h}$, with $\varepsilon$ exchangeable and $\sigma_o$ known at $o$. Then the
scores $\varepsilon=e/\sigma_o$ are exchangeable, and $\sigma_o\,Q(\varepsilon)$ has exact coverage with a width that
tracks the volatility: the ideal adaptive interval. With an *estimated* scale $\hat\sigma_o=\sigma_o\xi_o$ the
scores become $\varepsilon/\xi_o$. Their law is the true one blurred in log by $\operatorname{Var}\ln\xi$. The
interval improves only if the signal beats the noise,

$$\operatorname{Var}_o(\ln\sigma_o)\ \gtrsim\ \operatorname{Var}(\ln\xi).$$

For a MAD on $n$ points $\operatorname{sd}(\ln\xi)\approx 1/\sqrt{2\cdot0.37\,n}$, because the MAD has 37%
Gaussian efficiency. That is $\approx0.24$ for 24 working days and $\approx0.41$ for 8 Wednesdays. The series
scale used is the robust scale of $\ln R_t-\ln R_{t-7}$ over the last 28 days, or the last 8 Wednesdays. A
diagnostic run before any calibrator test measured how well these scales predict the next origin's error
dispersion. The correlation was 0.24 on working days and $-0.17$ on Wednesdays (with recent model errors as the
scale: 0.12 and $-0.17$). **Prediction:** at best a marginal gain on working days, and noise amplification on
Wednesdays.

### 2.5 Quantile regression (method e)

Linear quantile regression (Koenker and Bassett 1978) at $\tau\in\{0.1,0.5,0.9\}$ is fitted to
$e\sim 1+\text{Wed}+\ln h+\text{Wed}\cdot\ln h+\ln\hat\sigma_{\rm series}$. It targets *conditional* quantiles
directly. Seen as conformal prediction over a linear function class, it gives coverage that holds conditionally
on that class (Gibbs, Cherian and Candès 2023), provided the class contains the relevant shift.

### 2.6 What the errors look like (measured before choosing methods)

Incumbent, early+tune, 1,591 rows:

- **Weekday heteroscedasticity.** The working-day robust scale (1.4826 MAD) is Sun 0.115, Mon 0.119, Fri 0.139,
  Sat 0.145, Thu 0.158, Tue 0.179. Mondays have a robust scale of only 0.119 but an SD of 0.289 (excess
  kurtosis 6). The excess comes from rota swaps, where the rest day moved to Monday: 20 Apr, −0.69, and 1 Jun,
  −1.11.
- **Within-origin structure.** Working-day errors of one origin share a level component. Its variance is 0.0069
  and the mean within-origin variance is 0.0265. The empirical variogram is nearly flat in lag (0.017–0.037),
  and $\operatorname{Var}(e_h)$ grows slowly with $h$ (about 0.015 at a week to 0.03 at six weeks).
- **No serial predictability of misses.** The mean matured error of the last 28 days, at origin $o$, against
  the mean error of origin $o$'s own targets: correlation $-0.22$ (working days) and $-0.05$ (Wednesdays). The
  origin-to-origin persistence visible in raw backtests is an artefact of overlap, because consecutive origins
  share 36 of 43 targets.
- **Departure predicts the error.** Define $\mathrm{dep}_{o,h}=\hat y_{o,h}-\operatorname{median}$(log revenue on the
  last four same weekdays up to $o$). Its correlation with $e_{o,h}$ is $-0.28$ on working days and $-0.26$ on
  Wednesdays (Spearman $-0.31$ and $-0.35$), with OLS slopes $-0.44$ and $-0.68$. ETS on the adjusted series
  shows the same: $-0.24$ and $-0.24$.

The second and third facts point the same way. The error law is unstable *in time*, but not in a way that past
misses reveal. The last fact says the instability is largely **conditional on something visible at the origin**.

### 2.7 Why the departure enters the location: a signal-extraction argument

Write the point as the weekday norm plus a departure: $\hat y=N_o+\mathrm{dep}$. Split the departure into a true
change $\delta$ and an over-reaction $\nu$, independent with variances $\sigma^2_\delta$ and $\sigma^2_\nu$. The
over-reaction comes, for example, from a spike propagated by the seasonal MA(1) or from an extrapolated trend.
With $\ln R=N_o+\delta+\varepsilon$ and $\mathrm{dep}=\delta+\nu$, the Gaussian projection gives

$$\mathbb E[e\mid\mathrm{dep}]=\mathbb E[\delta\mid\mathrm{dep}]-\mathrm{dep}=-\lambda\,\mathrm{dep},\qquad
\lambda=\frac{\sigma^2_\nu}{\sigma^2_\delta+\sigma^2_\nu}\in[0,1].$$

So the error's location is linear in the departure, with slope $b=-\lambda\in[-1,0]$. Here $b=0$ means the
model's departures are pure signal, and $b=-1$ means they are pure noise, in which case the norm is the right
centre. The measured slopes ($-0.44$ and $-0.68$) sit inside $[-1,0]$, as the argument requires. On rest days
the series is close to stationary around a norm, with rare spikes and swaps, so the over-reaction dominates and
$\lambda\to1$.

### 2.8 Totals: sums of correlated lognormals (method f)

For a window $W$ with point path $P_h=e^{\hat y_h}$, the actual total is $A_W=\sum_{h\in W}P_he^{e_h}$. Assume
$e\sim\mathcal N(\mu,\Sigma)$. Then

$$M_1=\mathbb E A_W=\sum_h P_h e^{\mu_h+\Sigma_{hh}/2},\qquad
M_2=\mathbb E A_W^2=\sum_{h,k}P_hP_k\,e^{\mu_h+\mu_k+(\Sigma_{hh}+\Sigma_{kk})/2+\Sigma_{hk}} .$$

**Fenton–Wilkinson** (Fenton 1960) matches a lognormal to these two moments:
$s^2=\ln(M_2/M_1^2)$ and $m=\ln M_1-s^2/2$. In vector form $M_2=a^\top e^{\circ\Sigma}a$, with
$a_h=P_he^{\mu_h+\Sigma_{hh}/2}$ and $e^{\circ\Sigma}$ the element-wise exponential. To first order
$s^2\approx w^\top\Sigma w$ with revenue weights $w_h=P_h/\sum P$. This shows what matters: the level
covariance, weighted by revenue. Wednesdays carry about 2% of a week's weight, so they barely move a total.

**Covariance estimation.** A full $43\times43$ sample covariance from at most 36 complete paths is singular.
Ledoit–Wolf shrinkage towards a scaled identity (Ledoit and Wolf 2004) is well conditioned, but it shrinks the
positive cross-horizon correlations towards zero, and that understates $w^\top\Sigma w$. The structured model of
§4.3 is deduced instead from the forecast-error algebra of an integrated model. The $h$-step error is the
level-estimation error at the origin, plus the sum of level innovations after it, plus day noise:

$$\operatorname{Cov}(e_h,e_k)=A+B\min(h,k)+\mathbf 1\{h=k\}D_{\mathrm{wd}(h)} .$$

The variance of a log total is then roughly $A+B\,\overline{\min}+\bar D/|W|$. The common level does not
average away; the day noise does. Every matured within-origin pair $(h,k)$ informs $A$ and $B$, whether or not
its whole window has matured. That is about 33,000 products by the tune fold, against 7–36 numbers per window
for the Part I estimator.

**Efficiency of the per-window quantile.** For $n$ draws, $\operatorname{sd}(\hat q_{0.1})\approx\sqrt{0.09/n}/f(q_{0.1})$.
For a Gaussian with $n=20$ this is $\approx0.38\,\sigma$. So the Part I bounds of the longest windows (7–24 past
values in the tune fold) are themselves uncertain by a third of an SD.

**Path bootstrap.** Resample whole past error paths and apply each one to the *current* point path,
$r=\ln\big(\sum_hP_he^{e_{o',h}}/\sum_hP_h\big)$. It respects every cross-horizon dependence without a model, but
it has exactly the per-window sample size of Part I.

### 2.9 Festive overlay uncertainty (method g)

On a calendar day the log error is the ordinary error plus the error in the overlay effect:
$e=e_{\rm ord}+\delta$. Here $\delta\sim\mathcal N(0,s^2)$, independent of $e_{\rm ord}$. The overlay SD has two
parts:

$$s^2=\underbrace{x^\top\widehat{\operatorname{Var}}(\hat\beta)\,x}_{\text{within-season sampling (overlay\_sd)}}
+\underbrace{\tau^2}_{\text{between-season variability}} .$$

The `overlay_sd` returned by `baselines.overlay_incumbent` is only the first term. It is estimated from one
Christmas, and one season cannot identify $\tau^2$. The next season's effect differs from the last one's even
when $\hat\beta$ is known exactly. With $n$ past seasons, the predictive SD of a new season's effect is
$\tau\sqrt{1+1/n}$.

*Exact combination.* Let $e_{\rm ord}$ follow the empirical law of the calibration scores $\{s_i\}$. Then
$F(x)=\frac1n\sum_i\Phi\big((x-s_i)/s\big)$, a Gaussian-kernel-smoothed empirical CDF, and its quantiles are
found by bisection (`convolved_bounds`).

*Root-sum-square rule* (`widen_for_overlay`). Treat each side of the calibrated interval as a half-normal with
SD $(\text{bound}-\text{mid})/z$, where $z=\Phi^{-1}(1-\alpha/2)$:
$$L'=\text{mid}-\sqrt{(\text{mid}-L)^2+(zs)^2},\qquad U'=\text{mid}+\sqrt{(U-\text{mid})^2+(zs)^2}.$$
It is exact for Gaussian errors, and §5.5 checks it against the exact convolution.

*Totals.* By the delta method $\ln T(\beta)\approx\ln T+\sum_hw_h x_h^\top(\beta-\hat\beta)$, so the overlay adds
$\operatorname{Var}=w^\top X\operatorname{Var}(\hat\beta)X^\top w$. Put $u_h=x_h^\top(\beta-\hat\beta)$ with
$\operatorname{sd}(u_h)=s_h$. Cauchy–Schwarz on the covariances gives
$\operatorname{Var}(\sum_hw_hu_h)\le(\sum_hw_hs_h)^2$, with equality when the days share one coefficient. This
upper bound needs only the per-day SDs (`total_overlay_sd`). Between-season variability is common to all festive
days of a type, so it enters the same way, as $\tau\sum_{h\in\text{festive}}w_h$.

*Departure on calendar days.* The departure feature of §2.7 must be measured on the calendar-free point
$\hat y-\text{overlay}$. Otherwise a known festive dip looks like an over-reaction, and the location term
pushes the interval back up towards the ordinary norm. `uncertainty.departure` does this whenever the frame
carries an `overlay` column.

## 3. Established methods used (with references)

| Method | Where | Reference |
|---|---|---|
| Static empirical quantiles by regime × band (Part I §13) | `static_empirical` | `revenue_forecast.ipynb` cells 66–67 |
| Split conformal prediction | `split_conformal` | Vovk, Gammerman & Shafer (2005) *Algorithmic Learning in a Random World*; Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018) JASA 113:1094 |
| Non-exchangeable (weighted) conformal | `split_conformal_decay`, `struct_conformal_decay` | Barber, Candès, Ramdas & Tibshirani (2023) Ann. Statist. 51:816 |
| Adaptive conformal inference | `aci_band`, `aci_regime`, `*_aci` | Gibbs & Candès (2021) NeurIPS; Zaffran et al. (2022) ICML (AgACI, time series) |
| Online quantile tracking (conformal P control) | `qtrack_band` | Angelopoulos, Candès & Tibshirani (2023) NeurIPS "Conformal PID control" |
| Scale-normalised / studentised conformal | `series_scale_conformal`, `error_scale_conformal` | Lei et al. (2018) §5.2 (locally weighted conformal); Papadopoulos et al. (2008) |
| Linear quantile regression | `quantreg`, `quantreg_dep` | Koenker & Bassett (1978) Econometrica 46:33; Gibbs, Cherian & Candès (2023) arXiv:2305.12616 |
| Multiplicative heteroscedasticity (log-absolute-residual regression) | inside `struct` | Harvey (1976) Econometrica 44:461 |
| Fenton–Wilkinson lognormal-sum approximation | `fenton_wilkinson` | Fenton (1960) IRE Trans. Commun. Syst. 8:57 |
| Ledoit–Wolf covariance shrinkage | `fw_ledoit_wolf*` | Ledoit & Wolf (2004) J. Multivariate Anal. 88:365 |
| Winkler interval score; proper scoring | `add_interval_scores` | Winkler (1972) JASA 67:187; Gneiting & Raftery (2007) JASA 102:359 |
| Circular block bootstrap of paired differences | `paired_bootstrap` (via `protocol.block_bootstrap_means`) | Politis & Romano (1992) |

Prior art in this project, built upon here:

- Part I §13–15 (static quantiles, window log ratios, calendar-weight draws for festive days).
- `fleet_behaviour.ipynb` cell 13. It found weekday-specific dispersion (within-weekday CV from 6.9% to 11.4%),
  which motivates the weekday scale term. It also found a heavy right tail of RPH and recommended asymmetric
  intervals, which is why the scores here are signed and the tails are calibrated separately.
- `fleet_behaviour.ipynb` cell 17 (weekday-only RPH model) and the AI-insight baselines of
  `daily_dashboard.ipynb` cells 44–46. They found that the mean of the same weekday over 3 weeks is a strong
  baseline (MAPE 7.8%). The departure-from-norm feature of §2.7 is the same construct, used as a conditioning
  variable.
- `daily_dashboard_calculations.md` §5.4 ("amounts, not finished rates"). Totals are computed from additive
  quantities (pounds), never as sums of daily rates or of daily bounds.

## 4. Invented techniques

### 4.1 Structured heteroscedastic pooled conformal (`struct_conformal`)

**Statement.** Location $m_r$ is the past median log error of regime $r$. The scale comes from a Harvey-type
regression on log absolute deviations:

$$\ln\big(|e_i-m_{r_i}|+\delta\big)=\sum_{d}\gamma_d\mathbf 1\{\mathrm{wd}_i=d\}+\beta_{r_i}\ln h_i+\eta_i ,
\qquad \hat\sigma_i=\exp(\cdot).$$

Each weekday has its own level, the rest-day Wednesday among them, and each regime has its own growth with
horizon. The scores $z_i=(e_i-m_{r_i})/\hat\sigma_i$ are pooled over **all horizons and weekdays of a regime**.
The bounds are $m_r+\hat\sigma_j\,[z_{\rm lo},z_{\rm hi}]$, conformal order statistics of the pooled $z$.

**Derivation.** If $e_i-m_r=\sigma_i\varepsilon_i$ with $\varepsilon_i$ i.i.d., then
$\ln|e_i-m_r|=\ln\sigma_i+\ln|\varepsilon_i|$. OLS recovers $\ln\sigma_i$ up to the constant
$\kappa=\mathbb E\ln|\varepsilon|$. That constant cancels, because the bounds are quantiles of the same
standardised scores. The log compresses heavy tails: $\ln|t_\nu|$ has all moments, so the fit is not driven by
the swap days.

**Why it should help.** (i) The width follows the measured weekday dispersion. By properness (§2.1), matching
widths to conditional scales lowers the expected score, and the gain is largest on Saturdays and Sundays,
which have high revenue and low log scale. (ii) Pooling raises each quantile's sample from one regime × band
cell to the whole regime, about four times as many points. The variance of $\hat q_p$ is
$p(1-p)/(nf^2)$, so its SE halves. The price is one assumption: the standardised shape is common to all
horizons of a regime.

### 4.2 Departure-conditioned structured conformal, with a norm-centred rest day (`dep_struct_conformal`, `norm_struct_conformal`)

**Statement.** The location becomes $\mu_i=a_r+b_r\,\mathrm{dep}_i$. The coefficients come from a least-absolute-
deviation (median) regression per regime on past errors, refitted at every origin. The scale is the §4.1 model
fitted to $|e-\mu|$, optionally with $|\mathrm{dep}|$ as an extra regressor. The scores are pooled per regime as
in §4.1. In `norm_struct_conformal` the rest-day slope is **fixed at $b_{\rm Wed}=-1$**. The Wednesday interval
is then centred on the median of the last four Wednesdays, and the model's Wednesday point drops out entirely:
$e-b\,\mathrm{dep}=\ln R-N_o$.

**Derivation.** §2.7 gives $\mathbb E[e\mid\mathrm{dep}]=-\lambda\,\mathrm{dep}$ with $\lambda$ the over-reaction
share of the model's departures. LAD estimates $-\lambda$ robustly, unaffected by swap-day outliers. The
calibrator stays **model-agnostic and self-correcting**. If a better engine already shrinks towards the norm,
its residual departures are signal, $\hat b\to0$, and the method reduces to §4.1.

**Why fix $b=-1$ on rest days (abductive step, stated as such).** The LAD slope for Wednesdays is learned from
very few spike episodes (the first is 22 Apr 2026), so it is attenuated towards 0 in the early sample. The rest
day is close to stationary around a norm, so §2.7 gives $\lambda\to1$ there. This variant was introduced *after*
`dep_struct_conformal` was seen to under-cover Wednesdays on the tune fold. It is one of three variants tried
after the first look, and §7 weighs it accordingly.

### 4.3 Structured-covariance Fenton–Wilkinson with pooled studentised calibration (`fw_struct_pooled`)

**Statement.**

1. *Estimate* $\Sigma$ under the structure of §2.8,
   $\Sigma_{hk}=A_c+B_c\min(h,k)+\mathbf 1\{h=k\}D_{\mathrm{wd}(h)}$, with pair classes
   $c\in\{\text{WW},\text{RR},\text{WR}\}$ (working–working, rest–rest, mixed). Centre the errors at the
   regime median and winsorise them at 4 robust SDs. Fit $(A_c,B_c)$ by least squares of all matured
   within-origin cross-products $e_he_k$ on $[1,\min(h,k)]$. Set $D_d$ to the excess of the weekday's mean
   square over $A+B\bar h_d$, and clip eigenvalues for positive semidefiniteness.
2. *Moment-match* every window by Fenton–Wilkinson, giving a location $\ell_W$ and scale $s_W$ for
   $\ln(A_W/F_W)$.
3. *Studentise and pool.* For every matured past window of every configured length, form
   $z=(\ln(A/F)-\ell_W)/s_W$ with that origin's own point path. Pool the $z$ over windows and origins, and set
   the bounds to $\ell_W+s_W[z_{\rm lo},z_{\rm hi}]$ using conformal order statistics of the pooled $z$.

`fw_struct_pooled_dep` adds the location $\mu_h$ of §4.2.

**Derivation and why it should help.** Step 1 uses every matured error pair rather than complete windows only.
Step 2 maps the covariance to any window and any revenue weighting, including the official windows, months
with Wednesdays and the 31 days of January. On its own it inherits the Gaussian assumption, and the residuals
have excess kurtosis near 30. Step 3 repairs the shape and any constant misscaling non-parametrically. It needs
only that the *standardised* log ratio has a common law across windows. That is the property FW is designed to
deliver, because it absorbs the window's length, horizon and weights into $(\ell_W,s_W)$. Pooling the 8 window
types multiplies the calibration sample by up to 8, though the windows are correlated, so the effective gain is
smaller.

### 4.4 Zero-centre scores (`*_zc`): centre with the past bias, but do not carry it forward

**Statement.** Scores are still standardised as $z=(e-\hat\mu)/\hat\sigma$, with $\hat\mu$ including the regime
intercept $a_r$ (the past median error). The issued interval, however, is
$(\hat\mu-a_r)+\hat\sigma[z_{\rm lo},z_{\rm hi}]$. The departure term stays; the past constant bias is dropped.
The totals analogue (`fw_struct_pooled_dep_zc`) does the same in the Fenton–Wilkinson location.

**Derivation.** The bound is $q=\mathbb E$-optimal for the next error only if the intercept is persistent. If
$a_{r,t}$ follows a process with autocorrelation $\phi$ at the relevant lag, the best predictor of the next
intercept is $\phi\,\hat a_r$. Carrying $\hat a_r$ in full is optimal only at $\phi=1$, and dropping it is
optimal at $\phi\le0$. The diagnostic of §2.6, measured before any calibrator was run, gave a correlation of
$-0.22$ between past and future bias on working days. **Caveat:** this variant was added after a later
diagnostic (§5.2) showed that carrying the past median *raised* the point MAE of the calibrated median, from
£550 to £631 for the incumbent. It is therefore post hoc, and §6 checks it against a falsifiable prediction.

### 4.5 Departure on the calendar-free point

This follows from §2.9 and is a one-line rule. On overlay days, measure the departure as
$\hat y-\text{overlay}-N_o$. Without it, a 0.5× festive dip would read as a $-0.69$ over-reaction, and the
working-day slope ($\hat b\approx-0.4$) would pull the interval about $+0.28$ back towards the ordinary norm.

## 5. Experiments and results

All numbers below come from the saved outputs in `exports/revenue_forecast/engine/scratch/S6/`
(`daily_summary.csv`, `daily_summary_zc.csv`, `daily_bootstrap_tune.csv`, `daily_bootstrap_zc.csv`,
`totals_summary*.csv`, `totals_bootstrap*.csv`, `festive_*.csv`, `replay_equivalence.csv`). The scripts are
`run_daily.py`, `run_zc.py`, `run_totals.py`, `run_totals_zc.py` and `run_festive.py`. Every model's
early+tune backtest is the stream (37 origins). Calibrators see only errors whose target is no later than the
origin being scored. Bootstrap intervals are the harness's circular block bootstrap of paired per-origin mean
interval scores (block 6, 2,000 resamples, seed 20261224). Negative differences are better than static.

**Causality check.** For five calibrators (static, ACI, QT, `norm_struct_conformal`, the composite) and three
tune origins (4 Apr, 27 Jun, 19 Sep), the deployment path `fit(errors of origins < o, now=o).predict(rows of o)`
reproduces the sequential stream record with maximum absolute log difference **0.0**
(`replay_equivalence.csv`).

**Point-forecast candidates.** None are registered. S6 is model-agnostic and adds no point-forecast model to
the registry, so there are no tune/early/festive MAE rows of its own. The point-forecast implications are in §5.2.

### 5.1 Daily intervals: incumbent (`sarimax_airline_x`)

Coverage in %; Winkler score in £ per day (mean over rows); diff = paired per-origin difference against causal
static empirical with 90% block-bootstrap interval. Tune is the headline; early (12 origins, cold start) and all
(37) are secondary.

| calibrator | cov work | cov Wed | below/above work | below/above Wed | Winkler £ | work | Wed | diff vs static [90%] | early cov work/Wed | early Winkler | all cov work/Wed | all Winkler |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Part I in-sample static (**not causal**) | 79.9 | 78.7 | 10.1 / 10.1 | 10.7 / 10.7 | 2,556 | 2,669 | 1,864 |  |  |  |  |  |
| static_empirical (a) | 80.1 | 70.7 | 14.3 / 5.6 | 22.0 / 7.3 | 3,017 | 3,060 | 2,748 | 0 | 75.9 / 65.3 | 2,524 | 78.7 / 68.9 | 2,857 |
| split_conformal (b) | 81.4 | 76.0 | 13.4 / 5.2 | 18.7 / 5.3 | 3,149 | 3,076 | 3,604 | +133 [+34, +255] | 80.4 / 73.6 | 2,515 | 81.1 / 75.2 | 2,944 |
| split_conformal_decay (b, H=56 d) | 81.0 | 83.3 | 13.4 / 5.6 | 14.0 / 2.7 | 3,385 | 3,082 | 5,257 | +369 [+162, +602] | 80.2 / 75.0 | 2,536 | 80.7 / 80.6 | 3,110 |
| aci_band γ=0.005 (c) | 86.1 | 77.3 | 7.1 / 6.8 | 18.7 / 4.0 | 3,058 | 2,864 | 4,257 | +42 [−196, +277] | 79.7 / 73.6 | 2,620 | 84.0 / 76.1 | 2,916 |
| aci_band γ=0.02 (c) | 76.4 | 78.0 | 14.1 / 9.5 | 18.7 / 3.3 | 3,789 | 3,526 | 5,412 | +773 [+140, +1,451] | 78.8 / 72.2 | 2,640 | 77.2 / 76.1 | 3,417 |
| aci_band γ=0.05 (c) | 69.6 | 77.3 | 17.1 / 13.3 | 18.7 / 4.0 | 3,991 | 3,872 | 4,730 | +975 [+119, +1,983] | 71.2 / 70.8 | 2,640 | 70.1 / 75.2 | 3,553 |
| aci_regime (c, multi-horizon) | 76.5 | 75.3 | 14.7 / 8.8 | 20.0 / 4.7 | 3,773 | 3,577 | 4,983 | +756 [+12, +1,469] | 72.5 / 72.2 | 2,683 | 75.2 / 74.3 | 3,420 |
| qtrack_band (c') | 83.4 | 66.0 | 7.8 / 8.9 | 25.3 / 8.7 | 3,192 | 3,322 | 2,387 | +175 [−92, +401] | 77.3 / 62.5 | 2,701 | 81.4 / 64.9 | 3,033 |
| series_scale_conformal (d) | 76.1 | 76.7 | 16.5 / 7.4 | 18.0 / 5.3 | 6,039 | 3,262 | 23,168 | +3,023 [+296, +6,404] | 59.5 / 69.4 | 2,544 | 70.7 / 74.3 | 4,906 |
| error_scale_conformal (d') | 76.5 | 79.3 | 14.6 / 8.9 | 18.0 / 2.7 | 3,842 | 3,065 | 8,634 | +826 [+142, +1,569] | 75.5 / 77.8 | 2,773 | 76.2 / 78.8 | 3,495 |
| quantreg (e) | 78.5 | 73.3 | 15.2 / 6.3 | 20.0 / 6.7 | 3,059 | 3,122 | 2,671 | +42 [−41, +149] | 64.9 / 63.9 | 3,025 | 74.1 / 70.3 | 3,048 |
| quantreg_dep (e + departure) | 78.7 | 68.7 | 12.4 / 8.9 | 25.3 / 6.0 | 3,122 | 2,772 | 5,286 | +106 [−415, +741] | 60.1 / 55.6 | 3,225 | 72.7 / 64.4 | 3,156 |
| struct_conformal (§4.1) | 80.5 | 73.3 | 13.8 / 5.6 | 20.7 / 6.0 | 2,949 | 3,022 | 2,498 | −67 [−150, +8] | 80.4 / 75.0 | 2,562 | 80.5 / 73.9 | 2,823 |
| struct_conformal_decay | 78.7 | 72.0 | 14.8 / 6.5 | 22.7 / 5.3 | 3,106 | 3,026 | 3,602 | +90 [−75, +291] | 80.0 / 75.0 | 2,550 | 79.1 / 73.0 | 2,926 |
| struct_aci | 76.3 | 76.7 | 14.7 / 9.0 | 18.7 / 4.7 | 3,626 | 3,482 | 4,516 | +610 [+11, +1,229] | 73.0 / 70.8 | 2,787 | 75.2 / 74.8 | 3,354 |
| dep_struct_conformal (§4.2) | 81.1 | 70.0 | 14.3 / 4.6 | 24.0 / 6.0 | 2,758 | 2,741 | 2,867 | −258 [−470, −64] | 80.2 / 69.4 | 2,834 | 80.8 / 69.8 | 2,783 |
| dep_struct_aci | 77.3 | 74.7 | 14.1 / 8.6 | 21.3 / 4.0 | 4,785 | 3,167 | 14,762 | +1,768 [−49, +4,082] | 73.6 / 69.4 | 3,107 | 76.1 / 73.0 | 4,240 |
| norm_struct_conformal (§4.2, b_Wed=−1) | 81.9 | 76.7 | 13.6 / 4.4 | 14.7 / 8.7 | 2,721 | 2,803 | 2,213 | −296 [−529, −112] | 80.2 / **54.2** | 2,550 | 81.4 / 69.4 | 2,665 |
| dep_struct work + split_conformal Wed | 81.1 | 76.0 | 14.3 / 4.6 | 18.7 / 5.3 | 2,861 | 2,741 | 3,604 | −155 [−362, +61] | 80.2 / 73.6 | 2,513 | 80.8 / 75.2 | 2,748 |
| dep_struct work + norm Wed | 81.1 | 76.7 | 14.3 / 4.6 | 14.7 / 8.7 | 2,667 | 2,741 | 2,213 | −350 [−578, −161] | 80.2 / **54.2** | 2,541 | 80.8 / 69.4 | 2,626 |
| split_conformal_zc (§4.4) | 84.3 | 78.0 | 8.0 / 7.7 | 16.0 / 6.0 | 2,819 | 2,807 | 2,890 | −198 [−526, +72] | 86.0 / 73.6 | 2,061 | 84.9 / 76.6 | 2,573 |
| struct_conformal_zc (§4.4) | 83.1 | 78.0 | 9.3 / 7.6 | 14.0 / 8.0 | 2,732 | 2,819 | 2,200 | −284 [−595, −13] | 85.4 / 65.3 | 2,134 | 83.9 / 73.9 | 2,538 |
| **dep_struct_zc** (§4.2 + §4.4) | **84.5** | **77.3** | 6.4 / 9.1 | 14.7 / 8.0 | **2,527** | 2,582 | 2,188 | **−490 [−926, −131]** | 84.5 / 65.3 | 2,128 | 84.5 / 73.4 | 2,397 |

Regime-specific paired differences (incumbent, tune; £ Winkler per day, 90% interval):

| calibrator | working days | Wednesdays |
|---|---|---|
| struct_conformal | −38 [−91, +8] | −250 [−562, +12] |
| dep_struct_conformal | −319 [−517, −156] | +119 [−241, +542] |
| norm_struct_conformal | −257 [−438, −108] | −535 [−1,266, +82] |
| dep_struct work + norm Wed | −319 [−501, −151] | −535 [−1,244, +95] |
| struct_conformal_zc | −241 [−528, +3] | −548 [−1,132, −39] |
| dep_struct_zc | −478 [−911, −121] | −560 [−1,175, −59] |
| split_conformal_zc | −253 [−585, +14] | +141 [−248, +550] |
| aci_band | +466 [−34, +1,023] | +2,664 [+969, +4,530] |

Coverage by horizon band (incumbent, tune) for the main rules: static covers working days 80/83/82/77% (h 1–7 /
8–14 / 15–28 / 29–43) and Wednesdays 80/72/68/68%. `dep_struct_conformal` covers working days 83/83/81/79% and
Wednesdays 76/76/70/64%. `norm_struct_conformal` covers working days 84/84/83/79% and Wednesdays 80/76/70/82%.
ACI γ=0.02 covers working days 85/81/75/71%. Its long horizons are under-covered because their feedback is the
most delayed. See `daily_coverage_by_band_tune.csv`.

### 5.2 Daily intervals: the other model streams (tune)

Cell = coverage work / Wed (%); Winkler £ (diff vs that model's static; * = 90% interval excludes 0).

| calibrator | ets_damped_adj_overlay | ets_damped | weekday_median_4w | seasonal_naive |
|---|---|---|---|---|
| static_empirical | 78.5/69.3; 2,931 (+0) | 84.9/75.3; 2,587 (+0) | 87.5/75.3; 2,726 (+0) | 82.4/70.0; 3,453 (+0) |
| split_conformal | 80.0/76.7; 3,081 (+151*) | 86.4/86.0; 2,712 (+125*) | 89.1/86.7; 2,854 (+128*) | 83.9/78.7; 3,587 (+134*) |
| aci_band | 79.1/77.3; 3,864 (+933*) | 72.1/87.3; 3,571 (+984*) | 76.6/84.7; 3,658 (+931*) | 77.6/82.0; 4,594 (+1,140*) |
| aci_band γ=0.005 | 83.4/77.3; 3,654 (+724*) | 84.4/87.3; 2,846 (+259*) | 87.4/86.0; 3,042 (+316*) | 83.5/80.0; 4,256 (+803*) |
| qtrack_band | 88.3/65.3; 4,132 (+1,201*) | 79.9/80.7; 11,604 (+9,017*) | 86.8/83.3; 3,457 (+730*) | 84.4/67.3; 4,331 (+878*) |
| series_scale_conformal | 74.7/78.0; 7,740 (+4,809*) | 80.0/87.3; 5,490 (+2,903*) | 78.9/84.0; 5,976 (+3,249*) | 80.1/78.7; 7,006 (+3,553*) |
| quantreg | 76.9/71.3; 3,011 (+80*) | 78.8/81.3; 2,659 (+72) | 81.2/76.7; 2,713 (−14) | 80.3/72.7; 3,511 (+58*) |
| struct_conformal | 78.8/74.7; 2,827 (−104*) | 88.4/82.0; 2,584 (−3) | 88.3/76.7; 2,752 (+26) | 83.8/77.3; 3,437 (−16) |
| dep_struct_conformal | 76.6/70.7; 2,758 (−173*) | 86.3/77.3; 2,507 (−80*) | 88.3/76.7; 2,752 (+26) | 82.7/75.3; 2,966 (−488*) |
| norm_struct_conformal | 78.5/76.7; 2,779 (−152*) | 86.1/76.7; 2,513 (−73*) | 88.3/76.7; 2,752 (+26) | 83.9/76.7; 2,823 (−631*) |
| dep_struct work + norm Wed | 76.6/76.7; 2,725 (−206*) | 86.3/76.7; 2,521 (−66*) | 88.3/76.7; 2,752 (+26) | 82.7/76.7; 2,783 (−670*) |
| struct_conformal_zc | 79.8/80.0; 2,787 (−143) | 82.4/83.3; 2,674 (+87) | 87.1/83.3; 2,626 (−101) | 81.8/78.7; 3,306 (−147) |
| dep_struct_zc | 81.0/76.7; 2,727 (−203) | 78.6/82.0; 2,689 (+102) | 87.1/83.3; 2,626 (−101) | 82.2/82.0; 2,786 (−667*) |
| split_conformal_zc | 79.6/80.7; 3,001 (+70) | 77.6/88.7; 2,955 (+368*) | 86.5/90.0; 2,702 (−25) | 81.4/80.7; 3,419 (−34) |

Across all 5 streams on tune, every feedback-adaptive variant is **significantly worse** than static: ACI at
γ = 0.005, 0.02 and 0.05, per regime, quantile tracking, decay-weighted split conformal, and both scale
normalisations. The count is 4 or 5 of 5 streams for each. ACI's score rises monotonically with γ in every
stream. The departure-conditioned family (`dep_struct_conformal`, `norm_struct_conformal`, the composite) is
**significantly better** on 4 of 5 streams. The exception is weekday_median_4w, whose departure is
identically zero because its point *is* the weekday norm. Applying the frozen rule (plan step 6) on tune picks
`dep_struct_zc` for the incumbent, the dep + norm composite for ETS-overlay and seasonal naive,
`static_empirical` for ETS-damped and `struct_conformal_decay` for weekday_median_4w.

**Point-forecast side effect.** The calibrated median $e^{\hat y+\text{mid}}$ is causal and can be scored as a
point forecast (tune MAE, `calibrated_median_mae.csv`). For the incumbent: raw £550.2; static (carries the past
median) £631.0; `dep_struct_zc` (departure shrinkage, no intercept) **£528.2**. For seasonal naive: £627.7 →
£557.2. For ETS-overlay: £559.6 → £558.7. For weekday_median_4w the static median helps (£563.8 → £536.0), and
for ETS-damped too (£567.3 → £541.6). For reference, the equal-weight log combination
`protocol.combine([sarimax_airline_x, weekday_median_4w])` scores tune MAE £505.6 against £550.2, early £447.2
against £429.7, and festive £662.4 against £703.1.

### 5.3 Window totals (tune, 25 origins × 8 windows = 200 window-forecasts per model)

Incumbent (`sarimax_airline_x`):

| totals method | coverage | Winkler £ | rel. width | diff vs Part I empirical [90%] |
|---|---|---|---|---|
| empirical (Part I, per-window log-ratio quantiles) | 79.0% | 21,673 | 0.265 | 0 |
| path bootstrap | 77.5% | 22,839 | 0.270 | +1,166 [−49, +2,443] |
| FW diagonal (independence) | 59.5% | 25,555 | 0.183 | +3,882 [−2,247, +10,198] |
| FW Ledoit–Wolf | 80.0% | 23,634 | 0.314 | +1,961 [+726, +3,276] |
| FW Ledoit–Wolf + pooled studentisation | 82.0% | 21,504 | 0.306 | −169 [−1,031, +833] |
| FW structured (Gaussian) | 81.5% | 21,270 | 0.314 | −403 [−2,294, +931] |
| FW structured + pooled studentisation (§4.3) | 86.0% | 19,585 | 0.321 | −2,089 [−5,963, +962] |
| … + departure location | 85.5% | 16,300 | 0.267 | −5,373 [−11,527, −680] |
| … + zero centre (no departure) | 91.0% | 15,864 | 0.305 | −5,809 [−14,505, +387] |
| **… + departure location + zero centre** | **91.5%** | **12,414** | 0.257 | **−9,259 [−18,788, −1,765]** |
| sum of daily bounds (static daily) | 93.5% | 22,963 | 0.452 | +1,290 [−6,809, +7,719] |
| sum of daily bounds (norm_struct daily) | 95.5% | 20,666 | 0.435 | −1,007 [−10,793, +6,614] |

Coverage by window (incumbent; h 1–7, 8–14, 15–21, 22–28, 29–35, 36–42, 1–12, 13–43):

- Part I empirical: 68, 84, 88, 84, 80, 68, 84, 76%.
- FW structured pooled: 88, 88, 88, 84, 84, 84, 88, 84%.
- … + departure: 88, 84, 84, 84, 88, 84, 84, 88%.
- … + departure + zero centre: 88, 92, 84, 88, 84, 84, 84, 84%.
- FW diagonal: 60, 68, 68, 60, 56, 60, 64, 40%.

Other streams:

- **ETS-overlay.** Empirical 75.5% / £19,074. FW structured pooled 80.0% / £17,742, −1,333 [−3,007, +166].
  … + departure 79.5% / £17,389, −1,686 [−4,112, +695]. … + departure + zero centre 86.0% / £16,033, −3,042
  [−8,541, +1,650]. Ledoit–Wolf 79.0% / £21,059, +1,985 [+315, +4,270]. Diagonal 65.5%.
- **weekday_median_4w.** Empirical 85.5% / £15,293. FW structured 86.5% / £15,210, −83. FW structured pooled
  92.5% / £16,278, +985 [−111, +1,927]. Zero centre 92.5% / £15,399, +107.

### 5.4 Festive overlay uncertainty (g)

*Root-sum-square against exact convolution* (`festive_rss_check.csv`). The calibration errors are the
incumbent's early+tune errors. Measured under the exact convolution, the RSS interval covers 78.9–79.7% on
working days and 79.1–80.6% on Wednesdays, for overlay SDs from 0.05 to 0.8. The largest deviation from 80% is
1.1 pp, so the cheap rule is adequate.

*Between-season dispersion* (`festive_season_effects.csv`). The festive working-day log effect, against the
same weekday over 24 Nov–21 Dec, was +0.024 in 2023 (Uber, about 7 drivers, within-season SD 0.68), −0.419 in
2024 (Uber, about 27 drivers) and −0.534 in 2025 (Bolt). Christmas Day and 1 Jan (peak) were −2.36, +0.41 and
−1.21. The 2025 festive Wednesdays were +1.01 against ordinary Wednesdays (about 2.7×). So
$\hat\tau_{\rm work}=0.295$ over three seasons, or 0.081 over 2024–2025, and $\hat\tau_{\rm peak}=1.39$ or
1.15. The peak figure is dominated by the 2023 fleet of about 7 drivers (£12 on Christmas Day 2023).

*Festive-fold check* (`festive_fold_check.csv`). The 19 Dec 2025 incumbent forecast carries no calendar
information, because no festive day lies in its training window. The calibrators are fitted on early+tune
errors, so this is a transfer check, not a causal one. A pseudo-overlay comes from the Uber seasons alone (mean
effect, working days −0.198 and peak −0.979). Its predictive SD is $\hat\tau\sqrt{1+1/2}$: 0.384 for working
days and 2.40 for peak days.

| calibrator | variant | festive days (14) | festive working + peak (12) | festive Wednesdays (2) | ordinary 5–31 Jan (29) |
|---|---|---|---|---|---|
| static_empirical | no overlay | 0% (£10,753) | 0% | 0% | 82.8% (£1,547) |
| static_empirical | overlay effect only | 14.3% (£4,792) | 16.7% | 0% | 82.8% |
| static_empirical | effect + predictive SD | 78.6% (£6,951) | 83.3% | 50% | 82.8% |
| norm_struct_conformal | no overlay | 0% (£11,668) | 0% | 0% | 79.3% (£1,681) |
| norm_struct_conformal | effect + predictive SD | 64.3% (£7,207) | 66.7% | 50% | 79.3% |

The overlay SD restores festive coverage from 14% to 79%. The Winkler score in pounds nevertheless rises from
£4,792 to £6,951, because the peak-day SD of 2.40, inflated by the tiny 2023 fleet, makes the peak-day upper
bounds about 20 times the point.
