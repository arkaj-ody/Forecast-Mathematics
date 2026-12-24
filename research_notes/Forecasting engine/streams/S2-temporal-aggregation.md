---
title: "S2 - Temporal aggregation and smoothing families (hypothesis H2)"
type: stream-notes
stream: S2-temporal
hypothesis: H2
created: 2026-12-24
module: forecast_engine/candidates/temporal.py
backtests: exports/revenue_forecast/engine/backtests/temporal_*__{tune,early,festive}.csv
scratch: exports/revenue_forecast/engine/scratch/S2/
---

# S2 - Temporal aggregation and smoothing families

**Where things are.** Code: `forecast_engine/candidates/temporal.py` (nine registered candidates, eight calendar-free
bases in `BASES`). Backtests: `exports/revenue_forecast/engine/backtests/temporal_*__{tune,early,festive}.csv`, all
written by `protocol.run_and_save`. Scoreboards and the abductive tables: `exports/revenue_forecast/engine/scratch/S2/`
(`scoreboard_all_folds.csv`, `post_*.csv`, `diagnostics.log`; exploratory tables `explore_*.csv`, produced by the
scratch scripts beside them, are marked *exploratory* wherever they are quoted).

---

## 1 Question and hypothesis

The target is daily dashboard revenue ex VAT, forecast 1-43 days ahead from a Saturday origin, scored by daily MAE in
pounds, with weekly totals and month totals as secondary grains. The pre-registered stream hypothesis is

> **H2.** Forecasting at weekly grain and disaggregating, or reconciling daily with weekly forecasts, lowers the
> weekly-total MAE without raising the daily MAE by more than 2 %. *Falsified if* the weekly-total MAE is not lower,
> or the daily MAE rises by more than 2 %.

Breadth first, the question decomposes into three sub-questions, each of which this stream answers separately:

1. **Level.** Is the level and trend of revenue estimated more accurately from weekly totals than from daily values?
2. **Shape.** How should a weekly forecast be split into days, and how precise is the split?
3. **Coherence.** When a daily and a weekly forecast disagree, how should they be reconciled, and should they be
   forced to agree at all?

A fourth question arose by abduction during the work: *is the gain from aggregation, or from the smoothing family
used at the aggregate level?* It is answered by holding the smoothing family fixed and changing only the grain.

## 2 First principles and derivations (deduction)

### 2.1 A working model of the series

Write $y_t=\log R_t$ for log revenue on day $t$, $d(t)\in\{0,\dots,6\}$ for its weekday, and decompose

$$
y_t=\ell_t+s_{d(t),t}+u_t ,
$$

where $\ell_t$ is a slowly moving level (with a drift, since revenue roughly doubled during 2026), $s_{d,t}$ a slowly
moving weekly profile, and $u_t$ the day-level deviation. Three empirical facts govern everything below:

* $u_t$ is **heteroscedastic by weekday**. On the robustly de-seasonalised series, the robust standard deviation of
  $u_t$ is about 0.07 on working days and 0.28 on Wednesdays (0.10 and 0.53 by the plain SD) at the last tune origin
  (`diagnostics.log`). Wednesday, the rota rest day, is worth ~1.4 % of the week, so its *logarithm* is very noisy.
* $u_t$ is **heavy-tailed** and partly made of **rota swaps**: in some weeks the rest day moves (for example 20-22 Apr
  2026: Monday share 4.9 %, Wednesday share 13.9 %, against typical 12 % and 1.4 %). A swap moves revenue between days
  of one week; it barely moves the week.
* $u_t$ is nearly uncorrelated across days: autocorrelations at lags 1-6 are 0.04, -0.14, 0.00, -0.02, -0.05, -0.07.

### 2.2 Aggregation annihilates the weekly cycle and averages the noise

Take origin-aligned blocks $B_k$ of seven consecutive days (the last ends at the forecast origin, so the future blocks
are exactly the harness's weekly-total windows $h=1\text{-}7, 8\text{-}14,\dots$). With $\ell$ constant inside a
week and profile shares $p_d=e^{s_d}/\sum_j e^{s_j}$,

$$
W_k=\sum_{t\in B_k}R_t=e^{\ell_k}\Big(\sum_j e^{s_j}\Big)\sum_{d}p_d\,e^{u_{d}}
\quad\Longrightarrow\quad
\log W_k=\ell_k+c+\underbrace{\log\sum_d p_d e^{u_d}}_{\varepsilon_k},
\qquad
\varepsilon_k=\sum_d p_d u_d+O(u^2).
$$

Every block contains each weekday once, so the profile collapses to the constant $c$: **the weekly cycle is
annihilated** (removed exactly, not estimated). The noise becomes a *share-weighted* average with variance

$$
\operatorname{Var}\varepsilon_k\approx p^{\top}\Sigma_u\,p,\qquad \Sigma_u=D R D,\;D=\operatorname{diag}(\sigma_d),\;R_{ij}=\rho_{|i-j|}.
$$

In the textbook case of equal shares and equal variances this is
$\frac{\sigma^2}{7}\big[1+2\sum_{j=1}^{6}(1-\tfrac{j}{7})\rho_j\big]$. Here it gives (19 Sep 2026, robust
$\sigma_d$, empirical $\rho_j$):

| statistic of a 7-day block | weight on Wednesday | theoretical noise variance | empirical noise variance $r$ (variogram) |
|---|---|---|---|
| one working day (no aggregation) | - | 0.00509 | - |
| arithmetic total, $\log\sum R_t$ | $p_{\rm Wed}\approx0.014$ | **0.00073** | **0.0025** (0.0014 at 6 Nov) |
| geometric mean, $\frac17\sum\log R_t$ | $1/7$ | 0.00199 | 0.0060 (0.0074 at 6 Nov) |
| GLS log mean, weights $\propto1/\sigma_d^2$ | 0.010 | 0.00080 (independence) | 0.0015 (0.0019 at 6 Nov) |

The empirical column comes from the multi-lag variogram $V(L)=\operatorname{Var}(x_k-x_{k-L})=2r+Lq$ of each block
statistic, fitted over $L=1..6$; $r$ is the measurement-noise variance of the weekly level and $q$ its innovation
variance ($q\approx0.0014$ for all three statistics, as it must be: they measure the same level). The empirical
noise exceeds the robust theory because it includes the heavy tails the robust $\sigma_d$ discard.

Three deductions follow.

1. **Variance reduction.** The arithmetic total observes the level with about one-seventh of a single day's variance:
   the Kish effective number of days is $1/\sum p_d^2=5.94$, and the slightly *negative* lag-2 autocorrelation
   deflates the variance by a further factor 0.83.
2. **The arithmetic total, not the geometric mean.** On the log scale the geometric mean gives the noisy Wednesday
   weight 1/7; the arithmetic total gives it its share, 0.014. The geometric mean is 2.4-5.3 times noisier.
3. **Near-efficiency.** The generalised-least-squares level estimator would weight days by $1/\sigma_d^2$. Because the
   low-revenue day is exactly the high-log-variance day, the arithmetic total's weights are already close to the GLS
   weights (Wednesday 0.014 against 0.010): its efficiency is $0.00080/0.00088=91\%$ under independence. Aggregation in pounds is therefore an
   almost free, almost optimal level estimator, and it is **swap-neutral**: a transfer $\delta$ from day $a$ to day $b$
   leaves $W$ unchanged, whereas the daily log model sees shocks $\log(1-\delta/R_a)$ and $\log(1+\delta/R_b)$; with
   $R_b$ a Wednesday ($0.014W$) and $\delta=0.1W$ the second is $\log 8.1\approx2.1$.

### 2.3 How much does a more precise level buy at 43 days?

Treat the weekly log level as a local level observed with noise: $x_k=\mu_k+e_k$, $\mu_k=\mu_{k-1}+\delta+\eta_k$,
$\operatorname{Var}e=r$, $\operatorname{Var}\eta=q$, signal-to-noise ratio $\lambda=q/r$. The steady-state Kalman gain
and filtered variance are

$$
K=\frac{-\lambda+\sqrt{\lambda^2+4\lambda}}{2},\qquad P^{+}=K r,
$$

and the $j$-week-ahead log error variance is $P^{+}+jq+j^{2}\operatorname{Var}\hat\delta$. With the arithmetic total
($r=0.0025$, $q=0.0014$, $\lambda=0.55$) $K=0.52$ and $\sqrt{P^+}=0.036$; with the geometric mean ($r=0.0060$,
$\lambda=0.23$) $K=0.38$ and $\sqrt{P^+}=0.048$. A quarter less level error, but at the average forecast distance of
3.5 weeks the accumulated innovation $jq=0.0049$ is already four times $P^+$, and the drift term
$j^2\operatorname{Var}\hat\delta$ (with $\operatorname{Var}\hat\delta\approx q/n\approx5\times10^{-5}$ for $n=30$ weeks,
$0.0017$ at $j=6$) is of the same order. **Deduction:** better level estimation helps mostly at short and middle
horizons; at 4-6 weeks the *drift* decides, which is why the smoothing family (how much drift to extrapolate) matters
as much as the grain.

**Optimal drift weight.** Suppose the future drift $\delta_f$ has prior mean 0 (growth spurts end) and variance
$\tau^2$, and the estimate is $\hat\delta=\delta_f+\eta$ with $\operatorname{Var}\eta=v$. Among forecasts
$\hat\ell+\omega\hat\delta j$ the MSE-optimal weight is the regression coefficient

$$
\omega^{*}=\frac{\operatorname{Cov}(\delta_f,\hat\delta)}{\operatorname{Var}\hat\delta}=\frac{\tau^{2}}{\tau^{2}+v}.
$$

The classical theta method's $\omega=\tfrac12$ is the special case $\tau^2=v$: growth signal as large as its estimation
noise. This motivates both the theta family and the invented horizon-matched theta of section 4.

### 2.4 Disaggregation: the precision of the weekly profile and its optimal window

The daily log forecast error splits exactly into level, shape and day noise:

$$
y_{T+h}-\hat y_{T+h}=(\log W-\log\hat W)+(s_d-\hat s_d)+u_{T+h}.
$$

Let each weekday's log share follow its own local level, $\pi_{d,k}=\mu_{d,k}+e_{d,k}$ with
$\operatorname{Var}e=r_d$, $\operatorname{Var}\Delta\mu=q_d$, $\lambda_d=q_d/r_d$. Estimating $\mu_{d,K}$ by the
mean of the last $n$ blocks has error variance (derivation: write $\mu_{K-i}=\mu_K-\sum_{l<i}\eta_{K-l}$ and sum)

$$
\operatorname{MSE}(n)=\frac{c\,r_d}{n}+q_d\frac{(n-1)(2n-1)}{6n}+j\,q_d ,
$$

with $c=1$ for the mean and $c=\pi/2$ for the median (its Gaussian efficiency is $2/\pi$; under heavy tails and swaps
the median is the more efficient of the two). Setting $\partial\operatorname{MSE}/\partial n=0$ and keeping leading
terms, $-c r_d/n^2+q_d/3=0$, so

$$
n^{*}=\sqrt{3c/\lambda_d}.
$$

This is the "optimal shrinkage" asked for: the window is the shrinkage of the latest week's share towards the
long-run profile (equivalently, a local-level filter with gain $K_d=(-\lambda_d+\sqrt{\lambda_d^2+4\lambda_d})/2$,
whose effective window $(2-K_d)/K_d$ agrees). Estimating $\lambda_d$ by a robust (MAD-based) multi-lag variogram of the
log shares and pooling the six working days gives $\lambda=0.046$ at 19 Sep and $0.042$ at 6 Nov, hence
$n^*=10.2$ and $10.6$ weeks for working days; for Wednesday, whose share drifted from ~3 % to ~1 %, $\lambda=0.37$
and $0.11$, $n^*=3.6$ and $6.6$ weeks. The implied MSE is flat between 8 and 16 weeks (share SD 0.048 at $n=12$,
0.059 at $n=4$ or $n=26$; `diagnostics.log`). This is small beside a single day's noise (0.07), so the
disaggregation costs little, *provided it is robust*: one swap week pulls a mean share by $\sim1/n$ of a 1-2 log-unit
outlier, but leaves a median untouched.

### 2.5 Coherence of medians (a Jensen point)

Daily MAE is minimised by the median of each day. If $W$ and the share $p_d$ are independent and log-symmetric,
$\operatorname{med}R_d=\operatorname{med}W\cdot\operatorname{med}p_d$, and the sum of daily medians is
$\kappa\cdot\operatorname{med}W$ with $\kappa=\sum_d\operatorname{med}p_d$, not 1. In addition the median of a sum of
correlated lognormals exceeds the sum of medians by about $\exp\{(\bar\sigma_d^2-\sigma_W^2)/2\}$ (Fenton-Wilkinson).
So **the MAE-optimal daily forecasts are not coherent with the MAE-optimal weekly forecast**, and reconciliation
should not force medians to add up. Here the effect is negligible: $\kappa=0.9987$ (19 Sep) and $1.0042$ (6 Nov), and
the lognormal factor is $\approx e^{(0.0049-0.0009)/2}=1.002$. The candidates therefore disaggregate with the
un-normalised median log shares and lose nothing measurable.

### 2.6 Temporal-hierarchy reconciliation in closed form

For a weekly period $m=7$ the only aggregation levels that nest within a week are $k\in\{1,7\}$ (7 is prime), so the
THieF hierarchy per week has one week node and seven day nodes, summing matrix $S=[\mathbf 1^\top;I_7]$. With base
forecasts $\hat{\boldsymbol y}=(a,\boldsymbol b^\top)^\top$ in pounds and a diagonal weight matrix
$\Lambda=\operatorname{diag}(\lambda_a,\Lambda_b)$, the WLS reconciliation
$\tilde{\boldsymbol b}=(S^\top\Lambda^{-1}S)^{-1}S^\top\Lambda^{-1}\hat{\boldsymbol y}$ simplifies, by the
Sherman-Morrison identity $(\Lambda_b^{-1}+\mathbf 1\mathbf 1^\top/\lambda_a)^{-1}=\Lambda_b-\Lambda_b\mathbf 1\mathbf 1^\top\Lambda_b/(\lambda_a+\mathbf 1^\top\Lambda_b\mathbf 1)$, to

$$
\boxed{\;\tilde{\boldsymbol b}=\boldsymbol b+\frac{\Lambda_b\mathbf 1}{\lambda_a+\mathbf 1^\top\Lambda_b\mathbf 1}\,\big(a-\mathbf 1^\top\boldsymbol b\big)\;}
$$

The gap between the weekly forecast and the sum of daily forecasts is shared out in proportion to each day's
variance. Three special cases matter:

* **Structural scaling** ($\lambda_a=7$, $\lambda_d=1$): every day receives $1/14$ of the gap in *pounds*, so a
  Wednesday worth £100 receives the same correction as a Saturday worth £6,000. Unusable here.
* **Proportional scaling** ($\lambda_d=c\,b_d$, $\lambda_a=c\,\mathbf 1^\top\boldsymbol b$):
  $\tilde{\boldsymbol b}=\boldsymbol b\,(a+B)/(2B)$ with $B=\mathbf 1^\top\boldsymbol b$. The reconciled total is the
  arithmetic mean of the two totals and the daily profile is preserved. When both bases share one profile this is, to
  first order in $\log(a/B)$, the equal-weight *log* combination of the daily-grain and weekly-grain forecasts:
  candidate `temporal_twoscale_theta`.
* **Variance scaling** (THieF's "var"): $\lambda_d=(b_d\hat\sigma_d)^2$, $\lambda_a=(a\hat\sigma_W)^2$ from in-sample
  one-step residuals: candidate `temporal_thief_wlsv`. A deductive warning: one-step residuals are nearly
  uncorrelated across days, but multi-step errors share the level error and are almost perfectly correlated within a
  week, so the true error variance of $\mathbf 1^\top\boldsymbol b$ is closer to $(\sum_d\sqrt{\lambda_d})^2$ than to
  $\sum_d\lambda_d$ (up to seven times larger). Variance scaling with one-step variances therefore *over-trusts* the
  daily base at long horizons and should move too little of the gap.

### 2.7 The theta method as SES with drift

The theta method (Assimakopoulos & Nikolopoulos, 2000) extrapolates the "theta line" with $\theta=0$ (the linear
trend) and forecasts the line with $\theta=2$ by simple exponential smoothing, combining them equally. Hyndman & Billah
(2003) showed that this equals SES with drift equal to half the OLS slope $b_0$:

$$
\hat z_{n+h}=\tilde\ell_n+\frac{b_0}{2}\Big(h-1+\frac1\alpha-\frac{(1-\alpha)^n}{\alpha}\Big),
$$

where $\tilde\ell_n$ is the SES level with smoothing $\alpha$; the bracket corrects for the lag of the SES level behind
a trending series. Applied to a de-seasonalised series, theta is exactly the $\omega=\tfrac12$ drift shrinkage of
section 2.3. Theta can be applied at either grain, which lets the grain be varied with the smoothing family held
fixed: the decisive test of H2.

## 3 Established methods used, with references

* **Temporal aggregation and disaggregation.** Non-overlapping aggregation to remove high-frequency seasonality and
  noise, forecasting the aggregate, then top-down disaggregation by historical proportions: Nikolopoulos et al. (2011),
  *J. Oper. Res. Soc.* 62, 544-554 (ADIDA); Kourentzes, Petropoulos & Trapero (2014), *Int. J. Forecasting* 30,
  291-302 (MAPA, multiple aggregation levels); Boylan & Babai (2016), *Int. J. Production Economics* 181,
  136-144 (overlapping vs non-overlapping aggregation); Gross & Sohl (1990), *J. Forecasting* 9, 233-254 (disaggregation by proportions).
* **Temporal hierarchies (THieF).** Athanasopoulos, Hyndman, Kourentzes & Petropoulos (2017), *Eur. J. Oper. Res.* 262,
  60-74; reconciliation by WLS/MinT: Wickramasuriya, Athanasopoulos & Hyndman (2019), *JASA* 114, 804-819.
* **Theta.** Assimakopoulos & Nikolopoulos (2000), *Int. J. Forecasting* 16, 521-530; Hyndman & Billah (2003),
  *Int. J. Forecasting* 19, 287-290; optimised theta: Fiorucci, Pellegrini, Louzada, Petropoulos & Koehler (2016),
  *Int. J. Forecasting* 32, 1151-1161.
* **Exponential smoothing / ETS / damped trend.** Hyndman, Koehler, Ord & Snyder (2008), *Forecasting with Exponential
  Smoothing*; Gardner & McKenzie (1985), *Management Sci.* 31, 1237-1246.
* **STL.** Cleveland, Cleveland, McRae & Terpenning (1990), *J. Official Statistics* 6, 3-73 (robust loess
  seasonal-trend decomposition).
* **Local level, steady-state gain.** Muth (1960), *JASA* 55, 299-306; Harvey (1989), *Forecasting, Structural Time
  Series Models and the Kalman Filter*.
* **Robust variogram.** Cressie & Hawkins (1980), *Math. Geology* 12, 115-125 (robust estimation of the variogram).
* **Multi-step (direct) estimation.** Weiss (1991), *Econometric Theory* 7, 46-68; Chevillon (2007), *J. Economic
  Surveys* 21, 746-785; Xia & Tong (2011), *Statistical Science* 26, 21-46 (feature matching).
* **Forecast combination.** Bates & Granger (1969), *Oper. Res. Q.* 20, 451-468; Makridakis & Hibon (2000),
  *Int. J. Forecasting* 16, 451-476 (M3; SES/Holt/damped combination).

**Prior art in this project, built upon.** `daily_dashboard.ipynb` cell 25 fits month and week least-squares trend
lines on raw daily values and so confounds slope with weekday composition; the prior-art survey recommended refitting
"on weekday-adjusted log revenue with a damped trend before extrapolating 43 days" - which is what the theta-family
candidates do, with a robust weekday adjustment. `daily_dashboard.ipynb` cells 44-46 use the mean of the same weekday
over the last three weeks as the AI-brief baseline (MAPE 7.8 %, under-forecasting by £144/day because it has no
growth term); the weekly-share disaggregation here is a growth-corrected, swap-robust descendant of that baseline.
`fleet_behaviour.ipynb` cell 13 established separate weekday profiles and that Wednesday must be treated as a regime;
`revenue_forecast.ipynb` §19 found monthly RPH close to a random walk and damped Holt best two months ahead, which
anticipates the importance of drift shrinkage found here. The calendar overlay is the Part I incumbent's
(`baselines.overlay_incumbent`); calendar-free bases train on `calendar.calendar_adjusted`.

## 4 Invented techniques

### 4.1 Swap-neutral robust disaggregation (the profile estimator used by every S2 candidate)

**Statement.** Forecast the within-week profile as the per-weekday *median of log shares*
$\pi_{d,k}=\log(R_{d,k}/W_k)$ over the last $n$ origin-aligned blocks, with $n$ chosen by the variogram rule
$n^*=\sqrt{3c/\hat\lambda}$ of section 2.4 ($c=\pi/2$), and disaggregate $\log\hat R_{T+h}=\log\hat W_{j(h)}+\hat\pi_{d(h)}$
*without* renormalising the shares (section 2.5). For the daily-grain methods the same estimator is run as a centred
rolling median over the history, which de-seasonalises the past with the profile that held at the time
(`tv_seasonal_index`); the Wednesday share fell from ~3 % to ~1 % during the training window, so a fixed profile would
leave a spurious trend in the de-seasonalised Wednesdays.

**Why it should help.** (i) Shares are measured *relative to their own week*, so level and growth cancel exactly and
the profile can use a long window without being dragged by growth (the AI-brief baseline's weakness). (ii) A rota swap
is an outlier in two shares of one week and nowhere else; the median's bounded influence discards it, whereas the
incumbent's seasonal MA term $\Theta$ carries it into the seasonal states for several weeks. (iii) The median is the
MAE-optimal functional, and the Jensen gap of section 2.5 is shown to be negligible ($|1-\kappa|<0.5\%$).

**Derived optimum versus practice.** The rule gives 8-14 weeks for the working days at every tune origin
(`explore_derived_window_log.csv`); the fixed $n=12$ used by the candidates was chosen from a small exploratory grid
(4, 6, 8, 10, 12, 16, all) and lies inside that range. Using the per-origin derived windows directly was marginally
worse (section 5.4), because the Wednesday variogram is inflated by swap spikes and gives windows of only 4 weeks;
the rule is therefore used to justify the window, not to set it each week.

### 4.2 Horizon-matched theta (HMT) - candidate `temporal_hm_theta`

**Statement.** On the robustly de-seasonalised daily series $z_t$, forecast with the theta form
$f_t(h;\alpha,\omega)=\ell_t(\alpha)+\omega\,b_t\,\mathrm{lag}(h;\alpha,t)$, where $\ell_t(\alpha)$ is the SES level,
$b_t$ the OLS slope of $z_0..z_t$ and $\mathrm{lag}$ the Hyndman-Billah bracket. Choose $(\alpha,\omega)$ not by
one-step likelihood but by the in-sample rolling-origin, pound-weighted, multi-step absolute loss that the referee
uses:

$$
(\hat\alpha,\hat\omega)=\arg\min_{\alpha\in\mathcal A,\ \omega\in\Omega}\ \sum_{t\in\mathcal T}\ \sum_{h=1}^{\min(43,\,n-1-t)}
\tilde w_{t+h}\,\big|z_{t+h}-f_t(h;\alpha,\omega)\big|,\qquad \tilde w_{t+h}\propto e^{\hat s_{t+h}},
$$

over in-sample origins $\mathcal T=\{28,35,\dots\}$ (weights $\propto$ the seasonal level, so Wednesday counts as
little as it does in pounds), $\mathcal A=\{0.02,\dots,0.25\}$, $\Omega=\{0,0.25,\dots,1.25\}$. Then shrink towards the
classical values with the effective number of independent horizons $m=(n-35)/43$ and a prior worth $m_0=2$ horizons:

$$
\tilde\omega=\frac{m\,\hat\omega+m_0\cdot\tfrac12}{m+m_0},\qquad
\log\tilde\alpha=\frac{m\log\hat\alpha+m_0\log\hat\alpha_{\rm MLE}}{m+m_0}.
$$

**Derivation and properties.** By section 2.3, $\omega^*=\operatorname{Cov}(\delta_f,\hat\delta)/\operatorname{Var}\hat\delta$
is a predictive-regression coefficient of future growth on estimated growth; the in-sample multi-step loss is its
L1 sample analogue (direct multi-step estimation, Weiss 1991; feature matching, Xia & Tong 2011). The one-step
likelihood of SES is known to over-react for long horizons (Cox, 1961, *JRSS B* 23, 414-422; Tiao & Xu, 1993,
*Biometrika* 80, 623-641), which the multi-step criterion corrects; the shrinkage is the posterior mean under a prior
centred on classical theta whose weight $m_0$ is fixed in advance. The inner origins overlap, so $m$ counts
non-overlapping 43-day horizons, not origins. Every quantity uses only data up to the origin; the computation is
$O(|\mathcal A|\,n)$ for the SES levels plus $O(|\mathcal A||\Omega|\,|\mathcal T|\,43)$ for the losses (prefix OLS
slopes by running sums), about one second per origin.

**Why it should help.** If the business's growth is persistent the criterion should push $\omega$ towards 1; if growth
comes in spurts it should push $\omega$ towards 0; either way the forecast would use the drift weight the history
supports rather than the fixed 1/2.

### 4.3 Two-scale theta as proportional-structural THieF - candidate `temporal_twoscale_theta`

**Statement.** Forecast the level twice, once at weekly grain (theta on log weekly totals) and once at daily grain
(theta on the robustly de-seasonalised daily series), give both the same robust profile, and average the two log
forecasts.

**Derivation.** Section 2.6 shows that with a shared profile THieF's WLS reconciliation under proportional scaling
keeps the profile and returns the arithmetic mean of the two weekly totals, i.e. the equal-weight log combination to
first order. The two level estimates are not redundant: the weekly one is swap-neutral and Wednesday-proof but sees
only $n/7$ observations and refits $\alpha$ on 11-50 points; the daily one sees every day (and so reacts within the
week) but is perturbed by the residual log-scale noise of Wednesdays and swaps. Their errors are therefore imperfectly
correlated, and an equal-weight combination (Bates & Granger, 1969) cannot be much worse than the better of the two
and is usually better than their average. Equal weights are chosen because the per-origin errors needed to estimate
optimal weights are too few and too serially dependent to beat 1/2 reliably.

## 5 Experiments and results

### 5.1 The candidates

All are registered in `forecast_engine/candidates/temporal.py` (stream `S2-temporal`), are holiday-capable, and were
backtested on all three folds with `protocol.run_and_save`. All but the last are calendar-free bases on the
calendar-adjusted series plus the incumbent overlay (`with_overlay(base, overlay_incumbent)`; bases in `BASES`).

| candidate | grain of the level | level / trend model | weekly profile | reconciliation | role |
|---|---|---|---|---|---|
| `temporal_wk_theta_td` | week | theta (SES + ½ OLS drift) on log weekly totals | median log shares, 12 weeks | top-down | (a) H2 core |
| `temporal_wk_arima_td` | week | ARIMA(0,1,1) + drift on log weekly totals | median, 12 weeks | top-down | (a) full drift |
| `temporal_thief_wlsv` | day + week | airline ARIMA(0,1,1)(0,1,1)₇ daily; weekly theta | the airline's own | THieF WLS, variance scaling (§2.6) | (b) |
| `temporal_theta_daily_tv` | day | theta on robustly de-seasonalised daily series | time-varying rolling median | none | (c) grain control |
| `temporal_stl_theta` | day | theta on robust-STL-adjusted series | STL seasonal, last cycle | none | (d) profile control |
| `temporal_twoscale_theta` | day + week | ½ daily theta + ½ weekly theta (log) | shared robust profile | proportional-structural THieF (§4.3) | (b)/(e) |
| `temporal_hm_theta` | day | horizon-matched theta (§4.2) | time-varying rolling median | none | (e) invention |
| `temporal_wk_theta_meanshare` | week | as `wk_theta_td` | **mean** log shares, 8 weeks | top-down | ablation |
| `temporal_inc_reshape` | day (incumbent) | the incumbent itself | median, 12 weeks | weekly totals kept, profile replaced | shape only |

Each candidate's full three-fold backtest took 68-171 s on the shared machine (`run_all.log`). `temporal_thief_wlsv`
recorded 43 statsmodels warnings across the 38 origins (counted by the harness; all forecasts finite); the others none.

### 5.2 Tune fold (primary; 25 Saturday origins 4 Apr - 19 Sep 2026, horizon 43)

From `scratch/S2/scoreboard_all_folds.csv` (`protocol.scoreboard`, reference `sarimax_airline_x`; the interval is the
90 % circular-block-bootstrap interval of the paired per-origin MAE difference, block 6, 2,000 resamples).

| model | MAE £ | MASE | weekly-total MAE £ | working-day MAE | Wednesday MAE | bias | window-total % err | ΔMAE vs incumbent [90 % CI] | wins /25 |
|---|---|---|---|---|---|---|---|---|---|
| **temporal_theta_daily_tv** | **477.72** | 1.007 | **1,880.7** | 510.9 | 273.4 | +134.6 | 5.31 | −72.5 [−191.5, +20.2] | 16 |
| temporal_twoscale_theta | 480.72 | 1.014 | 1,954.5 | 514.1 | 275.1 | +151.5 | 5.56 | −69.5 [−181.4, +30.2] | 17 |
| temporal_hm_theta | 491.66 | 1.039 | 2,054.1 | 526.4 | 277.2 | +128.9 | 6.12 | −58.6 [−178.9, +35.1] | 18 |
| temporal_wk_theta_td | 492.64 | 1.040 | 2,093.0 | 527.6 | 276.8 | +167.0 | 6.14 | −57.6 [−181.6, +45.6] | 15 |
| temporal_wk_arima_td | 493.34 | 1.037 | 1,977.5 | 527.5 | 282.9 | −15.1 | 5.69 | −56.9 [−137.8, +8.0] | 14 |
| temporal_inc_reshape | 518.97 | 1.091 | 2,118.7 | 558.1 | 277.5 | −43.1 | 5.13 | **−31.3 [−66.9, −0.9]** | 17 |
| temporal_wk_theta_meanshare | 528.63 | 1.114 | 2,132.3 | 564.1 | 309.7 | +194.2 | 6.42 | −21.6 [−126.2, +60.7] | 9 |
| temporal_thief_wlsv | 534.73 | 1.123 | 1,996.0 | 571.7 | 306.7 | +15.7 | 5.04 | −15.5 [−52.5, +11.2] | 16 |
| temporal_stl_theta | 544.72 | 1.151 | 2,125.7 | 584.9 | 297.3 | +158.1 | 6.60 | −5.5 [−98.6, +84.7] | 13 |
| sarimax_airline_x (incumbent) | 550.24 | 1.154 | 2,159.0 | 586.3 | 328.0 | −65.5 | 5.29 | 0 | - |
| ets_damped_adj_overlay | 559.57 | 1.178 | 2,385.5 | 599.4 | 314.0 | +201.8 | 7.76 | +9.3 [−70.0, +76.7] | 11 |
| weekday_median_4w | 563.79 | 1.193 | 2,817.1 | 610.1 | 278.5 | +371.9 | 10.11 | +13.6 [−152.7, +158.3] | 9 |

Paired bootstrap of the **weekly-total** MAE difference against the incumbent (`post_bootstrap_vs_incumbent.csv`):
`wk_theta_td` −66 [−871, +656]; `wk_arima_td` −182 [−615, +220]; `thief_wlsv` −163 [−477, +98];
`theta_daily_tv` −278 [−996, +351]; `twoscale_theta` −205 [−969, +470]; `inc_reshape` −40 [−85, −1.5].

### 5.3 Early fold (secondary; 12 origins 10 Jan - 28 Mar 2026) and festive fold (one origin, 19 Dec 2025)

| model | early MAE | early MASE | early weekly-total MAE | early ΔMAE [90 % CI] | festive MAE | festive MASE | festive weekly-total MAE | festive bias |
|---|---|---|---|---|---|---|---|---|
| temporal_wk_theta_td | **371.71** | 0.852 | 1,898.7 | −58.0 [−82.3, −32.1] | 649.68 | 1.888 | 3,735.8 | −523.7 |
| temporal_wk_arima_td | 371.85 | 0.851 | 1,918.5 | −57.9 [−90.7, −25.0] | **914.28** | 2.657 | 6,154.4 | −878.6 |
| temporal_twoscale_theta | 376.01 | 0.862 | **1,859.8** | −53.7 [−86.7, −20.8] | 604.83 | 1.758 | 3,498.9 | −428.6 |
| temporal_wk_theta_meanshare | 384.15 | 0.881 | 2,003.9 | −45.6 [−78.8, −12.8] | 641.13 | 1.863 | 3,633.2 | −503.0 |
| temporal_theta_daily_tv | 390.87 | 0.895 | 2,013.3 | −38.9 [−72.9, −4.9] | **582.06** | 1.691 | **3,363.9** | −336.6 |
| temporal_hm_theta | 395.12 | 0.906 | 2,017.7 | −34.6 [−80.9, +11.5] | 598.64 | 1.740 | 3,459.5 | −400.5 |
| temporal_thief_wlsv | 397.40 | 0.909 | 2,050.7 | −32.3 [−59.5, −5.2] | 674.43 | 1.960 | 4,040.3 | −569.9 |
| temporal_inc_reshape | 410.95 | 0.938 | 2,146.7 | −18.8 [−23.7, −13.9] | 702.08 | 2.040 | 4,351.7 | −613.6 |
| sarimax_airline_x | 429.73 | 0.981 | 2,231.5 | 0 | 703.10 | 2.043 | 4,321.3 | −611.2 |
| temporal_stl_theta | 439.96 | 1.009 | 2,203.6 | +10.2 [−48.4, +71.7] | 708.70 | 2.059 | 3,955.1 | −555.9 |

Early-fold weekly-total intervals against the incumbent lie wholly below zero for `wk_theta_td` (−333 [−512, −154]),
`twoscale_theta` (−372 [−672, −72]), `thief_wlsv` (−181 [−347, −15]) and `inc_reshape` (−85 [−157, −12]). The festive
fold has one origin, so it has no interval; it is the frozen rule's guard (engine festive MAE ≤ incumbent's 703.1).
Every candidate except `temporal_wk_arima_td` and `temporal_stl_theta` passes it.

### 5.4 Exploratory experiments (scratch; marked exploratory)

These used the same folds, the incumbent overlay cached per origin, and the harness's `finish_errors`/`scoreboard`,
but were not run through `run_and_save`; their tables are in `scratch/S2/explore_*.csv`.

**Level × shape factorial** (`explore_factorial.csv`): weekly totals from either the incumbent or weekly theta,
crossed with the profile from either the incumbent or the 12-week median shares.

| level \ profile | incumbent profile | robust median profile |
|---|---|---|
| incumbent weekly totals | 550.2 / 429.7 / 703.1 | 517.8 / 411.4 / 703.3 |
| weekly-theta totals | 519.2 / 396.7 / 652.1 | 492.6 / 371.7 / 649.7 |

(tune / early / festive MAE.) The two effects are of similar size on tune (−31 to −33 each) and nearly additive
(−58 together); on early the level effect is the larger (−33 against −18).

**Share window** (`explore_derived_window.csv`, weekly theta top-down): fixed 8 weeks 498.8 / 377.5 / 644.9;
12 weeks 492.6 / 371.7 / 649.7; 16 weeks 498.3 / 384.3 / 649.7; per-origin derived $n^*$ 498.1 / 378.2 / 649.7.

**Drift weight** (`explore_omega_hm_sensitivity.csv`, daily theta with the time-varying profile, ω fixed):
ω = 0.25: 492.0 / 395.7 / 576.1; ω = 0.75: 476.5 / 368.5 / 598.1; ω = 1.0: 486.8 / 361.2 / 648.1 (the registered
ω = 0.5 model scores 477.7 / 390.9 / 582.1).

**Swap cleaning** (`explore_swapclean.csv`, `explore_swapclean_params.csv`): log shares Hampel-clipped at
3 robust SDs within each week, weekly totals preserved, then the airline model: 572.3 / 419.1 / 704.2, against
551.5 / 412.2 / 703.1 for the airline on the uncleaned adjusted series (c = 2: 581.5). Theta with the same cleaning:
490.1 / 384.7 / 581.1.

**Combinations** (`explore_combinations.csv`, equal log weights via `protocol.combine`): theta_daily_tv + wk_arima_td
473.6 / 363.0 / 687.1; inc_reshape + twoscale 488.9 / 387.5 / 647.3; incumbent + theta_daily_tv 497.1 / 403.8 / 623.1.

### 5.5 Horizon, weekly-total and month-total structure (registered backtests)

Daily MAE by horizon band, tune (`post_band_mae.csv`):

| model | h 1-7 | h 8-14 | h 15-28 | h 29-43 |
|---|---|---|---|---|
| sarimax_airline_x | 478.5 | 510.3 | 527.9 | 623.2 |
| temporal_theta_daily_tv | 443.2 | 467.5 | 470.3 | 505.5 |
| temporal_twoscale_theta | 434.5 | 468.4 | 475.9 | 512.6 |
| temporal_wk_theta_td | 439.9 | 476.2 | 488.8 | 528.5 |
| temporal_inc_reshape | 441.8 | 481.1 | 498.2 | 592.1 |
| temporal_thief_wlsv | 480.2 | 510.1 | 522.4 | 583.2 |

Weekly-total MAE by week ahead $j$, tune (`post_weekly_total_by_j.csv`):

| model | j=1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| sarimax_airline_x | 1,475 | 1,718 | 1,873 | 2,112 | 2,750 | 3,026 |
| temporal_theta_daily_tv | 1,613 | 1,685 | 1,935 | 1,908 | 1,998 | 2,145 |
| temporal_wk_theta_td | 1,540 | 1,945 | 2,222 | 2,032 | 2,270 | 2,549 |
| temporal_wk_arima_td | 1,479 | 1,778 | 1,960 | 2,015 | 2,264 | 2,369 |
| temporal_thief_wlsv | 1,465 | 1,710 | 1,944 | 1,958 | 2,371 | 2,527 |
| temporal_inc_reshape | 1,472 | 1,697 | 1,850 | 2,066 | 2,681 | 2,945 |

In the early fold the weekly-grain models win from the first week (j = 1: `wk_theta_td` 1,135 and `twoscale` 1,137
against the incumbent's 1,352).

Calendar-month totals, every month lying wholly inside an origin's 43 days (`post_month_totals.csv`; tune 10
month-windows, early 7, festive 1 = January 2026), mean absolute % error: incumbent 6.44 / 9.73 / 15.53;
`theta_daily_tv` 5.77 / 8.86 / 6.60; `twoscale` 5.81 / 9.64 / 9.81; `thief_wlsv` 5.68 / 9.53 / 14.23;
`wk_theta_td` 6.26 / 10.38 / 12.91; `inc_reshape` 6.19 / 9.39 / 15.68. Window totals for every
`config.TOTAL_WINDOWS` window are in `post_window_totals.csv`.

### 5.6 The grain test and the conditioning test

**Grain test** (same theta family, same robust profile; weekly-grain minus daily-grain, `post_bootstrap.log`):
tune daily MAE +14.9 [−1.4, +33.5], weekly-total MAE +212 [+5.5, +450] (weekly grain wins 10 of 25 origins);
early daily MAE −19.2 [−31.5, −7.7], weekly-total MAE −115 [−334, +92] (weekly grain wins 9 of 12).

**Conditioning on rota swaps** (`post_swap_conditioning.csv`, `post_swap_bias.csv`). A week is flagged when any
weekday's log share departs from its trailing 12-week median by more than 0.5 (1.2 for Wednesday): the weeks ending
25 Apr, 23 May, 6 Jun and 10 Oct 2026. Ten tune origins have a flagged week in their last four weeks. Mean paired
MAE difference against the incumbent, flagged / clean origins: `theta_daily_tv` −224 / +29; `twoscale` −225 / +34;
`wk_theta_td` −210 / +44; `wk_arima_td` −162 / +13; `hm_theta` −205 / +39; `inc_reshape` −77 / −1;
`thief_wlsv` −63 / +16; `stl_theta` −106 / +61. The incumbent itself: MAE 434 (bias +78) on clean origins, 724
(bias **−280**, over-forecasting) on flagged origins; `theta_daily_tv` 463 (bias +175) and 500 (bias +74).

## 6 Abductive reading of the results

The pattern of wins and losses is not "weekly beats daily". Seven observations, each with the best explanation and,
where possible, the test that was then run.

**6.1 The gains are episodic, and the episodes are rota swaps that coincide with the end of a growth spurt.** On the
15 clean tune origins the incumbent (MAE 434) is matched only by `inc_reshape` (434), and every other S2 candidate is
£13-61/day worse. On the 10 origins that follow a flagged week the incumbent collapses to 724 with a bias of −£280,
and every S2 candidate wins by £63-225/day (§5.6). *Explanation:* section 2.2 predicted that a swap is asymmetric in
logs: the worked Wednesday is a +2 log-unit shock, the idle Monday about −1, so the airline model's level, trend and
Wednesday seasonal states all jump *upwards*. The over-forecasting bias after swaps is exactly that signature. The
flagged weeks (late April to early June) also follow the April-May growth spurt, when the airline's implicit local
trend was 2.9-3.5 % per week (`explore_swapclean_params.csv`) and then overshot as growth paused in June-July. So two
failure modes of the incumbent coincide: swap contamination and local-trend over-extrapolation.

**6.2 The shape gain is pure swap recovery.** `temporal_inc_reshape` changes nothing but the within-week profile.
It gains −77 after swaps and −1 on clean origins, and is the only candidate whose tune interval excludes zero
(−31.3 [−66.9, −0.9]). The ablation agrees: the same weekly theta with a *mean* profile loses most of the advantage
(528.6 against 492.6 on tune; Wednesday MAE 309.7 against 276.8). The operative property is the median's bounded
influence (§4.1), not aggregation as such.

**6.3 The level gain at long horizons comes from drift shrinkage, not from aggregation.** By week 6 the incumbent's
weekly-total error is 3,026 against 2,145 for daily theta and 2,369 for weekly ARIMA with drift, while in week 1 the
incumbent is as good as or better than every theta model (1,475 against 1,540-1,631; §5.5). *Explanation:* the
incumbent's $(1-B)(1-B^7)$ differencing implies an undamped local linear trend whose slope is re-estimated from the
latest weeks and extrapolated in full, so its error grows linearly with $j$. Theta extrapolates half of a *global*
slope, a strong shrinkage of the kind derived in section 2.3 ($\omega^*=\tau^2/(\tau^2+v)$). *Test (abductive
prediction):* if the incumbent's weakness were only contaminated input, feeding it a swap-cleaned series should
recover its clean-period accuracy everywhere. **Refuted.** Swap cleaning made the airline model worse (572.3 against
551.5): removing the outliers lowers the MLE smoothing ($\theta$ moves from about −0.97 to −0.95) and makes the
implicit trend *more* reactive (`explore_swapclean_params.csv`). The swaps were, perversely, regularising the trend.
The deeper fault is the trend mechanism, not the contamination of the data.

**6.4 Grain itself matters little, and in opposite directions in the two folds.** Holding the family (theta) and the
profile fixed, the daily grain wins on tune (daily MAE −14.9; weekly-total MAE −212, interval excluding zero) and the
weekly grain wins on early (daily MAE −19.2, interval excluding zero). *Explanation:* the weekly grain pays for its
swap-neutral level with $n/7$ observations for the smoothing parameter and the OLS slope; with 26-50 weekly points on
tune that costs more than it gains. On early (14-26 weeks, with the Christmas weeks imputed by the calendar
adjustment) the daily SES level is pulled about by the imputed days and by the residual log noise of Wednesdays more
than the weekly total is. The deduction of §2.3 holds: aggregation's level-precision gain is real but small beside
drift error at 3-6 weeks. The arithmetic total is the better *level* statistic, yet the forecast is dominated by how
much drift is extrapolated. The two-scale combination, which averages the two grains, is never last and is the most
consistent across folds (480.7 / 376.0 / 604.8), as the imperfect-correlation argument of §4.3 predicts.

**6.5 THieF with one-step variance scaling moves too little.** The deduction of §2.6 predicted that one-step residual
variances would understate the daily base's multi-step error and over-trust it. Observed: the WLS weights move only
33.5 % of the gap towards the weekly forecast on average (22-46 %; `thief_gap.log`), and the result sits between its
two bases. Its weekly-total MAE, 1,996, is good, but its daily MAE, 534.7, is not, because the daily profile stays the
airline's swap-contaminated one. Reconciliation can fix the total; it cannot fix the profile.

**6.6 STL and the horizon-matched theta fail for instructive reasons.** STL with `robust=True` down-weights outlying
*days* in its loess fits, but its seasonal smoother still adapts within a few cycles and the forecast carries forward
the *last* cycle, so swaps re-enter the profile: Wednesday MAE 297 against 273 for the rolling-median profile, and a
loss on early (+10.2). The horizon-matched theta's in-sample criterion chose grid values ω between 0.25 and 0.75 and α
between 0.02 and 0.13; after shrinkage the weights stayed between 0.34 and 0.70, close to classical theta. The
history supports $\omega\approx\tfrac12$. But the
multi-step loss surface is flat and dominated by the early inner origins, whose SES state depends on initialisation.
Changing only the de-seasonalisation of at most six leading days moved its tune MAE from 491.7 to 481.9 and its festive
MAE from 598.6 to 571.8 (`hmt_sensitivity.log`). A method that sensitive to an immaterial choice is fitting noise.

**6.7 The festive fold punishes drift.** The weekly ARIMA with full drift is the best early-fold model and the worst
festive one (914 against the incumbent's 703). From an 11-week window ending 19 Dec 2025 it extrapolated the autumn
ramp (about 3 % per week) into a January that did not grow. The exploratory drift-weight sweep makes the trade-off
explicit: on tune and early a weight of 0.75-1 beats ½; on the festive fold ½ or less wins (§5.4). Growth persistence
depends on the regime, and the Christmas-January window, which is the window of the live forecast, is the regime in
which it fails.

## 7 Verdict on the hypothesis

**H2 is confirmed on its pre-registered criterion, but the mechanism is not the one assumed.** Against the incumbent,
every weekly-grain or reconciled candidate lowers the tune weekly-total MAE: `wk_theta_td` 2,093, `wk_arima_td` 1,977,
`thief_wlsv` 1,996, `twoscale_theta` 1,955 and `inc_reshape` 2,119, against the incumbent's 2,159. Each also *lowers*
the daily MAE rather than raising it: 492.6, 493.3, 534.7, 480.7 and 519.0 against 550.2. The same holds on the early
fold, where the weekly-total intervals of `wk_theta_td`, `twoscale_theta`, `thief_wlsv` and `inc_reshape` lie wholly
below zero. On tune only `inc_reshape`'s weekly-total and daily intervals exclude zero. The other tune improvements
are large as point estimates (−57 to −73 £/day) but cannot be told apart from zero over 25 overlapping origins.

H2 assumed that aggregation estimates the level more precisely. That is only part of the story. The deduction itself
holds: the arithmetic weekly total is 2.4-5 times less noisy than the geometric mean and about 91 % GLS-efficient. But
the decisive gains come from two other sources:

1. **A swap-neutral, robust within-week profile.** This is a temporal-aggregation device (shares are measured inside
   weekly blocks) and is worth about −31 £/day on its own.
2. **Drift shrinkage.** Theta extrapolates half of a global slope, where the incumbent extrapolates its local trend in
   full.

With the family and profile held fixed, the weekly grain is *not* uniformly better: it is worse on tune and better on
early.

## 8 Recommendations for the engine assembly

1. **Pool members (holiday-capable, complete on all three folds, guard-safe):**
   * `temporal_theta_daily_tv`: best tune (477.7) and best festive (582.1); its early MAE, 390.9, is well within the
     +5 % guard of 451.2.
   * `temporal_twoscale_theta`: the most consistent (480.7 / 376.0 / 604.8).
   * `temporal_wk_theta_td`: best early (371.7).
   * `temporal_inc_reshape`: a minimal upgrade of the incumbent that the bootstrap supports; festive 702.1 ≤ 703.1.
2. **Exclude or guard:** `temporal_wk_arima_td` fails the festive guard (914.3 > 703.1); `temporal_stl_theta` loses on
   early; `temporal_hm_theta` is fragile (§6.6); `temporal_thief_wlsv` is dominated; `temporal_wk_theta_meanshare` is an
   ablation, not a contender.
3. **Adopt the robust profile as a shared component.** Any base that needs a weekly profile (regime models, capacity ×
   yield, ML challengers) should take it from `week_blocks` + `robust_log_shares`: the 12-week median of log shares,
   with 8-14 weeks supported by the variogram rule. It is this stream's cheapest gain, and it is orthogonal to the
   level model.
4. **Keep the drift weight ω ≤ ½ for the live forecast.** Higher weights won on tune and early but lost on the only
   festive backtest, and the 19 Dec 2026 forecast spans Christmas and January. If the assembly wants a higher weight
   outside the festive window, the exploratory combination `theta_daily_tv + wk_arima_td` (473.6 / 363.0 / 687.1)
   shows both the gain and the risk: it passes the festive guard by only £16.
5. **Do not combine the theta family with the raw incumbent.** The exploratory incumbent + `theta_daily_tv`
   combination (497.1 on tune) is worse than the theta model alone. If an incumbent-flavoured member is wanted, use
   `inc_reshape`, whose profile is already robust.
6. **Weekly and monthly totals:** for month totals, `theta_daily_tv`, `twoscale_theta` and `thief_wlsv` are best on
   tune (5.7-5.8 % against 6.44 %), and `theta_daily_tv` is best on early and festive.
7. **Intervals:** none of these candidates supplies quantiles; S6's empirical log-error quantiles by regime × band
   apply unchanged.

## 9 Limitations

* **Few effective episodes.** Ten of the 25 tune origins follow three swap weeks clustered in April-June, the same
  weeks in which the April-May growth spurt ended. Much of the tune advantage rests on these episodes, so the bootstrap
  intervals are wide, and these data cannot separate swaps from spurts.
* **The festive fold is one origin.** Its overlay cannot learn festive effects at that origin (no festive days in its
  training window), so it tests the handling of level and drift, not of the festive season.
* **Selection effects.** The 12-week window and the theta family were chosen after an exploratory look at tune and
  early. The window lies inside the independently derived 8-14-week range, and theta's ½ was not tuned; the ω sweep was
  used only for interpretation.
* **In-sample de-seasonalisation uses centred windows** inside the history. This is legal (everything is before the
  origin), but it makes the horizon-matched theta's inner loss slightly optimistic.
* **Origin alignment.** Weekly blocks end at the origin, so their weekday composition depends on the origin's weekday
  (Saturday for tune and early, Friday for the festive origin). The method is valid for any origin weekday, but only
  Saturday and Friday origins were tested.
* **No uncertainty output.** The candidates give medians only.
* **Wednesday** is handled only through its share. A dedicated rest-day regime model (stream S1) may do better on that
  day, and could borrow this stream's profile estimator.
* **THieF variances.** The THieF candidate uses in-sample one-step variances, as THieF does. A multi-step covariance
  estimate (MinT with shrinkage) was not attempted: estimating it honestly needs nested backtests at every origin, a
  cost out of proportion to the expected gain once the profile, not the total, had been identified as the binding
  constraint.
