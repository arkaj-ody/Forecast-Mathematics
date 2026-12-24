---
title: "S1 — Regime separation: working days and Wednesday rest days"
type: stream-notes
stream: S1-regime
hypothesis: H1
created: 2026-12-24
module: forecast_engine/candidates/regime.py
backtests: exports/revenue_forecast/engine/backtests/regime_*__{tune,early,festive}.csv
exploratory_backtests: exports/revenue_forecast/engine/scratch/S1/backtests_exploratory/
scratch: exports/revenue_forecast/engine/scratch/S1/
---

# S1 — Regime separation

## 1 Question and hypothesis

Since the week of 29 September 2025 the fleet's rota has made Wednesday a rest day. A Wednesday now earns about
8% of a working day, decaying to about 3% by late 2026, and it is a genuine low regime, not missing data. The
incumbent, `sarimax_airline_x` (calendar regression with ARIMA(0,1,1)(0,1,1)$_7$ errors on log revenue), treats
the seven weekdays as one *pooled* series: one innovation variance, one non-seasonal and one seasonal moving-average
parameter for both regimes.

**H1 (pre-registered).** Modelling working days and Wednesday rest days as separate series lowers tune-fold daily
MAE against the pooled incumbent. *Falsified* if the best regime model's tune MAE is at least the incumbent's
(£550.24).

Three sub-questions sharpen it: (i) how much of the incumbent's error comes from each regime; (ii) what separation
buys on Wednesdays, where pounds are small; (iii) whether it buys anything on working days, where the payoff must
come from cleaner dynamics.

**Where the error sits (incumbent, saved backtests).** On the tune fold, Wednesdays are 150 of the 1,075 forecast
days. Their MAE is £328 against £586 on working days, so Wednesdays contribute $150 \times 328 / 1075 = £45.8$ of
the £550.24 daily MAE (8.3%) and working days £504.4 (91.7%). Early fold: £35.3 of £429.7; festive fold: £32.4 of
£703.1. Relative to its size, though, the Wednesday forecast is very poor: a typical Wednesday earns £300–£450, so
an MAE of £328 is close to 100% of the quantity forecast. Wednesdays offer a small, cheap prize; working days are
where any large gain must be found.

## 2 First principles and derivations (deduction)

### 2.1 Two regimes on one log scale

Write $y_t = \log R_t$ and $r(t) \in \{W, D\}$ (working day, rest day). A minimal structural description is

$$
y_t = \mu_t + \begin{cases} \gamma_{d(t)} + \varepsilon_t, & r(t) = W,\quad \varepsilon_t \sim (0, \sigma^2_W) \\
\kappa_t + \eta_t, & r(t) = D,\quad \eta_t \sim (0, \lambda \sigma^2_W) \end{cases}
$$

with a shared log level $\mu_t$, working-weekday effects $\gamma_d$, a rest-day offset $\kappa_t$ and a variance
ratio $\lambda$. The incumbent's fitted one-step residuals give SD 0.15–0.17 on working days and 0.34–0.66 on
Wednesdays (scratch `diag1.py`, six origins). The invented model of §4.1 estimates, at tune origins, $\sigma^2_W \approx 0.015$–$0.023$
and $\sigma^2_D \approx 0.17$–$0.32$ by maximum likelihood, so $\lambda \approx 11$–$15$. The Wednesday offset
also *drifts*: the Wednesday-to-working-week ratio fell from about 0.115 in October 2025 to 0.035 a year later,
$\Delta\kappa \approx \log(0.035/0.115) = -1.19$. It is also punctuated by *regime breaches*: worked Wednesdays
(22 Apr 2026 at 0.98 of a working day, 20 May at 0.34, 15 Jul at 0.29) and near-empty ones (7 Oct, £25; 4 Nov, £66).

### 2.2 Efficiency loss from pooling: GLS against OLS

Take the simplest case, a level that is constant over a window of $N$ weeks ($6N$ working observations and $N$
Wednesday observations, each already corrected for its regime offset). The efficient (generalised least squares,
GLS) estimator weights each observation by its precision; the pooled estimator weights them equally (ordinary least
squares, OLS):

$$
\operatorname{Var}_{\text{GLS}}(\hat\mu) = \Big(\tfrac{6N}{\sigma^2_W} + \tfrac{N}{\lambda\sigma^2_W}\Big)^{-1}
= \frac{\sigma^2_W}{N(6 + \lambda^{-1})},\qquad
\operatorname{Var}_{\text{OLS}}(\hat\mu) = \frac{6N\sigma^2_W + N\lambda\sigma^2_W}{(7N)^2} = \frac{\sigma^2_W(6+\lambda)}{49N}.
$$

The relative efficiency is

$$
\frac{\operatorname{Var}_{\text{OLS}}}{\operatorname{Var}_{\text{GLS}}} = \frac{(6+\lambda)(6+\lambda^{-1})}{49},
$$

which is 1 at $\lambda = 1$ and **2.48 at $\lambda = 14$**. To estimate the level as precisely as the efficient
estimator, a pooled estimator therefore needs about two and a half times as many weeks of data. In a model whose
level moves, a longer memory means a slower response.

### 2.3 Distorted Kalman gains

In the local-level model $y_t = \mu_t + e_t$, $\mu_{t+1} = \mu_t + \xi_t$, the steady-state predicted variance
$p = P/\sigma^2_e$ solves $p = p/(p+1) + q$ with $q = \sigma^2_\xi/\sigma^2_e$, so
$p = \tfrac12(q + \sqrt{q^2 + 4q})$ and the gain is $K = p/(p+1)$. With regime-specific measurement variances, the
optimal filter is periodic: the gain is $K_W = P/(P + \sigma^2_W)$ on working days and
$K_D = P/(P + \lambda\sigma^2_W) \approx K_W/\lambda$ on Wednesdays. A pooled model has to estimate a single
$\bar\sigma^2 \approx \sigma^2_W(6+\lambda)/7$, about $2.9\,\sigma^2_W$ when $\lambda = 14$, and therefore a single
gain $\bar K$ that is too small on working days and much too large on Wednesdays. Kalman optimality (the filter with
the true variances minimises the mean squared state error among linear filters) guarantees that both distortions
raise the error of the working-day level, and hence of every working-day forecast.

The fitted models show exactly this. At the 19 Sep 2026 origin the separated model of §4.1 has a mean level gain
of **0.106 on working days and 0.005 on Wednesdays**; the pooled structural model of the same class has **0.060 on
both** (scratch `diag_gain.py`, last 8 weeks). The pooled model also has to let *every* weekday factor drift fast
enough to follow the Wednesday drift and its breaches. Its seasonal disturbance variance is 0.0017–0.005 against
0.00025–0.00054 when separated, 7–20 times larger, so the working-day weekday pattern becomes needlessly noisy and
the error variance of a seasonal factor grows with horizon at the inflated rate.

The airline form shows the same distortion in its two parameters. Fitting the incumbent on the pooled series gives
$\theta \approx -0.95$ to $-0.97$, close to non-invertible, which means an almost frozen level, and
$\Theta \approx -0.58$ to $-0.77$, a loose seasonal. Fitting the same airline form on working days only gives
$\theta_6 \approx -0.80$ to $-0.92$ and $\Theta_6 \approx -0.75$ to $-0.92$ (scratch `diag1.py`). The pooled
likelihood buys immunity from Wednesday noise by freezing the level, and pays for the Wednesday drift with a loose
seasonal pattern.

### 2.4 Contamination through the $\psi$-weights

For an ARIMA model the forecast revision caused by a new innovation is
$\hat y_{T+h|T} - \hat y_{T+h|T-1} = \psi_h\,\varepsilon_T$, where $\psi(B) = (1+\theta B)(1+\Theta B^7)/[(1-B)(1-B^7)]$.
For the airline,

$$
\psi_h = 1 + \theta\ (1 \le h \le 6),\qquad \psi_7 = (1+\theta) + (1+\Theta) + \dots
$$

With the fitted $\theta = -0.969$, $\Theta = -0.761$ (19 Sep): $\psi_{1..6} = 0.031$, $\psi_7 = 0.27$, and
$\psi_{8..13} \approx 0.038$ rising slowly. A worked Wednesday is an innovation of about $+2$ on the log scale. It
therefore lifts every working-day forecast for the next six weeks by $e^{2 \times 0.03\text{–}0.05} - 1 \approx
6$–$10\%$ (£300–£500 a day at a £5,000 level), and the next Wednesday forecasts by about $e^{0.54} - 1 = 72\%$. At
the 25 Apr origin, three days after the 22 Apr breach, the incumbent's mean error is −£244 (over-forecast); the
separated models' is +£521 to +£573.

### 2.5 What separation should buy, and a counter-force

The deductions predict that separation (i) restores the efficient gain on working days, (ii) removes Wednesday
contamination, and (iii) improves Wednesdays by letting them have a model of their own: robust, slowly drifting and
heavy-tailed. There is, however, a counter-force, and the experiments of §5 bring it out. Maximum likelihood fits
the *one-step* prediction error, while the score is a 43-day trace of absolute errors. If the working-day series
contains transient deviations that mean-revert over weeks, the one-step-optimal adaptivity over-reacts for long
horizons (derivation below). The pooled model's Wednesday noise freezes its level ($\theta \to -1$), and that acts as
an *accidental regulariser* (an unintended restraint on over-fitting). Separation removes the contamination, but it
also removes the regulariser.

**Optimal smoothing gain shrinks with horizon.** Let $y_t = \mu_t + u_t$ with $\mu_t$ a random walk (variance
$\sigma^2_\xi$) and $u_t$ a stationary AR(1) transient ($\gamma_k = \gamma_0\phi^k$). For the exponentially weighted
forecast $m_T = \alpha\sum_{j\ge0}\beta^j y_{T-j}$ with $\beta = 1-\alpha$, using
$\sum_{i,j}\beta^{i+j}\phi^{|i-j|} = (1+\phi\beta)/[(1-\beta^2)(1-\phi\beta)]$,

$$
\operatorname{MSE}_h(\alpha) = \sigma^2_\xi\Big(h + \frac{\beta^2}{1-\beta^2}\Big)
+ \gamma_0\Big[1 + \frac{\alpha}{2-\alpha}\,\frac{1+\phi\beta}{1-\phi\beta} - \frac{2\alpha\phi^h}{1-\phi\beta}\Big].
$$

The random-walk term's dependence on $\alpha$ does not involve $h$. The covariance term, which rewards adaptivity,
decays like $\phi^h$. Hence the optimal gain $\alpha^*_h$ is non-increasing in $h$. Numerically, with $\phi = 0.9$
and $\sigma^2_\xi/\gamma_0 = 0.01$: $\alpha^*_1 = 0.95$, $\alpha^*_7 = 0.37$, $\alpha^*_{14} = 0.044$,
$\alpha^*_{43} = 0.029$. The closed form agrees with a 200,000-step simulation (MSE 0.993 simulated against 1.002).
This motivates the second invented technique (§4.2).

## 3 Established methods used

- **Airline model** (Box & Jenkins, 1970; Box, Jenkins, Reinsel & Ljung, 2015), here also with season 6 on the
  compressed working-week series. State-space estimation and forecasting via `statsmodels` SARIMAX.
- **Missing observations in the Kalman filter** (Durbin & Koopman, 2012, §4.10): Wednesdays set to `NaN` are skipped
  by the measurement update, which gives candidate (c).
- **Structural time-series models** (Harvey, 1989): local linear trend plus dummy seasonal; exact diffuse
  initialisation and the prediction-error decomposition of the likelihood (Durbin & Koopman, 2012, ch. 5, 7).
- **Periodic heteroscedasticity and periodic models** (Tiao & Grupe, 1980; Osborn, 1991; Franses & Paap, 2004).
  Tiao and Grupe show that fitting a non-periodic ARMA to a periodic process yields distorted, "hidden periodic"
  parameters, which is the pooled incumbent's situation.
- **GLS** (Aitken, 1935) for the efficiency argument of §2.2.
- **Robust location and robust exponential smoothing**: Huber's $\psi$ (Huber, 1964); robust Kalman filtering
  (Masreliez & Martin, 1977); robust Holt–Winters (Gelper, Fried & Croux, 2010). These give the Wednesday model.
- **Outlier-as-missing / intervention refits** (Box & Tiao, 1975; Harvey & Koopman, 1992 on auxiliary residuals;
  de Jong & Penzer, 1998), used in the trimmed refit.
- **Direct multi-step / trace-loss estimation** (Weiss, 1991; Chevillon, 2007; Kourentzes, Trapero & Barrow,
  2020), the ancestors of §4.2.
- **Forecast combination** (Bates & Granger, 1969) for the diagnostic blend in §5.4.
- **Referee**: circular block bootstrap (Politis & Romano, 1992) of paired per-origin MAE differences, as
  implemented in `protocol.scoreboard`.

**Prior art in this project, built upon.**
- `daily_dashboard_calculations.md` and the AI-brief logic in `daily_dashboard.ipynb` (cells 44–46) already treat
  Wednesday as a separate regime: weeks are compared with and without Wednesday, and the brief never compares
  Wednesdays. The calculations note recommends forecasting Wednesday separately. S1 tests that recommendation
  formally.
- The brief's baseline, "mean of the same weekday over the last three weeks" (survey backtest: MAPE 7.8%), is a
  non-robust local level. On Wednesdays its robust analogues (median of the last 5–6 Wednesdays, Huber level) beat
  sample means clearly (§5.1).
- `fleet_behaviour.ipynb` cell 13 excludes Wednesdays from its descriptive statistics and finds a "day after the
  rest day" effect on Thursday (pings per online hour 4.72 against 5.66 on Friday). The rota swaps found here
  (§6.3) show that this effect follows the *rota*, not the weekday name.
- `fleet_behaviour.ipynb` cell 17: the weekday-only RPH regression has Durbin–Watson 0.62, a persistent drift that
  favours a local level. Cells 14–15: heavy tails, which favour robust estimators.
- `revenue_forecast.ipynb` Part I: the incumbent's own 80% intervals covered 97% of working days and 56% of
  Wednesdays, a symptom of one pooled variance (§5.5).

## 4 Invented techniques

### 4.1 Regime-switched-measurement state space (RSM)

**Statement.** One latent state, two measurement equations chosen by the calendar regime, regime-specific
measurement variances, and a seasonal that ticks only on working days. State
$\alpha_t = (\mu_t, \beta_t, s_t, s_{t-1}, \dots, s_{t-4}, \kappa_t, b_1, \dots, b_K)'$:

$$
y_t = Z_t\alpha_t + \epsilon_t,\qquad
Z_t = \begin{cases}(1, 0, 1, 0,0,0,0, 0, x_t') & r(t)=W\\ (1,0,0,0,0,0,0,1,x_t') & r(t)=D\end{cases},\qquad
\epsilon_t \sim N(0, H_t),\ H_t = \begin{cases}\sigma^2_W & W\\ \sigma^2_D & D\end{cases}
$$

$$
\alpha_{t+1} = T_t\alpha_t + R_t\zeta_t,\qquad \zeta_t \sim N\big(0, \operatorname{diag}(\sigma^2_\xi, \sigma^2_\zeta,
\sigma^2_\omega, \sigma^2_\nu)\big).
$$

Here $\mu$ and $\beta$ form a local linear trend in calendar time. The block $s$ is a period-6 dummy seasonal:
$T_t$ applies the rotation $s_{t+1} = -\sum_{j=0}^{4} s_{t-j} + \omega_t$ only if day $t+1$ is a working day, and
holds the block fixed across Tuesday → Wednesday (so $R_t$ switches $\omega_t$ off on that step). $\kappa_t$ is a
random walk, so a Wednesday forecast is $\mu + \kappa$: a *ratio model*, Wednesday revenue proportional to the
working level with a slowly drifting log ratio. $b$ holds constant calendar coefficients: zero-variance states with
a diffuse prior, i.e. GLS estimates. The working columns are festive, festive_peak and bank_holiday; the Wednesday
column is festive_wednesday.

**Likelihood and filter.** With $v_t = y_t - Z_t a_t$ and $F_t = Z_tP_tZ_t' + H_t$, the Kalman recursions are
$K_t = T_tP_tZ_t'F_t^{-1}$, $a_{t+1} = T_ta_t + K_tv_t$, $P_{t+1} = T_tP_t(T_t - K_tZ_t)' + R_tQR_t'$. Missing
$y_t$ (the forecast horizon, or trimmed days) set $K_t = 0$. The exact diffuse log-likelihood is

$$
\log L(\vartheta) = -\tfrac12\sum_{t > d}\big(\log 2\pi + \log F_t + v_t^2/F_t\big) + (\text{diffuse terms}),
\qquad \vartheta = \log(\sigma^2_W, \sigma^2_D, \sigma^2_\xi, \sigma^2_\zeta, \sigma^2_\omega, \sigma^2_\nu),
$$

maximised by L-BFGS on log-variances (`RegimeSwitchedMeasurementSS`, a `statsmodels` `MLEModel` with time-varying
$Z_t, T_t, R_t, H_t$). Forecasts come from appending $h$ missing values and reading $Z_ta_t$ and $F_t$.

**Why it should help, and what it nests.** (a) The gain on a Wednesday for the level is approximately
$P_\mu/(P_\mu + P_\kappa + \sigma^2_D)$, about 0.005 at the fitted values against 0.106 on a working day, so a
worked Wednesday hardly moves the working level: no contamination. (b) The working-day seasonal variance no longer
has to absorb the Wednesday drift, which $\kappa$ takes. (c) The data decide how informative a Wednesday is, through
$\sigma^2_D$ and $\sigma^2_\nu$. With $\sigma^2_\nu \to \infty$ Wednesdays carry no information about $\mu$ (fully
separate series); with $\sigma^2_D = \sigma^2_W$ and $\kappa$ replaced by a seventh seasonal state it collapses to
the pooled structural model, which is registered as the ablation `regime_bsm_pooled`. (d) Unlike the airline
form, the structural parametrisation lets the slope variance reach its boundary. Maximum likelihood puts
$\sigma^2_\zeta$ at $10^{-11}$–$10^{-13}$ at each tune origin inspected (`diag_gain.py`, `trimdiag.py`), i.e. a *global* drift estimated by GLS over the
window, which is the stiffness §2.5 argues the long horizon needs.

**Trimmed refit (an adaptation, `regime_rsm_trim_hub`).** After the first fit, days with one-step standardised
innovation $|v_t|/\sqrt{F_t} > 3$ are set to missing and the variances re-estimated. This is a hard-rejection
M-estimator (an outlier-as-missing intervention). Its regime reading is the new element: the days it removes are
regime *breaches*, i.e. rota swaps (§6.3), whose regime label is wrong for that day.

**Wednesday model.** A Huber-clipped local level of log Wednesday revenue,
$m_{k+1} = m_k + \alpha\,\psi_c(w_k - m_k)$, with $\psi_c(r) = \operatorname{clip}(r, \pm c\,s_k)$, $\alpha = 0.3$,
$c = 1$, and $s_k$ the running normalised MAD of past innovations. Calendar-flagged Wednesdays are excluded. When the
training window holds festive Wednesdays, a festive-Wednesday log effect (the median of their excess over the
robust level) is added on future festive Wednesdays; otherwise the effect is 0, as in the incumbent. Clipping bounds
the influence of breaches, so the level estimates the *median* of the predictive distribution, which is what MAE
rewards.

### 4.2 Horizon-matched estimation (HME) of the airline adaptivity

**Statement.** Choose $(\theta, \Theta)$ for the compressed (6-day) airline, and for the pooled control, not by
one-step likelihood but by the in-sample *trace loss in pounds* that the backtest scores:

$$
(\hat\theta, \hat\Theta) = \arg\min_{(\theta, \Theta) \in \mathcal G}\ \frac{1}{|\mathcal O|}
\sum_{o \in \mathcal O}\sum_{h=1}^{\min(H, n-1-o)}\big|e^{y_{o+h}} - e^{\hat y_{o+h|o}(\theta, \Theta)}\big|,
$$

with pseudo-origins $o$ every week inside the training window (after a 60-day warm-up), $H = 37$ working days
(about 43 calendar days), and a 6 × 6 grid $\mathcal G \subset [-0.98, -0.70]^2$. It runs on the calendar-adjusted
series; calendar coefficients are then estimated by ML with $(\theta, \Theta)$ fixed.

**Fast exact computation.** One Kalman pass per grid point gives filtered states $a_{o|o}$, and then
$\hat y_{o+h|o} = Z T^h a_{o|o}$, so all pseudo-origin forecasts are a single matrix product
$A\,[ZT, ZT^2, \dots, ZT^H]'$. A first version used conditional (CSS) innovations started at zero; it is
**biased against stiff seasonals**, because with $\Theta \to -1$ CSS freezes the *first* week's weekday pattern for
about $1/(1+\Theta)$ weeks. The exact filter estimates that pattern under a diffuse prior; it reproduces
`statsmodels` forecasts to the fourth decimal (scratch `smoke3.py`).

**Why it should help.** §2.5: when transients mean-revert, $\alpha^*_h < \alpha^*_1$, and one-step MLE
over-adapts. HME aims the estimator at the loss that matters, and it would restore, on purpose, the regularisation
that the pooled model obtains by accident.

## 5 Experiments and results

All figures come from the saved backtests: registered candidates in `exports/revenue_forecast/engine/backtests/`
(`protocol.run_and_save`, all three folds) and exploratory ablations in
`exports/revenue_forecast/engine/scratch/S1/backtests_exploratory/` (same `protocol.backtest`, names prefixed
`regime_x_`). Paired differences are against `sarimax_airline_x`, with 90% circular block-bootstrap intervals
(block 6, 2,000 resamples). Each interval is computed in a frame that holds only the candidate and the reference
(`scratch/S1/pairwise.py`; see §9 on why). Negative means better than the incumbent. Run times for the full three
folds were 37–122 s per candidate (`scratch/S1/timing.json`).

### 5.1 Wednesday models (screen, then registered)

Wednesday MAE in pounds for simple predictors of log Wednesday revenue. Calendar-flagged Wednesdays are excluded
from training; the forecast is flat over the horizon (`scratch/S1/wedscreen_*.csv`).

| predictor | tune | early | festive |
|---|---:|---:|---:|
| incumbent (pooled airline) | 328.0 | 253.0 | 231.9 |
| Huber local level, $\alpha$ = 0.3 (screen version) | 266.3 | 234.5 | 227.6 |
| median of last 5 / 6 Wednesdays | 267.3 / 267.3 | 247.0 / 245.8 | 227.6 / 227.6 |
| ratio to working level, median of last 13 ratios | 271.5 | 247.1 | 238.7 |
| mean of last 6 log Wednesdays (geometric mean) | 295.9 | 259.1 | 227.6 |

Robust location beats sample means by £20–£45 on tune, because the breaches are heavy-tailed. The level model
beats the ratio model, since Wednesday pounds stayed roughly flat while working days doubled. The registered Huber
model (running MAD scale) scores **266.88 / 235.30 / 227.57**. The parameter-free median of 6 is within £0.5 on
tune, so the result does not hinge on the screened $\alpha$.

### 5.2 Registered candidates — all three folds

| candidate | tune MAE | MASE | Δ vs incumbent [90% CI] | wins /25 | weekly-total MAE | working-day MAE | Wednesday MAE | early MAE (Δ [CI]) | festive MAE (Δ) |
|---|---:|---:|---|---:|---:|---:|---:|---|---|
| `sarimax_airline_x` (incumbent) | 550.24 | 1.154 | — | — | 2159 | 586.28 | 328.00 | 429.73 | 703.10 |
| `regime_incumbent_wedhub` | 541.71 | 1.14 | **−8.53 [−15.18, −2.93]** | 17 | 2105 | 586.28 | 266.88 | 427.26 (−2.47 [−7.00, 1.96]) | 702.50 (−0.60) |
| `regime_compressed_airline` | 567.97 | 1.19 | +17.73 [−30.02, 57.36] | 7 | 2319 | 616.79 | 266.88 | 431.20 (+1.48 [−41.72, 44.68]) | 586.52 (−116.57) |
| `regime_nan_airline` | 568.82 | 1.19 | +18.59 [−28.10, 57.63] | 7 | 2316 | 617.79 | 266.88 | 434.21 (+4.48 [−37.71, 46.67]) | 596.46 (−106.63) |
| `regime_rsm` | 532.47 | 1.12 | −17.77 [−94.16, 43.82] | 10 | 1962 | 565.46 | 329.05 | 433.96 (+4.23 [−9.28, 17.74]) | 592.58 (−110.51) |
| `regime_rsm_hub` | 523.80 | 1.10 | −26.44 [−107.89, 39.42] | 10 | 1994 | 565.46 | 266.88 | 432.34 (+2.61 [−6.77, 11.76]) | 592.08 (−111.01) |
| `regime_rsm_trim_hub` | **503.50** | **1.06** | −46.74 [−149.75, 35.23] | 13 | 2246 | 541.87 | 266.88 | 436.98 (+7.25 [−10.25, 24.75]) | 592.08 (−111.01) |
| `regime_rsm_trim_hub_adj_overlay` | 511.26 | 1.08 | −38.97 [−153.23, 50.44] | 13 | 2203 | 550.89 | 266.88 | 425.63 (−4.10 [−45.81, 37.60]) | 592.08 (−111.01) |
| `regime_bsm_pooled` (ablation) | 623.46 | 1.32 | +73.22 [+10.53, +135.44] | 6 | 2494 | 670.71 | 332.04 | 432.79 (+3.07 [−18.17, 23.48]) | 703.49 (+0.39) |

**Where the pounds come from** (mean absolute error per forecast day, split by regime; `final_tables.txt`). On tune,
the incumbent's Wednesday share is £45.8 and the robust Wednesday model cuts it to £37.2 (−£8.6); on early £35.3 →
£32.8; on festive £32.4 → £31.8. The working-day share is £504.5 for the incumbent, £486.6 for `regime_rsm_hub` and
£466.3 for `regime_rsm_trim_hub`. Of the best candidate's £46.7 gain, £8.6 is Wednesday and £38.2 working days.

### 5.3 Exploratory ablations (not registered)

| ablation | tune MAE | Δ [90% CI] | wins | early MAE (Δ [CI]) | festive MAE |
|---|---:|---|---:|---|---:|
| `regime_x_incumbent_despiked` (breach Wednesdays masked in the pooled airline) | 570.46 | **+20.22 [+2.05, +41.59]** | 8 | 444.86 (+15.13 [−45.73, 76.00]) | 702.50 |
| `regime_x_compressed_airline_hme` (§4.2) | 590.79 | +40.55 [−7.50, 80.42] | 6 | 477.64 (+47.92 [+2.10, 92.95]) | 609.12 |
| `regime_x_pooled_airline_hme` (HME control, pooled) | 588.64 | +38.40 [−3.22, 78.61] | 10 | 413.32 (−16.41 [−52.49, 19.68]) | 676.45 |
| `regime_x_rsm_noslope` (RSM without slope) | 553.83 | +3.59 [−147.22, 126.20] | 10 | 429.73 (+0.01 [−41.76, 42.42]) | 597.89 |
| `regime_x_rsm_adj_overlay` (RSM base + incumbent overlay) | 539.75 | −10.49 [−77.54, 46.43] | 13 | 427.54 (−2.18 [−45.41, 41.04]) | 592.58 |
| `regime_x_compressed_airline_adj_overlay` | 571.51 | +21.27 [−29.09, 66.94] | 9 | 465.72 (+36.00 [−28.44, 98.55]) | 586.52 |

### 5.4 Within-class separation effects and a diagnostic blend

Separation effect holding the model class fixed (`scratch/S1/pairwise_within_class.csv`):

| class | pooled → separated | tune Δ MAE [90% CI] | wins | working-day MAE | early Δ [CI] |
|---|---|---|---:|---|---|
| structural (BSM) | `regime_bsm_pooled` → `regime_rsm` | **−90.99 [−215.27, 13.52]** | 13 | 670.71 → 565.46 | +1.16 [−29.69, 32.02] |
| airline, ML | incumbent → `regime_compressed_airline` | +17.73 [−30.02, 57.36] | 7 | 586.28 → 616.79 | +1.48 [−41.72, 44.68] |
| airline, ML | incumbent → `regime_nan_airline` | +18.59 [−28.10, 57.63] | 7 | 586.28 → 617.79 | +4.48 [−37.71, 46.67] |
| airline, HME | pooled HME → compressed HME | +2.15 [−22.09, 25.03] | 10 | 632.38 → 643.31 | +64.32 [+0.35, 121.71] |

Trimming alone (`regime_rsm_hub` → `regime_rsm_trim_hub`): tune −20.30 [−52.11, 9.78], 15 wins; early +4.64
[−6.08, 14.04].

**Diagnostic blend.** An equal-weight log blend of `regime_rsm_trim_hub` and `regime_incumbent_wedhub` (identical
Wednesdays; working days averaged), built with `protocol.combine` from the saved backtests, gives tune **510.32,
−39.92 [−93.30, +2.13], 17 wins**, weekly-total MAE 2060; early **417.09, −12.64 [−21.65, −3.63]**; festive 639.85
(−63.25). It is not registered, to avoid double-counting in the assembly's combination step (§8).

### 5.5 Horizon profile, adaptivity grid, HME selections, intervals

Working-day MAE by horizon band, tune (£):

| model | h 1–7 | h 8–14 | h 15–28 | h 29–43 |
|---|---:|---:|---:|---:|
| incumbent | 497 | 535 | 562 | 674 |
| `regime_compressed_airline` | 492 | 559 | 610 | 707 |
| `regime_bsm_pooled` | 524 | 571 | 632 | 820 |
| `regime_rsm` / `_hub` | 483 | 537 | 570 | 613 |
| `regime_rsm_trim_hub` | 449 | 518 | 538 | 600 |
| blend | 462 | 519 | 533 | 620 |

Wednesday MAE by band falls from 366/364/324/295 (incumbent) to 316/328/275/203 for the Huber model.

**Fixed-parameter grid (diagnostic, compressed airline; `scratch/S1/thetagrid_summary.csv`).** Working-day MAE with
$(\theta_6, \Theta_6)$ fixed and calendar coefficients by ML:

| $\theta_6$ \ $\Theta_6$ | −0.80 | −0.90 | −0.95 | ML |
|---|---:|---:|---:|---:|
| tune, −0.85 | 629.0 | 599.3 | 578.1 | 613.8 |
| tune, −0.98 | 586.7 | 583.7 | 580.7 | 595.0 |
| tune, ML | 626.3 | 597.9 | **576.2** | 616.8 |
| early, −0.98 | **420.1** | 424.1 | 432.7 | 427.7 |
| early, ML | 467.2 | 447.9 | 444.9 | 463.0 |

A stiff seasonal/slope ($\Theta_6 = -0.95$) beats the incumbent's working days on both folds (576.2 < 586.3;
428–445 < 458.4); the gain is entirely at $h \ge 8$ (tune $h \le 7$: 478.2 against 492.2 at ML). These settings
were read off the evaluation folds, so they are evidence for the mechanism, not candidates.

**HME selections** (`scratch/S1/hme_selections.csv`). The compressed HME picks $\theta_6 \in \{-0.7, -0.8\}$ at
35 of 37 origins, and its $\hat\Theta_6$ drifts from −0.70 (January) through −0.80/−0.90 (spring) to −0.98 (from
27 Jun). The pooled HME picks $\theta \in \{-0.95, -0.98\}$ at 36 of 37 origins.

**80% intervals from each model's own quantiles** (Gaussian Kalman/ARIMA for working days; empirical Huber
innovations for Wednesdays):

| model | tune cov. working | tune cov. Wednesday | tune interval score | early cov. working / Wednesday |
|---|---:|---:|---:|---:|
| `regime_bsm_pooled` | 0.971 | 0.553 | 4061 | 0.944 / 0.389 |
| `regime_rsm` (own $\kappa$) | 0.901 | 0.773 | 2770 | 0.809 / 0.736 |
| `regime_rsm_trim_hub` | 0.915 | 0.727 | 2737 | 0.815 / 0.472 |
| `regime_compressed_airline` | 0.894 | 0.727 | 2848 | 0.827 / 0.472 |

The pooled structural model reproduces Part I's pathology almost to the decimal (97% / 56%). Regime-specific
variances bring both regimes closer to 80%. The Huber Wednesday band (one-step innovation quantiles, no horizon
growth) is too narrow at long horizons on early.

### 5.6 Model confidence set and guards (tune, S1 pool + incumbent)

The Hansen–Lunde–Nason $T_{\max}$ MCS at $\alpha = 0.25$ (`scratch/S1/mcs_tune_S1.csv`) retains
`regime_rsm_trim_hub` (p = 1.00), `regime_rsm_trim_hub_adj_overlay` (0.77), `regime_rsm_hub` (0.77),
`regime_incumbent_wedhub` (0.77), `regime_rsm` (0.69) and the incumbent (0.69). It excludes
`regime_compressed_airline` (0.086), `regime_nan_airline` (0.074) and `regime_bsm_pooled` (0.21). Every S1
candidate passes the early guard (≤ 451.21). All pass the festive guard (≤ 703.10) except `regime_bsm_pooled`
(703.49).

## 6 Abductive reading of the results

### 6.1 Surprise 1: separating the airline made working days worse

The deduction predicted gains. Instead, `regime_compressed_airline` and `regime_nan_airline` lose £31 on working days.
Two observations locate the cause: the loss is wholly at $h \ge 8$ (they win at $h \le 7$, 492 against 497), and
the separated ML parameters are more adaptive. **Best explanation:** the pooled model's Wednesday noise acts as an
*accidental regulariser*. It drives $\theta \to -1$, which freezes the level and the airline's implied slope
(adaptivity $\propto (1+\theta)(1+\Theta)$), and that stiffness is what a 43-day horizon wants (§2.5). Separation
removes the contamination but also removes the regulariser. **Two predictions, both tested:**
(i) forcing stiffness on the separated airline should recover and overtake the incumbent at long horizons. It did:
$\Theta_6 = -0.95$ gives 576.2 (tune) and 428–445 (early) against 586.3 and 458.4. (ii) Removing Wednesday noise
*from the pooled model* should hurt it. It did: masking only the breach Wednesdays makes the incumbent significantly
worse (+20.22 [+2.05, +41.59]) and relaxes $\theta$ (−0.884 against −0.949 at 4 Apr). Contamination is real (the
$\psi$-weights of §2.4 and the −£244 at 25 Apr), but inside the airline class the regularisation it brings is worth
more than it costs.

### 6.2 Surprise 2: aiming the estimator at the scored loss (HME) failed

The theory of §2.5 holds, yet HME lost on both folds. The selections give the explanation: the in-sample optimum
is **not stationary**. The training windows contain the post-Christmas rebound and the Feb–May 2026 growth spurt
(working days roughly doubled), during which an adaptive level and slope paid off in-sample. The evaluation windows
are dominated by a summer plateau in which adaptivity over-extrapolates. The selected $\hat\Theta_6$ moves towards
−0.98 only once the plateau has entered the training window (from 27 Jun), always one regime late. The pooled HME
stays stiff ($\theta \approx -0.95$) because Wednesday noise, scored in pounds through the working days it
contaminates, penalises adaptivity in-sample too. This is the same regulariser seen from the other side. The
lesson is general: an estimator matched to the loss beats one-step ML only when the error dynamics it learns
persist. Here they change with the growth phase, so a stiffness *prior* (shrinkage of the adaptivity towards
non-invertibility) is more promising than in-sample loss matching.

### 6.3 Surprise 3: the regime belongs to the rota, not the calendar

The trimmed refit's masked days come in pairs: Mon 20 Apr ($z = -4.7$) with Wed 22 Apr (+3.8), and Mon 1 Jun
(−7.1) with Tue 2 Jun (+3.4). The raw series confirms rota swaps. In the week of 20 Apr, Monday earned £1,331 (71 h)
and Wednesday £3,766 (210 h); in the week of 18 May, Monday £2,141 and Wednesday £1,676; in the week of 1 Jun,
Monday £1,012 (47 h). **Inference:** each week removes about one rest day's capacity, usually but not always on
Wednesday. A swap week puts outliers on two weekdays at once and corrupts the weekday factors of both. This explains
why trimming helps daily MAE on tune (−£20, 15/25 wins) and why it helps h 1–7 most (449 against 483): the
weekday pattern is cleaner. It also explains why trimming does not help weekly totals (2246 against 1994): a swap
conserves the week's total, and masking the swap days slightly perturbs the level instead. The prior-art "day after
the rest day" Thursday effect (`fleet_behaviour.ipynb`) should likewise follow the rota.

### 6.4 What the RSM's advantage really is

Holding the class fixed, separation is worth about £91 a day for structural models (§5.4). Pooling inflates the
seasonal variance 7–20 times and equalises the level gain at 0.06. Against the *airline* incumbent, though, the
RSM's per-origin pattern points to a second ingredient: the **trend specification**. With $\sigma^2_\zeta \to 0$,
the RSM carries a global drift; the airline carries an adaptive local slope. The RSM wins heavily after the
April–May surge (23 May–6 Jun origins: 577–768 for `regime_rsm_hub` against 964–1,138), where the airline extrapolates the surge into
the June dip. It loses in early April (where it under-forecasts the surge) and in late June–July. Despiking the
incumbent did *not* repair its May–June failures (830–1,206 at the same origins), so those failures were slope extrapolation rather than
Wednesday contamination. Two good forecasters that disagree for structural reasons are ideal partners for
combination. That is exactly what the blend shows: the only working-day result whose early interval lies wholly
below zero (−12.64 [−21.65, −3.63]), with tune at −39.92 [−93.30, +2.13].

## 7 Verdict on H1

**Confirmed, under the pre-registered rule, with an important qualification.** The best regime model,
`regime_rsm_trim_hub`, has tune MAE £503.50 against the incumbent's £550.24, so H1 is not falsified. Its 90% paired
interval [−149.75, +35.23] includes zero, and it does not replicate on early (+7.25). The part of H1 that is
*statistically established* is narrower:

1. **Wednesdays, separated: established.** A robust Wednesday-only model lowers tune MAE by £8.53 [−15.18, −2.93]
   (17/25 wins), is never worse on early (−2.47) or festive (−0.60), and cuts Wednesday MAE by 19% on tune.
2. **Working days, separated: class-dependent and fragile.** Separation helps the structural class enormously
   (−£91), hurts the airline class (+£18) because it removes an accidental regulariser, and the best separated
   working-day model beats the incumbent on tune only with an interval spanning zero.
3. The gains in pounds come mostly from working days (£38 of £47 for the best model), as the stream brief
   anticipated, but through *cleaner weekday factors and a stiffer trend*, not through Wednesday decontamination
   alone.

## 8 Recommendations for the engine assembly

1. **Use the Huber Wednesday model for Wednesdays whatever the working-day model** (`wednesday_forecast` in
   `regime.py`, or `_with_huber_wednesday(model)`). It is cheap, robust, guard-safe and significantly better.
2. **Put `regime_rsm_trim_hub` and `regime_incumbent_wedhub` in the MCS pool** (both retained at α = 0.25 with the
   incumbent; both pass the guards). Their equal-weight combination is the most reliable S1 result
   (tune −39.92, early −12.64 with interval below zero, festive −63.25). The assembly's frozen rule would form it
   automatically if both enter the MCS, which is why the blend is not registered separately.
3. **For base + overlay re-pairing use `BASES["regime_rsm_trim_hub_base"]`.** With the incumbent overlay it scores
   tune 511.26, early 425.63 (−4.10; the untrimmed overlay variant is −2.18) and festive 592.08. Pair it
   with S5's overlay if that wins.
4. **Do not adopt the compressed or NaN airline with ML parameters** (outside the MCS). If an airline-family
   working-day model is wanted, shrink $\Theta$ towards −0.95…−0.98 as a *prior*. The diagnostic grid supports this,
   but it needs pre-registration on a fresh fold before use.
5. **Intervals (S6):** calibrate by regime. The pooled structural model reproduces Part I's 97%/56% exactly. For
   Wednesdays, widen the Huber band with horizon: it uses one-step innovation quantiles and covers only 47% of early-fold Wednesdays.
6. **Rota swaps:** label training days by the retrospective roster (`snapshot_schedule_daily.csv`, a date known 10
   days later) instead of the $|z| > 3$ trim. A swap day is a rest-day regime observation on a working weekday, and
   vice versa. Forward swaps cannot be predicted (no forward rota), so for weekly totals the model should let swaps
   conserve the week (S2's reconciliation).
7. **Festive Wednesdays 2026:** the 2025 festive Wednesdays were Christmas Eve and New Year's Eve; in 2026 the
   festive-window Wednesdays are 23 and 30 Dec, while Christmas Eve and New Year's Eve fall on Thursdays. A
   `festive_wednesday` effect estimated from the eves should not be transferred blindly to the 23rd and 30th. S5's
   overlay should decide; the Huber model's festive effect is a placeholder that applies the 2025 median excess.

## 9 Limitations

- **Selection on the evaluation fold.** Many variants were tried on tune, so the best tune score (503.50) is
  optimistically biased. The early fold, on which no S1 choice was made, is the honest check, and there the
  separated working-day models are level with the incumbent (+2.6 to +7.3) apart from the overlay base (−4.10) and
  the blend (−12.64).
- **Small effective sample.** The 25 tune origins have overlapping 43-day windows, so the block bootstrap is
  essential and still optimistic about independence. The festive fold is one origin with no festive day in its
  training window, so the separated models' festive gain (≈ −£111) is trend luck, not festive skill.
- **Wednesday tuning.** $\alpha = 0.3$, $c = 1$ came from a screen on tune and early. The parameter-free median of
  six is within £0.5 on tune, so the risk is small.
- **Gaussian likelihood under heavy tails.** The RSM is estimated by Gaussian ML (excess kurtosis about 30). Trimming
  is a blunt fix; a Student-$t$ or Huberised filter (S4's territory) is the principled next step.
- **One year of the rest-day regime.** Every parameter (λ, drift, the trend's stiffness) is estimated from
  Oct 2025–origin, and the growth phase changed within that window, which is precisely what defeated HME.
- **Harness note.** `protocol.scoreboard` draws all bootstrap resamples from one generator, in alphabetical model
  order, so a model's interval depends slightly on which other models are in the frame (e.g. `regime_rsm_trim_hub`
  [−147.23, 34.58] in the full S1 frame against [−149.75, 35.23] pairwise). These notes quote pairwise intervals.

## References

Aitken, A. C. (1935). On least squares and linear combination of observations. *Proc. Royal Society of Edinburgh*
55, 42–48. · Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research
Quarterly* 20, 451–468. · Box, G. E. P. & Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control.*
Holden-Day (5th ed. with Reinsel & Ljung, Wiley 2015). · Box, G. E. P. & Tiao, G. C. (1975). Intervention analysis
with applications to economic and environmental problems. *JASA* 70, 70–79. · Chevillon, G. (2007). Direct
multi-step estimation and forecasting. *J. Economic Surveys* 21, 746–785. · de Jong, P. & Penzer, J. (1998).
Diagnosing shocks in time series. *JASA* 93, 796–806. · Durbin, J. & Koopman, S. J. (2012). *Time Series Analysis
by State Space Methods*, 2nd ed. OUP. · Franses, P. H. & Paap, R. (2004). *Periodic Time Series Models.* OUP. ·
Gelper, S., Fried, R. & Croux, C. (2010). Robust forecasting with exponential and Holt–Winters smoothing.
*J. Forecasting* 29, 285–300. · Hansen, P. R., Lunde, A. & Nason, J. M. (2011). The model confidence set.
*Econometrica* 79, 453–497. · Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman
Filter.* CUP. · Harvey, A. C. & Koopman, S. J. (1992). Diagnostic checking of unobserved-components time series
models. *JBES* 10, 377–389. · Huber, P. J. (1964). Robust estimation of a location parameter. *Ann. Math. Statist.*
35, 73–101. · Kourentzes, N., Trapero, J. R. & Barrow, D. K. (2020). Optimising forecasting models for inventory
planning. *Int. J. Production Economics* 225, 107597. · Masreliez, C. J. & Martin, R. D. (1977). Robust Bayesian
estimation for the linear model and robustifying the Kalman filter. *IEEE Trans. Automatic Control* 22, 361–371. ·
Osborn, D. R. (1991). The implications of periodically varying coefficients for seasonal time-series processes.
*J. Econometrics* 48, 373–384. · Politis, D. N. & Romano, J. P. (1992). A circular block-resampling procedure for
stationary data. In *Exploring the Limits of Bootstrap*, Wiley, 263–270. · Tiao, G. C. & Grupe, M. R. (1980). Hidden
periodic autoregressive-moving average models in time series data. *Biometrika* 67, 365–373. · Weiss, A. A. (1991).
Multi-step estimation and forecasting in dynamic models. *J. Econometrics* 48, 135–149.
