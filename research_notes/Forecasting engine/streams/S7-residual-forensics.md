---
title: "S7 - Residual forensics and abduction (H8)"
type: stream-notes
stream: S7
hypothesis: H8
created: 2026-12-24
module: forecast_engine/candidates/forensics.py
scratch: exports/revenue_forecast/engine/scratch/S7/
status: complete
---

# S7 - Residual forensics and abduction

Every number in sections 5-8 is read from the saved backtests in `exports/revenue_forecast/engine/backtests/`
(`forensics_*__{tune,early,festive}.csv` and `sarimax_airline_x__*.csv`) through `protocol.scoreboard`, or from
the scratch diagnostics in `exports/revenue_forecast/engine/scratch/S7/` (scripts `explore1.py`, `explore2.py`,
`insample.py`, `origins.py`, `slope.py`, `impulse.py`, `abduct1.py`, `weekly.py`, `festive.py`, `debug_pairs.py`).

## 1 Question and hypothesis

**Question.** The incumbent `sarimax_airline_x` (calendar regression with ARIMA(0,1,1)(0,1,1)$_7$ errors on log
revenue) leaves errors behind. Are those errors *structured*, and if so by what? Is there an exogenous calendar
or operational structure that, added to the incumbent with the same error model, lowers its tune-fold MAE?

**Pre-registered hypothesis H8.** *At least one exogenous calendar structure (day of month, school holidays,
month end, paydays, ...) explains incumbent residuals and lowers tune MAE when added.* Falsified if no such
structure lowers tune MAE. The stream brief widened "calendar" to "calendar **or operational**" structure and
asked for an error-feedback test as well; I keep the two readings apart in the verdict (section 7).

**Method.** An explicit abductive cycle (abduction: inference to the best explanation): *observation* (a pattern
in the residuals) $\to$ *candidate explanations* $\to$ a *testable prediction* that discriminates between them
$\to$ a *harness test* on all three folds. Material: the incumbent's backtest errors on tune (25 origins) and
early (12 origins), sliced by horizon, weekday, target month, origin and day of month; and the in-sample one-step
innovations of the incumbent refitted on all research data (1 Oct 2025 - 6 Nov 2026).

## 2 First principles and derivations (deduction)

### 2.1 What the incumbent can and cannot do: its forecast function

Write $y_t=\log R_t$ and $x_t$ for the four calendar columns. The incumbent is
$$y_t = x_t^\top\beta + w_t,\qquad (1-B)(1-B^7)\,w_t = (1+\theta B)(1+\Theta B^7)\,a_t,\quad a_t\sim\mathcal N(0,\sigma^2).$$
Because $(1-B)(1-B^7)=(1-B)^2(1+B+\dots+B^6)$, the autoregressive operator has a double unit root and the six
non-trivial seventh roots of unity. With MA order $1+7=8$ equal to the differencing order $1+7$, the *eventual
forecast function* holds from $h=1$:
$$\hat y_{T+h} - x_{T+h}^\top\hat\beta = \hat\ell_T + \hat b_T\,h + \hat s_{(T+h)\bmod 7},\qquad \textstyle\sum_{j}\hat s_j=0 .$$
Three consequences follow, and each becomes a forensic prediction.

1. **One straight line for all horizons.** The trend slope $\hat b_T$ is extrapolated linearly over all 43 days.
   An error $\eta=\hat b_T-b$ in the slope contributes $-\eta h$ to the log error at horizon $h$, a bias that grows
   linearly with $h$ and an MSE term $h^2\sigma_\eta^2$ that grows quadratically.
2. **One slope for all weekdays.** Wednesday (a rest day at about 3-8% of a working day, flat in pounds while
   working days doubled) is forced to share the working days' growth.
3. **One-step error feedback is built in.** The MA operators *are* exponentially weighted error feedback
   (forecast $\leftarrow$ forecast $+\,(1+\theta)a_t$ for the level, $+(1+\Theta)a_{t}$ for that weekday's
   seasonal state, and a slope update proportional to $a_t$). Any additional error-feedback device can help only
   with a bias the model's own feedback mis-weights (section 2.6).

### 2.2 How a single anomalous day leaks into every later forecast

Because the MA filters feed every innovation forward, a transitory anomaly of size $\omega$ at time $t$ (an
*additive outlier*, AO) moves every subsequent forecast. I computed the forecast impulse response of the fitted
incumbent numerically (`impulse.py`: refit at the origin, perturb the last observation, a Wednesday, by one log
unit, re-filter with the same parameters):

| Origin of the fit | $\theta$ | $\Theta$ | next Wednesday ($h=7$) | Wednesday $h=42$ | working days $h$1-7 | working days $h$36-43 | slope per week |
|---|---|---|---|---|---|---|---|
| 22 Apr 2026 | -0.969 | -0.667 | +0.364 | +0.417 | +0.031 | +0.085 | +0.0105 |
| 16 Sep 2026 | -0.968 | -0.766 | +0.266 | +0.303 | +0.032 | +0.070 | +0.0074 |

So a rest-day swap on 22 Apr 2026 (a Wednesday worked at GBP 3,766, about $\omega=\log(3766/350)\approx2.4$)
*predicts* a jump of about $2.4\times0.0105\approx+0.025$ in the weekly slope, roughly +0.20 log (+22%) on
working days six weeks out, and Wednesday forecasts more than doubled for the rest of the horizon. The observed
jump in the incumbent's implied weekly slope between the 18 Apr and 25 Apr origins was $+0.028$ (section 5.2).

An AO dummy $d_t=\mathbb 1[t=t_0]$ in the regression is equivalent to treating $y_{t_0}$ as missing in the Kalman
filter (Durbin and Koopman 2012, section 4.10), so its leakage drops to zero. At the *sample end*, however, an AO
and a level shift (LS) of the same size produce the same last innovation; they are told apart only by later
observations. With no post-event data the likelihood ratio AO:LS is one. Since the model is integrated (level
shifts are its normal currency), the default must be "no AO": hence the **reversion requirement** of the v2
detector (no AO in the last seven days, so the next same-weekday value has been seen).

### 2.3 Why Wednesdays set the smoothing parameters for everyone

Gaussian maximum likelihood with one $\sigma^2$ chooses $(\theta,\Theta)$ essentially to minimise $\sum_t a_t^2$.
The in-sample innovation SDs are $\sigma_W=0.712$ on Wednesdays and $\sigma_N=0.154$ on working days
(`slope.py`). One day in seven is a Wednesday, so Wednesdays' share of the sum of squares is
$$\frac{\sigma_W^2}{\sigma_W^2+6\sigma_N^2}=\frac{0.507}{0.507+6(0.0237)}\approx 0.78 .$$
Seventy-eight per cent of the information that sets the working days' smoothing comes from the rest-day regime.
Masking Wednesdays (treating them as missing) moves the estimates from $(\theta,\Theta)=(-0.985,-0.730)$ to
$(-0.919,-0.837)$ and $\sigma^2$ from 0.0912 to 0.0224. The remedy that keeps one joint model is to give
Wednesdays their own measurement noise, $y_t=s_t+x_t^\top\beta+\varepsilon_t$ with
$\varepsilon_t\sim\mathcal N(0,\sigma_w^2\,\mathbb 1[\text{Wed}])$, estimated by maximum likelihood. The Kalman gain
on a Wednesday becomes $P_t/(P_t+\sigma_w^2)$ instead of one: the rest day still informs its own seasonal state
but barely moves the common level and slope (model `WednesdayNoiseSARIMAX`).

### 2.4 Shrinking the slope: an empirical-Bayes argument

Let the future log-level path be $\ell_{T+h}\approx \ell_T+b\,h$ and the model's slope $\hat b=b+\eta$ with
$\operatorname{Var}\eta=\sigma_\eta^2$. Let $m$ be a robust long-window growth estimate and treat
$b\sim(m,\tau^2)$ as the prior. The posterior-mean slope is
$$b^\star=m+\lambda(\hat b-m),\qquad \lambda=\frac{\tau^2}{\tau^2+\sigma_\eta^2}\in[0,1],$$
and the slope part of the $h$-step MSE falls from $h^2\sigma_\eta^2$ to $h^2\lambda\sigma_\eta^2$: the gain grows
with $h^2$, so it is concentrated at long horizons. **$\lambda$ can be read off the incumbent's own errors.** The
log error is $e(h)=(b-\hat b)h+\dots$ and
$$\operatorname{Cov}\{(b-\hat b),(\hat b-m)\}=\tau^2-(\tau^2+\sigma_\eta^2)=-\sigma_\eta^2
\;\Rightarrow\; \text{slope of } e(h) \text{ on } (\hat b-m)h = \lambda-1 .$$
The regression of incumbent working-day log errors (non-calendar days) on $(\hat b-m)h$, with $m$ the prior
defined below and origin-clustered SEs (`diag2.py`), gives coefficients of $-0.674$ (SE 0.183) on tune,
$-1.045$ (0.229) on early and $-0.817$ (0.149) pooled. So $\hat\lambda=0.33$, $-0.05$ and $0.18$; adding an
intercept changes these by at most 0.07. The cruder regression on $\hat b h$ alone (`slope.py`) gives $-0.705$,
$-1.276$ and $-0.914$. The data say the incumbent's slope carries little information beyond a stable growth rate:
the posterior is close to the prior. The **slope transplant** sets $\lambda=0$, inside the pooled interval
$0.18\pm1.65\times0.149$:
$$\tilde y_{T+h}=\hat y_{T+h}+(m-\hat b)\,h .$$

The prior $m$ is computed *per regime* (working days and Wednesdays separately, to undo consequence 2 of
section 2.1) as the Theil-Sen slope over $W=26$ seven-day blocks *aligned to end at the origin*, so that every
block contains exactly one of each weekday (this answers the prior-art critique, in `daily_dashboard.ipynb`
cell 25, that a slope over "included-day number" picks up weekday composition). The input is the
calendar-adjusted series with detected AOs removed. Theil-Sen (the median of pairwise slopes) has a 29%
breakdown point, appropriate for residuals with excess kurtosis near 30.

### 2.5 Learning the strength of the transplant causally

Section 2.4 fixed $\lambda$ by argument. A causal alternative learns $\gamma=1-\lambda$ at each origin $T$ from
the base model's own matured errors. For past origins $o_k=T-7k$ ($k\ge2$) the base forecast, its slope $b_k$, the
prior $m_k$ (from data $\le o_k$) and the matured errors $e_k(h)$ ($o_k+h\le T$) are known. Under
$e_k(h)=\gamma(m_k-b_k)h+u$, and because an airline forecast is anchored to today's level ($e\to0$ as $h\to0$), the
per-origin statistic is the *through-origin* drift $D_k=\sum_h h\,e_k(h)/\sum_h h^2$, and
$$\hat\gamma=\frac{\sum_k\delta_kD_k}{\sum_k\delta_k^2+s^2/\tau^2},\qquad \delta_k=m_k-b_k,$$
the posterior mean under $\gamma\sim\mathcal N(0,\tau^2)$, $\tau=0.5$, centred on *no correction*, clipped to
$[0,1]$. With no matured evidence (the festive origin) $\hat\gamma=0$ and the base model is returned unchanged.

### 2.6 When does error feedback reduce MSE, and when does it add variance?

Let the error of a target in regime $r$ and horizon band $B$ be $e=\beta+u$: a persistent bias $\beta$
(stationary AR(1) across weekly origins, coefficient $\rho$, variance $V$) plus day noise $u$ (variance
$\sigma^2$). The newest *matured* information about $\beta$ is $L$ weeks old (for band $h$29-43, $L\ge7$) and is an
average of $n$ days: $\bar e=\beta'+\bar u$, with $\operatorname{Cov}(\beta,\beta')=\rho^LV$. For the corrected
error $e-w\bar e$:
$$\operatorname{MSE}(w)=V+\sigma^2-2w\rho^LV+w^2\Big(V+\frac{\sigma^2}{n}\Big),\qquad
w^\star=\frac{\rho^LV}{V+\sigma^2/n},\qquad \Delta\operatorname{MSE}=-\frac{(\rho^LV)^2}{V+\sigma^2/n}.$$
Full correction ($w=1$) helps only if $\rho^L>\tfrac12\big(1+\sigma^2/(nV)\big)$, which needs a bias that is
large against its noise *and* persistent over the maturity lag. An *estimated* $\hat w$ adds
$\operatorname{Var}(\hat w)(V+\sigma^2/n)$, the variance cost. The implemented feedback estimates
$\hat\rho=\hat\gamma_2/\hat\gamma_1$ and $\hat V=\hat\gamma_1/\hat\rho$ from the autocovariances of past
origin-level errors, and $\sigma^2$ from the within-origin spread. **Prediction before testing:** the incumbent's
dominant error, the slope error, is origin-specific and changes sign (tune versus early), so $\rho^L$ is small
for the long bands and the feedback weight should be near zero there. Feedback should add little and could add
variance.

### 2.7 Testing exogenous calendar structure inside an integrated model

A regressor $z_t$ added to the incumbent is identified through $(1-B)(1-B^7)z_t$. A multi-day window (a
half-term week) contributes through its edges. One-step innovations therefore show a persistent effect only at its
start and end, which is why the in-sample test is the coefficient (and $\Delta$AIC) of $z_t$ in the full SARIMAX,
not a residual-mean comparison.

## 3 Established methods used, with references

| Method | Use here | Reference |
|---|---|---|
| Airline model, regression with ARIMA errors | the incumbent and every S7 variant | Box, Jenkins, Reinsel and Ljung (2015), *Time Series Analysis*, 5th ed., ch. 9 |
| Intervention analysis | AO dummies for rest-day swaps | Box and Tiao (1975), *JASA* 70, 70-79 |
| Iterative outlier detection (AO/LS) | `detect_additive_outliers` | Chen and Liu (1993), *JASA* 88, 284-297; Tsay (1988), *J. Forecasting* 7, 1-20 |
| Modified z-score, cut-off 3.5 | regime-specific robust scale | Iglewicz and Hoaglin (1993); used in Part II section 17.2 of `revenue_forecast.ipynb` |
| Missing observations and time-varying observation variance in the Kalman filter | AO $\Leftrightarrow$ missing; Wednesday measurement noise; NaN-extension forecasting | Durbin and Koopman (2012), *Time Series Analysis by State Space Methods*, 2nd ed.; Harvey (1989) |
| Theil-Sen slope | robust growth prior | Theil (1950); Sen (1968), *JASA* 63, 1379-1389 |
| Empirical-Bayes / Stein shrinkage | slope transplant | James and Stein (1961); Efron and Morris (1975), *JASA* 70, 311-319 |
| Damped trend (context for slope shrinkage) | contrast only | Gardner and McKenzie (1985), *Management Science* 31, 1237-1246 |
| Intercept correction (error feedback) | `with_error_feedback` | Clements and Hendry (1996), *J. Applied Econometrics* 11, 475-494 |
| Circular block bootstrap of paired differences | harness intervals | Politis and Romano (1992); Künsch (1989) |

**Project prior art built on.** Part II section 17.4 (optimal partitioning: breaks on 22 Dec 2025, 16 Feb 2026 and
8 Jun 2026) supplied the change-point explanations. Part II section 17.2 (robust z, SARIMAX surprise) supplied the
outlier yardstick. The notable-days generator in `daily_dashboard.ipynb` cell 44 supplied the event list (Halloween,
Bonfire Night, Black Friday, Valentine's, St Patrick's). Its "day after rest day" remark in `fleet_behaviour.ipynb`
cell 13 suggested the weekday-profile drift. Its least-squares trend lines in cell 25 suggested the
composition-neutral block slope. The survey's caution that the `drivers` count changed definition (Wednesday
drivers fall from about 45 to about 6 in mid-May 2026) ruled out the raw driver count as a lagged capacity
regressor.

## 4 Invented techniques

### 4.1 Regime-scaled intervention detection with a reversion requirement

*Statement.* Standardise one-step innovations by $1.4826\times\mathrm{MAD}$ computed **separately for the two
regimes**. Flag $|z|>3.5$ as AOs and iterate three times (Chen-Liu without the LS/TC (temporary change) types).
Add an operational rule for the rest day: a Wednesday more than a factor of three away from the median of the
previous eight ordinary Wednesdays is a worked or abandoned rest day. Never flag calendar days (the calendar
regressors own them) and never flag the last seven days (the reversion requirement, section 2.2). *Why it should
help here:* the residuals' heavy tails are operational, not statistical. Rest-day swaps (a Wednesday worked, a
Monday rested) leak into later forecasts through the seasonal MA and the slope (section 2.2). A pooled scale
either floods working days with flags or misses swapped Wednesdays.

### 4.2 Slope transplant (empirical-Bayes limit, composition-neutral robust prior)

*Statement.* Replace the extrapolated slope of an airline-type forecast by a per-regime Theil-Sen block slope:
$\tilde y_{T+h}=\hat y_{T+h}+(m_r-\hat b)h$. *Derivation:* section 2.4, the $\lambda\to0$ limit of the
posterior-mean slope, with $\lambda$ estimated from the incumbent's own errors. *Why it should help:* the slope of
the airline model is updated by every innovation, including rest-day swaps (section 2.2), so it is the noisiest
quantity in the forecast and it is multiplied by $h$. The regime split also releases Wednesdays from the common
trend.

### 4.3 Wednesday-heteroscedastic airline model

*Statement.* The airline model with measurement noise on Wednesdays only, estimated jointly by maximum likelihood
(a time-varying observation covariance $H_t=\sigma_w^2\mathbb 1[\text{Wed}_t]$). Forecasts are read from a fit on
the series extended by NaNs over the horizon, which avoids extending a model with time-varying matrices.
*Derivation:* section 2.3. *Why it should help:* it returns the smoothing parameters to the working days, which
carry 94% of the revenue, without throwing the rest-day information away.

### 4.4 Error-regression slope transplant (learned $\gamma$)

*Statement and derivation:* section 2.5. *Why it might help:* it would switch the transplant off where the data
have not yet shown that the model's slope is untrustworthy (short histories, the festive origin) and learn its
strength elsewhere.

### 4.5 Maturity-lagged empirical-Bayes error feedback

*Statement.* Correct each regime-by-band forecast by $w^\star\bar e$, where $\bar e$ is the median matured error
of the four most recent fully matured past origins and $w^\star=\hat\rho^L\hat V/(\hat V+\hat\sigma^2/n)$
(section 2.6) is estimated at each origin from past origin-level errors. *Why it should or should not help:* it
is the MSE-optimal intercept correction under an AR(1) bias. It helps only if the bias persists over the
maturity lag.

<!-- RESULTS_PLACEHOLDER -->
