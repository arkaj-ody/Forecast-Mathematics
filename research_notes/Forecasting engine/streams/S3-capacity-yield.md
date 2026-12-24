# S3 — Capacity × yield: does forecasting hours and revenue per hour separately beat forecasting revenue?

*Stream S3 of the forecasting engine (hypothesis H3). Module: `forecast_engine/candidates/capacity.py`.
Backtests: `exports/revenue_forecast/engine/backtests/capacity_*__{tune,early,festive}.csv`. Scratch work, component
logs and every table below: `exports/revenue_forecast/engine/scratch/S3/` (`analysis_out.txt`, `theory_out.txt`,
`compacc_out2.txt`, `rph_alts*.csv`, `hours_alts.csv`, `drift_out.txt`). All revenue figures are daily dashboard
revenue ex VAT in pounds; "tune", "early" and "festive" are the harness folds (25, 12 and 1 origins).*

---

## 0. Summary in five sentences

1. Revenue is the product of capacity and yield, $\ln R_t=\ln H_t+\ln P_t$ exactly, and a forecast built from the
   two components can in principle never be worse than one built from revenue alone (finer information set), but
   the gain that this *information* argument promises here is tiny (about 0.2 % of the one-week mean squared error).
2. With the **same model class** on both components, the product route loses: airline on $\ln H$ and $\ln P$ gives
   tune MAE 586.63 against the incumbent's 550.24 (difference +36.39, 90 % interval [+2.35, +73.50]); the same holds for
   structural models (625.58 against 564.47 direct), and ETS ties (557.91 against 559.57).
3. The reason, found by abduction (inference to the best explanation), is that yield and capacity need *different*
   model classes: capacity grows and its weekday profile drifts; yield has a fixed weekday profile, a slow level
   with almost no drift, and short-lived shocks (half-life about 3 days) that a random-walk level mistakes for
   permanent ones.
4. An invented yield model, the **hours-weighted yield filter with a transient** (HWYF-AR), encodes exactly that,
   and the tailored product routes beat the incumbent: `capacity_hours_hwyf` 516.69 on tune (−33.55, [−67.43, −4.01],
   16 of 25 origins won), `capacity_3way_hwyf` 515.30 on tune and 404.41 on early (−25.32, [−47.26, −3.38]); both beat
   the incumbent's 703.10 on the festive fold (630.20 and 621.59).
5. Verdict: H3 **as pre-registered (same model class) is refuted**; the reformulated claim that the decomposition
   pays when each component gets its own model class is supported on tune and festive and mixed on early; the
   equal-weight log-average of the two tailored routes is the stream's best forecaster (tune 504.53, −45.71,
   [−95.0, −6.6]).

---

## 1. Question and hypothesis

**Question.** The dashboard revenue of the fleet is, by definition, online hours times revenue per online hour (RPH).
The two halves behave differently: hours roughly doubled during 2026 as drivers joined (capacity), while RPH drifted
up slowly and, month to month, behaves almost like a random walk (Part III of `revenue_forecast.ipynb`: "last month's
RPH" was the best one-month-ahead RPH forecast, MAE £0.49). Should the engine forecast the two halves and multiply,
rather than forecast revenue directly?

**H3 (pre-registered, `forecast-engine-plan.md`).** Forecasting online hours $H$ and RPH $P$ separately, then
multiplying, lowers tune MAE against forecasting revenue directly *with the same model class*. Refutation criterion:
the product route's tune MAE is at least the direct route's with the same model class.

**Sub-questions set for the stream.** (a) product of separate forecasts; (b) a three-way decomposition
$H=A\times U$ (active drivers times hours per active driver); (c) a bivariate model with cross-dynamics; (d) an
invention; plus component-level accuracy, and a reconciliation with Part III, where the "top-down revenue ÷ hours"
route was the worst monthly RPH forecaster.

---

## 2. First principles and derivations (deduction)

### 2.1 The identity and what each factor measures

Let $R_t$ be dashboard revenue on day $t$ (trip price, divided by 1.2 for Autocab and Cabtreasure always and for
every source before 21 Sep 2026; source-specific trip dates — `daily_dashboard_calculations.md` §2.4, §4), $H_t$ the
net online hours (per driver-day, $\max(\text{online}-\text{Bolt breaks},0)$, summed — `daily_dashboard.ipynb`
`net_hours_ctes`), and $P_t=R_t/H_t$ the dashboard RPH, a *ratio of sums* (`rph_difference.ipynb`). Then, with no
approximation,

$$\ln R_t=\ln H_t+\ln P_t . \tag{1}$$

Let $A_t$ be the number of **active** drivers — Bolt driver-days with more than 0.25 net online hours, the attendance
rule of the AI brief in `daily_dashboard.ipynb` — taken from `load_driver_day("research")` and sliced to the origin
inside every model, and $U_t=H_t/A_t$ hours per active driver. Then $\ln H_t=\ln A_t+\ln U_t$ and

$$\ln R_t=\ln A_t+\ln U_t+\ln P_t . \tag{2}$$

The column `drivers` in `hist` is *not* a usable $A_t$: before about May 2026 it counted drivers with any
performance row, including zero-hour rows (working-day mean 37.5 in Oct 2025 against 23.8 active by the 0.25 h rule),
and only later did the two nearly coincide (34.2 against 33.7 in Jun 2026). On working days, active drivers rose from
23.8 (Oct 2025) to 38.4 (Oct 2026) and hours per active driver from 7.12 to 7.82 (`facts_out.txt`) — so capacity
growth was mostly *more drivers*, not longer days.
Wednesday, the rota rest day, has tiny hours (median 19.8 against 268.7 on Saturday), so a Wednesday RPH is the mean
of very few hourly yields and is correspondingly noisy (its SD across Wednesdays is £3.29 on a mean of £16.69).

### 2.2 The information-set theorem (why disaggregation cannot hurt in principle)

Let $\mathcal F^{R}_T=\sigma(\ln R_1,\dots,\ln R_T)$ and $\mathcal F^{HP}_T=\sigma(\ln H_s,\ln P_s:s\le T)$. By (1),
each $\ln R_s$ is a measurable function of $(\ln H_s,\ln P_s)$, so the σ-algebras (the collections of events one can
decide from each history) are nested: $\mathcal F^{R}_T\subseteq\mathcal F^{HP}_T$. Write $y=\ln R_{T+h}$.

*Squared loss.* The conditional expectation $\mathbb E[y\mid\mathcal G]$ is the orthogonal projection of $y$ onto
$L^2(\mathcal G)$. For $\mathcal G_1\subseteq\mathcal G_2$, the residual $y-\mathbb E[y\mid\mathcal G_2]$ is orthogonal
to $L^2(\mathcal G_2)$, which contains $\mathbb E[y\mid\mathcal G_2]-\mathbb E[y\mid\mathcal G_1]$, so by Pythagoras

$$\mathbb E\big[(y-\mathbb E[y\mid\mathcal G_1])^2\big]=\mathbb E\big[(y-\mathbb E[y\mid\mathcal G_2])^2\big]
+\mathbb E\big[(\mathbb E[y\mid\mathcal G_2]-\mathbb E[y\mid\mathcal G_1])^2\big]\;\ge\;
\mathbb E\big[(y-\mathbb E[y\mid\mathcal G_2])^2\big]. \tag{3}$$

*Any loss, including the absolute loss behind our MAE.* Every $\mathcal G_1$-measurable forecast is also
$\mathcal G_2$-measurable, so the Bayes act (the loss-minimising forecast; for absolute loss the conditional median)
under $\mathcal G_2$ is at least as good as any forecast available under $\mathcal G_1$. Equality holds iff the
component histories carry no information about $y$ beyond the aggregate's own history (Kohn 1982 gives the ARMA
conditions).

So, *with the true conditional law*, the product route weakly dominates. Everything interesting is in the word
"true": in practice we estimate both routes, and we restrict each to a model class.

### 2.3 How large is the gain? A closed form for the local-level case

Take each component to be a local level, $y_{it}=\mu_{it}+\varepsilon_{it}$, $\mu_{it}=\mu_{i,t-1}+\eta_{it}$, with
variances $\sigma^2_{\varepsilon i},\sigma^2_{\eta i}$, signal-to-noise ratio $q_i=\sigma^2_{\eta i}/\sigma^2_{\varepsilon i}$,
and (first) independent components. Exponential smoothing is the optimal filter here (Muth 1960). The steady-state
one-step prediction variance of the level solves the Riccati equation
$\bar P^2-\sigma^2_\eta\bar P-\sigma^2_\eta\sigma^2_\varepsilon=0$:

$$\bar P=f(\sigma^2_\varepsilon,\sigma^2_\eta)=\tfrac12\Big(\sigma^2_\eta+\sqrt{\sigma^4_\eta+4\sigma^2_\eta\sigma^2_\varepsilon}\Big),
\qquad k=\frac{\bar P}{\bar P+\sigma^2_\varepsilon}, \tag{4}$$

and the $h$-step forecast MSE of $y$ is $\bar P+(h-1)\sigma^2_\eta+\sigma^2_\varepsilon$. The sum of two independent
local levels is again a local level with variances added, so

$$\mathrm{MSE}_{\text{aggregate}}(h)-\mathrm{MSE}_{\text{components}}(h)
= f\!\Big(\textstyle\sum_i\sigma^2_{\varepsilon i},\sum_i\sigma^2_{\eta i}\Big)-\sum_i f(\sigma^2_{\varepsilon i},\sigma^2_{\eta i}). \tag{5}$$

**Claim.** (5) is $\ge 0$, with equality iff $q_1=q_2$. *Proof.* $f$ is positively homogeneous of degree one, and
concave on the non-negative orthant, because $\sqrt{\sigma^2_\eta(\sigma^2_\eta+4\sigma^2_\varepsilon)}$ is the geometric
mean of two linear forms (the geometric mean is concave) and the remaining term is linear. A concave, 1-homogeneous
function is superadditive: $f(x+y)=2f(\tfrac{x+y}2)\ge f(x)+f(y)$, with equality iff $x\propto y$, i.e. $q_1=q_2$. ∎

Two consequences follow. (i) The gain comes *only* from heterogeneous signal-to-noise ratios: if hours and RPH were
equally persistent, the components would teach the aggregate nothing. (ii) The gain is a one-off term in the
filtered level, while the common part grows like $h\sigma^2_\eta$, so the *relative* gain decays like $1/h$: an
information gain should be largest at horizon 1 and fade by week 6.

### 2.4 When estimation and specification reverse the ordering

**(a) Neglected cross-covariance: the division-noise cancellation penalty.** Suppose hours carry a disturbance $\nu_t$
that revenue does not see — an hour logged online in a dead period raises $H$ and lowers $P$ by the same log amount
(the "division bias" of labour economics, Borjas 1980). Then $\ln H$ contains $+\nu$, $\ln P$ contains $-\nu$, and
$\ln R$ is clean. If each component is filtered by its own exponential smoother (gain $k_i$), the filter errors
$d_{it}=\mu_{it}-m_{it}$ obey $d_{it}=(1-k_i)(d_{i,t-1}+\eta_{it})-k_i\varepsilon_{it}$, hence

$$\operatorname{Var}d_i=\frac{(1-k_i)^2\sigma^2_{\eta i}+k_i^2\sigma^2_{\varepsilon i}}{1-(1-k_i)^2},\qquad
\operatorname{Cov}(d_1,d_2)=\frac{(1-k_1)(1-k_2)c_\eta+k_1k_2c_\varepsilon}{1-(1-k_1)(1-k_2)}, \tag{6}$$

and the part of $d_1+d_2$ due to $\nu$ has variance

$$\Pi(k_1,k_2)=\sigma^2_\nu\Big[\frac{k_1}{2-k_1}+\frac{k_2}{2-k_2}-\frac{2k_1k_2}{k_1+k_2-k_1k_2}\Big]\;\ge 0, \tag{7}$$

which vanishes iff $k_1=k_2$. This is a small paradox worth stating plainly: **the heterogeneity of persistence that
creates the gain in (5) is exactly what stops the division noise from cancelling in (7).** The joint (bivariate)
filter knows $c_\varepsilon<0$ and removes $\Pi$; independent filters do not.

**(b) Estimation error.** Each component adds parameters; under standard asymptotics the extra MSE is of order
$p/n$ per component. With $n\approx190$–$350$ training days, this is of the same order as the information gain.

**(c) Model-class misspecification and trend extrapolation.** If a model estimates a slope $\hat b$ with variance $V_b$,
the $h$-step MSE gains $h^2V_b$ (plus squared bias if the slope is wrong). A component with no real drift pays this
for nothing. And a random-walk level fitted by one-step likelihood to a series whose short-run persistence is in fact
*transient*, $c_t=\phi c_{t-1}+\zeta_t$ with $\phi<1$, carries today's transient forward at full weight, whereas the
optimal forecast decays it as $\phi^h c_T$; the excess MSE, $(1-\phi^h)^2\,\mathbb E[c_T\mid\mathcal F_T]^2$, grows
with $h$ until the transient has died. Granger and Morris (1976) show that a sum of ARMA processes is ARMA with
inflated orders: an airline process for capacity plus a "random-walk level + AR(1) transient" for yield aggregates to
an ARIMA with an extra autoregressive factor $(1-\phi B)$ and a long moving-average polynomial, which the airline
model $(0,1,1)(0,1,1)_7$ on $\ln R$ cannot represent. A product route can give each component its correct class; a
direct route cannot. This is a *structure* gain, distinct from the *information* gain of §2.2–2.3, and it should grow
with the horizon rather than fade.

### 2.5 The variance budget

Because (1) is exact, the log forecast error of any product route is $e_R=e_H+e_P$ and

$$\operatorname{Var}e_R=\operatorname{Var}e_H+\operatorname{Var}e_P+2\operatorname{Cov}(e_H,e_P). \tag{8}$$

The yield is the small partner. Over working-day $k$-day changes in the training window (calendar days excluded):

| $k$ (days) | Var Δln R | Var Δln H | Var Δln P | 2 Cov(H,P) | corr(H,P) | Var Δln A | Var Δln U | corr(A,U) |
|---|---|---|---|---|---|---|---|---|
| 7 | 0.0332 | 0.0317 | 0.0080 | −0.0065 | −0.205 | 0.0175 | 0.0086 | +0.229 |
| 28 | 0.0335 | 0.0295 | 0.0089 | −0.0049 | −0.152 | 0.0161 | 0.0094 | +0.166 |
| 42 | 0.0387 | 0.0370 | 0.0107 | −0.0089 | −0.225 | 0.0204 | 0.0103 | +0.218 |

Hours carry about four times the variance of yield, and the two move *against* each other (corr ≈ −0.2): more hours,
lower RPH — partly genuine dilution, partly division noise. Deduction from (8): a better yield model can remove only
a modest share of revenue error, but a *worse* yield model adds its error almost one for one.

### 2.6 Measured persistence and weekday profiles of the components

Weekday profile (exp of the median log deviation from a centred 7-day mean; calendar days excluded; descriptive, whole
research window):

| | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|
| $R$ | 1.094 | 1.134 | 0.121 | 1.438 | 1.562 | 1.821 | 1.730 |
| $H$ | 1.094 | 1.217 | 0.124 | 1.504 | 1.473 | 1.729 | 1.564 |
| $P$ | 0.988 | 0.950 | 0.932 | 0.947 | 1.015 | 1.077 | 1.109 |
| $A$ | 1.217 | 1.275 | 0.251 | 1.304 | 1.312 | 1.283 | 1.239 |
| $U$ | 0.918 | 0.943 | 0.542 | 1.191 | 1.133 | 1.338 | 1.257 |

The weekday shape of revenue is almost entirely a shape of hours; yield's amplitude is about ±8 %, with the
Thursday dip after the rest day that `fleet_behaviour.ipynb` already noted (Thursday RPH £17.95, lowest of the week).

Persistence (autocorrelation of weekday-demeaned working-day values at lags of 1, 2, 6, 12 and 24 observations):

| | lag 1 | 2 | 6 | 12 | 24 | reading |
|---|---|---|---|---|---|---|
| $\ln H$ | 0.676 | 0.642 | 0.693 | 0.693 | 0.672 | flat: a persistent level plus noise |
| $\ln P$ | 0.783 | 0.745 | 0.577 | 0.481 | 0.447 | decaying to a plateau: slow level **plus a transient** |
| $\ln A$ | 0.812 | 0.787 | 0.747 | 0.745 | 0.734 | a stock (fleet size) |
| $\ln U$ | 0.151 | 0.113 | 0.306 | 0.264 | 0.174 | mostly noise around a profile |

The incumbent's class fitted to each series tells the same story: airline MA parameters $(\theta,\Theta)$ are
$(-0.985,-0.730)$ for $\ln R$, $(-0.972,-0.720)$ for $\ln H$, but $(-0.731,-0.946)$ for $\ln P$ — the yield's
weekday profile is nearly fixed ($\Theta\to-1$) while its level moves daily, the opposite of hours. Within a weekday,
detrended $\ln H$ and $\ln P$ correlate −0.255 (`fleet_behaviour.ipynb` found 0.06 on Sep–Nov 2026 without
detrending; the sign difference is a window and detrending effect, and the dilution reading below supports the
negative value).

**Deduced predictions before testing.** (P1) Same-class product routes gain little and may lose (§2.3–2.4). (P2) A
yield model with a fixed weekday profile, a slow driftless level and a decaying transient should beat any random-walk
yield model, and the gain should *grow* with horizon (§2.4c). (P3) Down-weighting low-hours days should help most
where such days matter (festive fold, Wednesdays).

---

## 3. Established methods used (with references)

| Method | Where | Reference |
|---|---|---|
| Airline model $(0,1,1)(0,1,1)_7$ with calendar regressors (the incumbent's class) on each component | `airline_x` | Box & Jenkins (1970) |
| Damped additive-trend ETS on calendar-adjusted components + incumbent overlay | `capacity_product_ets` | Gardner & McKenzie (1985); Hyndman, Koehler, Ord & Snyder (2008) |
| Basic structural model (local linear trend + dummy weekly seasonal), exact diffuse initialisation, ML | `SUTSE(K=1)` | Harvey (1989); Durbin & Koopman (2012) |
| Seemingly unrelated time-series equations (SUTSE), full vs diagonal covariances | `SUTSE(K=2)` | Harvey (1989, ch. 8) |
| Aggregate vs disaggregate forecasting theory | §2.2–2.4 | Grunfeld & Griliches (1960); Rose (1977); Tiao & Guttman (1980); Kohn (1982); Lütkepohl (1984, 1987); Hendry & Hubrich (2011) |
| Aggregation of ARMA processes | §2.4c | Granger & Morris (1976) |
| Optimality of exponential smoothing for the local level | §2.3 | Muth (1960) |
| Division bias | §2.4a | Borjas (1980) |
| Paired circular block bootstrap and model confidence set (harness) | §5 | Politis & Romano (1992); Hansen, Lunde & Nason (2011) |
| Forecast combination (exploratory) | §5.6 | Bates & Granger (1969) |

**Prior art in this project, built on.** `rph_difference.ipynb` and `daily_dashboard_calculations.md` (dashboard RPH
and hours definitions, ratio of sums); `daily_dashboard.ipynb` (attendance rule >0.25 h, used to define $A_t$; the
LMDI revenue bridge cars × hours per car × RPH, which is the accounting cousin of (2)); `fleet_behaviour.ipynb`
(weekday RPH profile with the Thursday dip; RPH residual AR(1) of about 0.69, which pointed to a transient; revenue
elasticity to hours ≈ 1.05 within weekday; event days such as Halloween and Black Friday lifting RPH for 2–3 days);
Part III of `revenue_forecast.ipynb` (monthly RPH ≈ random walk; damped trend best two months ahead; top-down
revenue ÷ hours worst).

---

## 4. Invented technique: the hours-weighted yield filter with a transient (HWYF-AR)

### 4.1 Statement

For $p_t=\ln P_t$ (log dashboard RPH):

$$p_t=\mu_t+c_t+x_t^{\top}\beta+e_t,\qquad e_t\sim N\!\Big(0,\;\tau^2+\kappa\,\frac{\bar H}{H_t}\Big),$$
$$\mu_t=\mu_{t-1}+\eta_t,\;\;\eta_t\sim N(0,\sigma^2_\mu);\qquad c_t=\phi\,c_{t-1}+\zeta_t,\;\;\zeta_t\sim N(0,\sigma^2_c),\;0<\phi<0.98,$$

where $x_t$ holds six weekday indicators and the non-constant calendar columns (festive, festive Wednesday, festive
peak, bank holiday), $\beta$ and the initial level are diffuse states (so $\beta$ is estimated by generalised least
squares inside the Kalman filter), $c$ starts from its stationary law, $\bar H$ is the median daily hours, and
$(\sigma^2_\mu,\tau^2,\kappa,\sigma^2_c,\phi)$ are estimated by maximum likelihood. The forecast is

$$\hat p_{T+h}=\hat\mu_{T\mid T}+\phi^h\,\hat c_{T\mid T}+x_{T+h}^{\top}\hat\beta . \tag{9}$$

Revenue is then $\hat{\ln R}_{T+h}=\hat{\ln H}_{T+h}+\hat p_{T+h}$, with hours from the incumbent's class
(`capacity_hours_hwyf`) or as active drivers plus hours per active driver (`capacity_3way_hwyf`).

### 4.2 Derivation

*Heteroscedastic noise from hourly sampling.* Write the revenue of online hour $j$ on day $t$ as
$r_{tj}=\exp(p^{*}_t+u_{tj})$, with $p^*_t$ the day's yield (level + transient + weekday + calendar + a day-wide shock
$\delta_t$ of variance $\tau^2$: weather, events) and $u_{tj}$ hour-specific with variance $s^2$. Then
$P_t=H_t^{-1}\sum_j r_{tj}$ and, by the delta method,
$\operatorname{Var}(\ln P_t\mid p^*_t)\approx s^2_r/H_t$ with $s^2_r$ the relative variance of hourly revenue. Hence
$\operatorname{Var}e_t=\tau^2+\kappa\bar H/H_t$ with $\kappa=s^2_r/\bar H$. The Kalman gain on day $t$ is
$k_t=\bar P_t/(\bar P_t+\tau^2+\kappa\bar H/H_t)$: a 20-hour Wednesday moves the yield estimate far less than a
270-hour Saturday. The fitted ratio of observation variances, Wednesday (20 h) to Saturday (270 h), has median 10.7
across the 38 origins.

*Transient demand.* Prior art (`fleet_behaviour.ipynb`) shows RPH deviations persisting for a few days (event
weekends) and a residual AR(1) of about 0.69; §2.6 shows the autocorrelation of yield decaying to a plateau, which
is the signature of "level + AR(1)": $\rho(\ell)\approx w+(1-w)\phi^\ell$. A random-walk level alone must absorb the
transient into $\sigma^2_\mu$ and then project it forever (§2.4c); the AR(1) state absorbs it instead and (9) decays
it within about a week.

*Why no drift.* A constant drift $\delta$ adds $h^2\operatorname{Var}\hat\delta$ to the MSE (§2.4c) and pays off only if
the yield trend persists; monthly RPH is close to a random walk (Part III), so the default is driftless. This is
tested in §5.4.

### 4.3 Properties

It nests the homoscedastic local level ($\kappa=0$, $\sigma^2_c=0$), the hours-weighted local level ($\sigma^2_c=0$),
and the homoscedastic transient model ($\kappa=0$); every nesting is tested in §5.4. Fitted values across the 38
backtest origins (`hwyf_params.csv`): $\sigma^2_\mu$ median $9\times10^{-5}$ (daily SD of the level ≈ 0.95 %),
$\phi$ median 0.786 (range 0.671–0.878, half-life median 2.9 days), $\sigma^2_c$ median $8.1\times10^{-4}$,
$\kappa$ median $1.54\times10^{-3}$, $\tau^2$ median $4.2\times10^{-4}$. The level-only version (no transient)
estimates $\sigma^2_\mu$ at $5.65\times10^{-4}$ on average — **six times larger** — which is the over-reaction the
transient removes.

### 4.4 A second, theoretical device: the cancellation penalty (7)

Formula (7) is, as far as I know, a new closed form in this context: it prices how much an independent-components
product route loses to division noise as a function of the two smoothing gains alone, and with (5) it predicts
whether a naive product route can win at all. With the weekly plug-in values of §5.5 it predicted a small loss for
independent filters and a negligible gain for the joint filter — which is what the backtests show (§5.3).

---

## 5. Experiments and results (induction)

All candidates were backtested on all three folds with `protocol.run_and_save`; scores below are
`protocol.scoreboard` means of per-origin scores, with the 90 % circular block-bootstrap interval of the paired MAE
difference against `sarimax_airline_x` (negative = better). Intervals are those of `analysis_out.txt` (the harness
draws one random stream across all models on a board, so an interval can move by a few pounds with the set of
models scored together).

### 5.1 Registered candidates

| Candidate | Route and class | Holiday handling |
|---|---|---|
| `capacity_product_airline` | airline + calendar on $\ln H$ and on $\ln P$, added | internal regressors |
| `capacity_3way_airline` | airline + calendar on $\ln A$, $\ln U$, $\ln P$ | internal regressors |
| `capacity_product_ets` | damped ETS on adjusted $\ln H$, $\ln P$ | incumbent overlay |
| `capacity_hours_hwyf` | airline + calendar on $\ln H$; HWYF-AR on $\ln P$ | internal (calendar in both parts) |
| `capacity_3way_hwyf` | airline + calendar on $\ln A$, $\ln U$; HWYF-AR on $\ln P$ | internal |
| `capacity_bsm_direct` | structural model on adjusted $\ln R$ (class reference) | incumbent overlay |
| `capacity_sutse_diag` | structural model on adjusted $\ln H$ and $\ln P$, independent | incumbent overlay |
| `capacity_sutse_full` | bivariate SUTSE, full level and irregular covariances | incumbent overlay |

### 5.2 Scoreboards, all three folds

**Tune (primary; 25 origins, 4 Apr – 19 Sep 2026).**

| Model | MAE | MASE | weekly-total MAE | working-day MAE | Wednesday MAE | bias | ΔMAE vs incumbent [90 %] | wins |
|---|---|---|---|---|---|---|---|---|
| `capacity_hours_hwyf` | **516.69** | 1.08 | **1902.38** | **547.76** | 325.07 | −22.40 | **−33.55 [−67.43, −4.01]** | 16/25 |
| `capacity_3way_hwyf` | **515.30** | 1.09 | 1992.34 | 550.09 | 300.79 | +29.57 | −34.94 [−101.89, +26.96] | 17/25 |
| `sarimax_airline_x` (incumbent) | 550.24 | 1.15 | 2159.03 | 586.28 | 328.00 | −65.45 | 0 | — |
| `capacity_product_ets` | 557.91 | 1.17 | 2493.75 | 597.98 | 310.77 | +257.58 | +7.67 [−82.58, +84.55] | 9 |
| `ets_damped_adj_overlay` (direct ETS) | 559.57 | 1.18 | 2385.47 | 599.40 | 313.97 | +201.83 | +9.34 [−67.63, +77.23] | 11 |
| `capacity_bsm_direct` | 564.47 | 1.19 | 2052.20 | 603.91 | 321.26 | +5.72 | +14.23 [−22.18, +51.79] | 10 |
| `capacity_product_airline` | 586.63 | 1.23 | 2472.16 | 627.77 | 332.91 | −97.52 | +36.39 [+2.35, +73.50] | 11 |
| `capacity_3way_airline` | 597.21 | 1.26 | 2733.66 | 643.87 | 309.51 | −47.09 | +46.97 [+19.31, +77.59] | 10 |
| `capacity_sutse_full` | 621.67 | 1.31 | 2471.48 | 669.34 | 327.74 | −56.52 | +71.43 [+22.86, +121.45] | 6 |
| `capacity_sutse_diag` | 625.58 | 1.32 | 2525.48 | 674.12 | 326.23 | −9.31 | +75.34 [+36.09, +121.74] | 4 |

**Early (secondary; 12 origins, 10 Jan – 28 Mar 2026).**

| Model | MAE | weekly-total MAE | bias | ΔMAE vs incumbent [90 %] | wins |
|---|---|---|---|---|---|
| `capacity_product_ets` | 385.39 | 1923.28 | +186.07 | −44.34 [−89.63, +0.94] | 7/12 |
| `capacity_bsm_direct` | 391.00 | 1862.74 | +143.04 | −38.72 [−54.29, −23.15] | 8 |
| `capacity_3way_airline` | 396.93 | 1879.76 | +149.71 | −32.80 [−51.08, −14.47] | 7 |
| `capacity_sutse_full` | 403.43 | 2062.04 | +195.96 | −26.30 [−35.23, −16.46] | 6 |
| `capacity_3way_hwyf` | 404.41 | 1939.22 | +212.85 | −25.32 [−47.26, −3.38] | 6 |
| `ets_damped_adj_overlay` | 406.55 | 2090.03 | +221.04 | −23.18 [−81.13, +34.78] | 7 |
| `capacity_product_airline` | 412.48 | 2022.71 | +157.01 | −17.25 [−35.32, +0.82] | 7 |
| `capacity_sutse_diag` | 416.72 | 2104.07 | +201.99 | −13.01 [−25.30, −0.89] | 5 |
| `capacity_hours_hwyf` | 427.21 | 2226.56 | +218.91 | −2.52 [−25.06, +20.02] | 6 |
| `sarimax_airline_x` | 429.73 | 2231.47 | +189.88 | 0 | — |

**Festive (one pseudo-origin, 19 Dec 2025; no interval).**

| Model | MAE | weekly-total MAE | working-day MAE | Wednesday MAE | bias |
|---|---|---|---|---|---|
| `capacity_product_airline` | 610.34 | 3620.88 | 672.61 | 226.37 | −269.35 |
| `capacity_product_ets` | 615.01 | 3692.63 | 677.83 | 227.57 | −366.07 |
| `capacity_3way_airline` | 618.19 | 3618.40 | 681.16 | 229.89 | −445.73 |
| `capacity_3way_hwyf` | 621.59 | 3729.67 | 685.35 | 228.40 | −422.29 |
| `ets_damped_adj_overlay` | 624.65 | 3709.44 | 688.83 | 228.88 | −431.02 |
| `capacity_hours_hwyf` | 630.20 | 3793.03 | 695.92 | 224.93 | −248.22 |
| `capacity_sutse_diag` | 642.03 | 3945.04 | 709.90 | 223.54 | −142.36 |
| `capacity_sutse_full` | 643.35 | 3961.56 | 711.46 | 223.33 | −143.68 |
| `sarimax_airline_x` | 703.10 | 4321.31 | 779.51 | 231.85 | −611.23 |
| `capacity_bsm_direct` | 703.40 | 4311.85 | 779.39 | 234.76 | −607.04 |

**Calendar-month totals.** Absolute % error of the total over each calendar month with at least 14 days inside a
43-day window (`month_in_window.csv`): tune — incumbent 5.5 %, `capacity_hours_hwyf` 4.8 %, `capacity_3way_hwyf`
5.6 %; early — 11.0 %, 11.1 %, 10.1 %; festive — 15.5 %, **1.4 %**, 8.7 %.

### 5.3 The same-class test (H3 as pre-registered)

| Model class | direct route (tune MAE) | product route (tune MAE) | product − direct |
|---|---|---|---|
| airline + calendar | 550.24 (`sarimax_airline_x`) | 586.63 (`capacity_product_airline`) | **+36.39** |
| structural (BSM / SUTSE diagonal) | 564.47 (`capacity_bsm_direct`) | 625.58 (`capacity_sutse_diag`) | **+61.11** |
| structural, joint (SUTSE full) | 564.47 | 621.67 (`capacity_sutse_full`) | +57.20 |
| damped ETS + overlay | 559.57 (`ets_damped_adj_overlay`) | 557.91 (`capacity_product_ets`) | −1.66 (interval ±80) |

Joint minus independent (full − diagonal SUTSE): tune −3.91, early −13.29, festive +1.32 — the sign the theorem
predicts, the size the plug-in calculation predicts (tiny). On early, same-class product routes are also worse than
their direct counterparts in the structural class (416.72 against 391.00) and better in the airline class (412.48
against 429.73).

### 5.4 Abductive experiments on the yield component (hours fixed at the airline forecast)

These swap only the RPH model inside the product route, so every difference is due to yield modelling
(`rph_alts.csv`, `rph_alts2.csv`, `drift_out.txt`; same 38 origins; revenue MAE in pounds; $\mathrm{sd}\,e_P$ is the
working-day SD of the log RPH error on tune).

| Yield model | tune | early | festive | sd $e_P$ (tune) |
|---|---|---|---|---|
| airline + calendar on $\ln P$ (= `capacity_product_airline`) | 586.63 | 412.48 | 610.34 | 0.1000 |
| local level + weekday + calendar, homoscedastic | 548.71 | 423.41 | 623.64 | 0.0861 |
| HWYF, level only (hours-weighted) | 545.24 | 426.89 | 631.22 | 0.0859 |
| HWYF, level + drift | 562.11 | 412.08 | 623.39 | 0.0893 |
| "last 28 days RPH × 16-week weekday ratio" (diagnostic) | 522.57 | 428.35 | 625.74 | 0.0773 |
| HWYF-AR, homoscedastic ($\kappa=0$) | 518.64 | 433.56 | 647.70 | 0.0744 |
| **HWYF-AR (= `capacity_hours_hwyf`)** | **516.69** | 427.21 | 630.20 | 0.0745 |
| HWYF-AR + drift | 543.70 | 398.94 | 621.72 | 0.1045 |

The naive "last-28-days × weekday" grid (level 14/28/56 days × profile 8/16/52 weeks) ranged 509.44–534.35 on tune
and 425.94–437.42 on early; its best tune window (56 days) was among the worst on early, which is why a window was
not registered and the ML-fitted HWYF-AR was.

### 5.5 Hours-side experiments (yield fixed at HWYF-AR) and the deductive plug-in

| Hours model | tune | early | festive | sd $e_H$ (tune) |
|---|---|---|---|---|
| airline + calendar on $\ln H$ (= `capacity_hours_hwyf`) | 516.69 | 427.21 | 630.20 | 0.1942 |
| airline on $\ln A$ + airline on $\ln U$ (= `capacity_3way_hwyf`) | 515.30 | 404.41 | 621.59 | 0.1882 |
| airline on $\ln A$ + fixed-profile filter on $\ln U$ weighted by $A_t$ | 555.24 | 429.29 | 624.89 | 0.1965 |
| airline on $\ln A$ + fixed-profile filter on $\ln U$, homoscedastic | 542.26 | 447.54 | 644.92 | 0.1951 |
| fixed-profile filter with drift on $\ln A$ + same on $\ln U$ | 539.70 | 456.24 | 610.34 | 0.1910 |

The fixed-profile filter (the HWYF machinery) fails for hours: the weekday shape of *capacity* drifts (rota changes),
so capacity needs the evolving seasonal of the airline class.

**Plug-in check of §2.3–2.4** on Saturday–Friday weekly totals (57 weeks, 8 festive or bank-holiday weeks masked;
local levels by ML; covariances identified from the three univariate fits through
$\sigma^2_{R}=\sigma^2_H+\sigma^2_P+2c$): $q_R=2.29$, $q_H=1.64$, $q_P=0.69$; $\rho_\varepsilon=-0.556$,
$\rho_\eta=-0.154$. Steady-state filter-error variances: aggregate $8.11\times10^{-4}$, independent components
$8.63\times10^{-4}$, joint $8.01\times10^{-4}$; one-week-ahead MSE 0.004359, 0.004411 and 0.004349. Setting the
covariances to zero would reverse the first two (0.006865 against 0.006826). So with these data the independent
product route should *lose* about 1.2 % of one-week MSE to the aggregate and the joint route gain about 0.2 % — both
far smaller than the differences in §5.2, which therefore cannot be information effects.

### 5.6 Horizon profile, component accuracy, origins, combinations

**Tune MAE by horizon band, minus the incumbent's** (incumbent: 478.5, 510.3, 527.9, 623.2):

| | h 1–7 | h 8–14 | h 15–28 | h 29–43 |
|---|---|---|---|---|
| `capacity_hours_hwyf` | −12.3 | −27.5 | **−50.9** | −30.0 |
| `capacity_3way_hwyf` | −19.6 | −25.4 | −39.9 | −41.9 |
| `capacity_product_airline` | +20.7 | +18.4 | +34.2 | +54.1 |
| `capacity_product_ets` | +12.5 | −9.9 | +13.5 | +8.1 |
| `capacity_bsm_direct` | +20.8 | +13.4 | +24.0 | +2.4 |
| `capacity_sutse_full` | +43.3 | +40.8 | +68.4 | +101.7 |

**Component-level accuracy, tune working days** (`compacc_out2.txt`, `comp_acc.py`; the direct route's log-error SD
is 0.1807):

| Candidate | hours MAE (h) | hours MAPE | RPH MAE (£/h) | RPH MAPE | sd $e_H$ | sd $e_P$ | corr$(e_H,e_P)$ | sd $e_R$ |
|---|---|---|---|---|---|---|---|---|
| `capacity_product_airline` | 31.67 | 14.4 % | 1.460 | 7.6 % | 0.1942 | 0.1000 | −0.307 | 0.1892 |
| `capacity_3way_airline` | 30.58 | 14.0 % | 1.460 | 7.6 % | 0.1882 | 0.1000 | −0.230 | 0.1917 |
| `capacity_product_ets` | 30.66 | 13.5 % | 1.257 | 6.5 % | 0.1935 | 0.0856 | −0.293 | 0.1873 |
| `capacity_hours_hwyf` | 31.67 | 14.4 % | **1.083** | **5.6 %** | 0.1942 | 0.0745 | −0.399 | **0.1781** |
| `capacity_3way_hwyf` | **30.58** | **14.0 %** | **1.083** | **5.6 %** | 0.1882 | 0.0745 | −0.348 | **0.1766** |
| `capacity_sutse_diag` | 33.77 | 15.1 % | 1.320 | 6.9 % | 0.2045 | 0.0902 | −0.229 | 0.2038 |
| `capacity_sutse_full` | 34.14 | 15.3 % | 1.321 | 6.9 % | 0.2054 | 0.0902 | −0.256 | 0.2020 |

On early, HWYF's RPH MAE is £0.977/h against £1.174/h for the airline yield; hours MAE is 25.30 h (two-way) and
23.28 h (three-way). In the three-way route, $\mathrm{sd}\,e_A=0.1386$ and $\mathrm{sd}\,e_U=0.1052$ (corr +0.176).
The correlation of hours and yield errors deepens with the horizon (−0.275 at h 1–7 to −0.511 at h 29–43 for
`capacity_hours_hwyf`): when capacity outruns its forecast, yield falls short of its own.

**Part III reconciliation: 28-day window RPH** (ratio of sums over days 1–28, weighted by the airline hours forecast;
`window_rph.csv`; MAE in £/h):

| RPH route | tune | early | tune bias (actual − forecast) |
|---|---|---|---|
| HWYF-AR (direct yield) | **0.603** | 0.538 | +0.226 |
| last 28 days × weekday profile | 0.640 | **0.415** | +0.214 |
| airline on $\ln P$ | 0.964 | 0.747 | −0.031 |
| ratio route: incumbent revenue ÷ airline hours | 0.973 | 0.654 | +0.055 |

As in Part III, the ratio of two separately forecast trending totals is the worst RPH forecaster on tune, and a
direct, heavily smoothed yield forecast is the best. HWYF-AR under-forecasts RPH by about £0.23/h on tune (RPH
drifted up), the price of its driftless design.

**Per-origin paired differences (tune).** Median origin differences against the incumbent: `capacity_hours_hwyf`
−11.5, `capacity_3way_hwyf` −25.1, `capacity_product_airline` +6.7. The three-way route's wide interval comes from
two early-April origins (4 Apr +211.1, 11 Apr +222.3), when the active-driver count was being rebuilt after March.

**Exploratory combinations** (`protocol.combine`, log-scale equal weights; not registered — combination is H7's
business, but the numbers matter for the assembly):

| Combination | tune MAE (Δ [90 %]) | early MAE (Δ [90 %]) | festive MAE | tune weekly-total MAE |
|---|---|---|---|---|
| `capacity_hours_hwyf` + `capacity_3way_hwyf` | **504.53** (−45.71 [−95.0, −6.6]) | 408.47 (−21.26 [−43.8, +1.4]) | 617.76 | 1868.5 |
| incumbent + `capacity_hours_hwyf` | 524.49 (−25.74 [−46.7, −7.9]) | 425.89 (−3.84 [−14.1, +6.7]) | 630.13 | 1948.9 |
| incumbent + `capacity_3way_hwyf` | 525.45 (−24.79 [−59.1, +5.1]) | 408.24 (−21.49 [−35.7, −7.1]) | 652.17 | 2038.1 |

Because the two tailored routes share the yield forecast, their log-average is exactly "geometric mean of two hours
forecasts × HWYF-AR yield".

**Run times** (full three-fold backtest, with other streams running on the machine): `capacity_product_ets` 28.7 s,
`capacity_product_airline` 43.9 s, `capacity_bsm_direct` 86.7 s, `capacity_hours_hwyf` 91.1 s, `capacity_3way_airline`
92.9 s, `capacity_sutse_diag` 244.0 s, `capacity_3way_hwyf` 245.8 s, `capacity_sutse_full` 522.1 s with a second
job of mine running and 330.3 s when re-run with less contention (identical forecasts, maximum difference 0.0).

---

## 6. Abductive reading of the results

**Surprise 1: the same-class product routes lose, against the theorem.** The theorem of §2.2 concerns the *true*
conditional law. The plug-in calculation (§5.5) shows that the information gain available here is about 0.2 % of
weekly MSE, and that independent component filters forfeit even that because hours and yield share division noise
($\rho_\varepsilon=-0.56$ weekly): the cancellation penalty (7) is positive because $k_H=0.70\neq k_P=0.56$. The joint
SUTSE beats the independent one by only 3.91 on tune, exactly as small as predicted. The *size* of the same-class
losses (+36 to +61), however, is far larger than any filtering effect, so a second cause is needed.

**Surprise 2: the RPH forecast is noisier than RPH itself.** The airline yield forecast has a log-error SD of 0.100
on tune, while weekday-demeaned, detrended daily log RPH has an SD of only 0.057. A forecast that adds variance is
mis-specified. Candidate explanations: (i) trend extrapolation of a driftless series; (ii) an over-reactive level.
Removing the trend (local level with a fixed weekday profile) cut the SD to 0.086 and the revenue MAE to 548.71 —
(i) is part of it. But a crude "last 28 days" smoother was still better (522.57), so (ii) must be at work: the level
is chasing something. The best explanation consistent with the decaying autocorrelation of §2.6 and with the event
weekends of `fleet_behaviour.ipynb` is a **short-lived transient**. Its testable predictions were: adding an AR(1)
state will (a) shrink the estimated level variance, (b) improve multi-step accuracy, (c) with a gain that grows with
horizon. All three held: $\sigma^2_\mu$ fell six-fold ($5.65\times10^{-4}\to9\times10^{-5}$), the tune MAE fell to
516.69, and the improvement over the incumbent rises from −12.3 at h 1–7 to −50.9 at h 15–28. An *information*
gain would have done the opposite (§2.3, consequence ii), so the horizon profile itself discriminates between the two
mechanisms.

**Surprise 3: hours-weighting helps little on tune but more elsewhere — for a different reason than predicted.**
Against the homoscedastic transient model the hours-weighted one gains 1.95 on tune, 6.35 on early and 17.50 on the
festive fold. P3 attributed the benefit to low-hours *target* days, but the weights act only on *training* days, and
the festive training window holds no festive day at all, so P3's stated mechanism cannot explain the festive gain.
The better explanation is efficiency: precision weighting is a generalised-least-squares correction whose value
shrinks as the sample grows (an $O(1/n)$ estimation effect), and the three folds have training windows of 80 days
(festive), 102–179 days (early) and 186–354 days (tune) — exactly the order of the gains. On short windows each noisy
20-hour Wednesday RPH weighs heavily in the weekday profile and level; on long ones it averages out.

**Surprise 4: drift helps early, hurts tune.** Early (Jan–Mar 2026) was a period of rising RPH (£17.65 → £18.24 per
month), tune (Apr–Sep) a period of flat RPH (about £19). A drift term must win in the first and lose in the second,
and it did (398.94 against 427.21 early; 543.70 against 516.69 tune), while widening the yield error SD from 0.0745
to 0.1045 on tune — the $h^2\operatorname{Var}\hat\delta$ term of §2.4c made visible. With monthly RPH near a random
walk, driftless is the safer prior.

**Why the three-way route is better on early and riskier on tune.** Active drivers are a high-signal measure of
capacity (a count, with no division noise). Around the early fold, active drivers moved 25.96, 25.08, 27.04 per working
day (Jan, Feb, Mar 2026) while hours per active driver moved 6.51, 6.70, 6.83; separating the two stocks helped
(404.41 against 427.21). In early April the rota was rebuilt (active drivers jumped from 27.0 in March to 30.2 in
April) and the airline on $\ln A$ extrapolated the jump, costing two origins about £215 each. The two hours forecasts
err differently, which is why their average beats both.

**Why product routes do well on the festive fold — and what that fold does *not* test.** At the festive pseudo-origin
(19 Dec 2025) the training window holds no festive day and no bank holiday, so *no* calendar column varies: the
incumbent's regressors, the overlay and the yield filter's calendar terms are all empty, and every model is
calendar-blind (the base-check run in §8 confirms it: base + overlay and the registered model give identical festive
forecasts). The fold therefore measures how each route extrapolates into an unflagged collapse. In the run-up, hours
were falling (183.3 h a day in Nov 2025, 175.5 h in 1–19 Dec) while yield was rising (£16.51 → £17.81 per hour), so
revenue per day rose (£3,027 → £3,127). The direct route extrapolates the netted revenue trend and over-forecast
heavily (bias −611); product routes extrapolate the falling capacity and hold (HWYF) or extend (airline) the yield,
and over-forecast less (bias −142 to −445; month totals 1.4 % for `capacity_hours_hwyf` against 15.5 %). This is the
same decomposition mechanism, not calendar skill. Descriptively, the full-window airline fits do say that Christmas is
a capacity event — calendar coefficients −0.496 (festive) on $\ln H$ against +0.006 on $\ln P$ — but the festive fold
cannot test that.

**Why structural models do badly on tune.** A homoscedastic Gaussian BSM on $\ln H$ must explain Wednesday swings
(2.6 h to 210 h) with one irregular variance (fitted SD ≈ 0.24), which then swamps the level and slope signals; the
airline's per-weekday seasonal MA copes, and so does the incumbent. The joint covariance cannot repair a
mis-specified marginal.

**Reconciling Part III.** Part III found the ratio route (revenue ÷ hours, both by damped trend) the worst monthly RPH
forecaster and "last month's RPH" the best. Here the mirror holds: the ratio of two independently forecast trending
series is the worst 28-day RPH forecaster (0.973 £/h), and a direct, smooth yield forecast is the best (HWYF-AR 0.603
£/h on tune). The two findings are one principle: **forecast the slow, nearly driftless quantity (yield) directly
and the trending quantity (capacity) with a trending model; never recover one from a quotient or product of two
trending forecasts made in the same class.**

---

## 7. Verdict on the hypothesis

**H3 as pre-registered — refuted.** With the same model class on components and on revenue, the product route is
worse in the incumbent's class (+36.39, interval [+2.35, +73.50]) and in the structural class (+61.11), and ties in the
ETS class (−1.66, interval about ±80). The information-set advantage is real but, at about 0.2 % of MSE, invisible;
independent component models give it back through the division-noise cancellation penalty.

**H3′ (reformulated after abduction): the decomposition pays when each component gets the model class its dynamics
demand — supported on tune and festive, mixed on early.** `capacity_hours_hwyf`: −33.55 on tune, interval
[−67.43, −4.01], 16/25 wins; −2.52 on early (interval spans 0); festive 630.20 against 703.10. `capacity_3way_hwyf`:
−34.94 on tune (interval spans 0), −25.32 on early (interval [−47.26, −3.38]); festive 621.59. Their average: −45.71
on tune ([−95.0, −6.6]), −21.26 on early. The gain is a *structure* gain (a transient, driftless, fixed-profile yield
that the aggregate cannot be told about), not an *information* gain, and it is made possible only because the yield
is observed separately.

---

## 8. Recommendations for the engine assembly

1. **Put `capacity_hours_hwyf` and `capacity_3way_hwyf` in the model-confidence-set pool.** They are the stream's
   best single models and differ from the incumbent in structure, which makes them good combination partners. Their
   log-average (tune 504.53, early 408.47, festive 617.76) is the strongest S3 result; reproduce it with
   `protocol.combine(errors, ["capacity_hours_hwyf", "capacity_3way_hwyf"], name)`.
2. **Use HWYF-AR as the engine's yield module** wherever RPH is reported or capacity scenarios are run (e.g. "what if
   we add five drivers?" = change $\hat A$, keep $\hat P$): its 28-day RPH MAE is £0.60/h on tune against £0.96/h for
   the airline yield and £0.97/h for the ratio route. Expect it to lag rising yield by about £0.2/h.
3. **Do not use same-class product routes, the SUTSE models, or a yield drift.** They lose on tune, and the joint
   covariance buys almost nothing.
4. **Calendar overlays probably belong to capacity.** In the full-window fits the festive effect lives in hours
   (−0.50 log) not yield (≈0), so an S5 overlay transferred from the Uber-era Christmases may be better expressed on
   hours or active-driver shares than on revenue (descriptive evidence only; no fold tests it). For re-pairing with a
   better overlay, `BASES` exposes calendar-free versions: `capacity_hours_hwyf_adj`, `capacity_3way_hwyf_adj`
   (adjusted components, no calendar terms), plus the structural and ETS bases. A check run
   (`scratch/S3/base_check_out.txt`, not registered) shows the base works with the incumbent overlay:
   `capacity_hours_hwyf_adj` + `overlay_incumbent` scores tune 518.58 (−31.66, [−68.75, −0.52]), early 418.59
   (−11.14, [−54.43, +32.15]), festive 630.20. The registered HWYF candidates carry their own calendar terms (airline
   regressors on hours, calendar indicators in the yield filter) and are holiday-capable as they stand.
5. **Intervals (S6).** Component errors are negatively correlated (−0.35 to −0.40 overall, −0.51 at h 29–43), so
   intervals built by adding independent component quantiles would be too wide; calibrate on revenue log errors.
6. **Christmas 2026.** Christmas Eve and New Year's Eve fall on Thursdays, so their hours behaviour is not that of the
   2025 festive Wednesdays; the yield filter's festive-peak coefficient (+0.14 on $\ln P$) is estimated from two days
   and should be treated as weak evidence.

---

## 9. Limitations

- **One tune regime.** RPH was flat in Apr–Sep 2026; a driftless yield filter is favoured there. The early fold
  (rising RPH) shows the cost: `capacity_hours_hwyf` gains nothing on early. A late-2026 rise in RPH (rolling-7 median
  £19.83 → £21.82 at the end of November, `daily_dashboard.ipynb`) would bias it low.
- **Festive evidence is one origin, and calendar-blind.** The festive-fold gains are a single 43-day window, and at
  that origin no calendar column varies in the Bolt-era training window, so the fold tests trend extrapolation into
  an unflagged collapse, not festive handling (§6).
- **Active drivers are Bolt-only.** $A_t$ comes from the Bolt driver-day panel while $H_t$ includes the few Autocab
  hours; $U_t$ absorbs the difference, so the identity holds but $U$ is slightly contaminated. The 0.25 h threshold
  is borrowed, not tuned.
- **Plug-in theory is approximate.** §5.5 uses weekly local levels without trend or seasonality and identifies
  covariances from three univariate fits; it is an order-of-magnitude check, not a test.
- **Descriptives over the whole research window.** The weekday profiles, autocorrelations and airline parameters of
  §2.6 use data to 6 Nov 2026; they shaped the hypotheses, while every backtest number is origin-honest.
- **Exploration on tune.** The yield and hours experiments of §5.4–5.5 were run on all folds and read on tune first.
  The registered HWYF-AR has no tuned window or threshold (all its parameters are fitted by ML at each origin), but
  the choice of transient-plus-level was made after seeing tune results; the early and festive folds are the guard.
- **Bootstrap intervals** depend slightly on the set of models scored together (shared random stream in the harness).
- **Run time.** `capacity_sutse_full` took 522 s with other streams and a second job of mine running, above the
  ~6-minute guide, and 330 s on a re-run with less contention; it is a theory test, not an assembly candidate (it fits
  the diagonal model first as a warm start, which roughly doubles its cost).

---

## References

- Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly* 20, 451–468.
- Borjas, G. J. (1980). The relationship between wages and weekly hours of work: the role of division bias.
  *Journal of Human Resources* 15, 409–423.
- Box, G. E. P. & Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.
- Durbin, J. & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed. Oxford University Press.
- Gardner, E. S. & McKenzie, E. (1985). Forecasting trends in time series. *Management Science* 31, 1237–1246.
- Granger, C. W. J. & Morris, M. J. (1976). Time series modelling and interpretation. *JRSS A* 139, 246–257.
- Grunfeld, Y. & Griliches, Z. (1960). Is aggregation necessarily bad? *Review of Economics and Statistics* 42, 1–13.
- Hansen, P. R., Lunde, A. & Nason, J. M. (2011). The model confidence set. *Econometrica* 79, 453–497.
- Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*. Cambridge University Press.
- Hendry, D. F. & Hubrich, K. (2011). Combining disaggregate forecasts or combining disaggregate information to
  forecast an aggregate. *Journal of Business & Economic Statistics* 29, 216–227.
- Hyndman, R. J., Koehler, A. B., Ord, J. K. & Snyder, R. D. (2008). *Forecasting with Exponential Smoothing: The
  State Space Approach*. Springer.
- Kohn, R. (1982). When is an aggregate of a time series efficiently forecast by its past? *Journal of Econometrics*
  18, 337–349.
- Lütkepohl, H. (1984). Forecasting contemporaneously aggregated vector ARMA processes. *Journal of Business &
  Economic Statistics* 2, 201–214; (1987). *Forecasting Aggregated Vector ARMA Processes*. Springer.
- Muth, J. F. (1960). Optimal properties of exponentially weighted forecasts. *JASA* 55, 299–306.
- Politis, D. N. & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In *Exploring the
  Limits of Bootstrap*, Wiley.
- Rose, D. E. (1977). Forecasting aggregates of independent ARIMA processes. *Journal of Econometrics* 5, 323–345.
- Tiao, G. C. & Guttman, I. (1980). Forecasting contemporal aggregates of multiple time series. *Journal of
  Econometrics* 12, 219–230.
