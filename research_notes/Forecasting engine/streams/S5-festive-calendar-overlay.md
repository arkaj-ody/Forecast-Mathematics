---
title: "S5 — Festive and calendar overlay (hypothesis H5)"
type: stream-notes
stream: S5 festive
created: 2026-12-24
status: complete, awaiting independent verification
module: forecast_engine/candidates/festive.py
scratch: exports/revenue_forecast/engine/scratch/festive/
backtests: exports/revenue_forecast/engine/backtests/festive_*__{tune,early,festive}.csv
verdict: H5 confirmed, with one qualification (section 7)
---

# S5 — Festive and calendar overlay

**In one paragraph.** Part I reads its festive weights off a single Christmas (2025). This stream pools all
three Christmases in the revenue series, 2023 and 2024 from the Uber era and 2025 from the Bolt era. It does so
through a hierarchical model of festive *log ratios* with season precision weights, plus a separate
random-walk-pooled model of bank holidays. Selected by leave-one-season-out (LOSO) error, the overlay predicts
held-out festive log ratios with a mean absolute error (MAE) of **0.184 log points**, against **0.247** for
Part I's single-season dummies; the paired difference is −0.063 (SE 0.027). On the festive fold (one origin,
19 Dec 2025, when only 2023 and 2024 were available), a calendar-free airline SARIMA plus this overlay scores
**£280.07/day**. The comparators are £703.10 for the incumbent, which has no festive information at that origin,
and £395.01 for single-season Part I dummies on the same base. On the tune fold, the incumbent's own structure
with the festive part transplanted is identical to the incumbent (£550.24). The calendar-free version scores
£547.81 (−2.43, 90% interval [−8.33, +4.54]). The Wednesday-versus-eve confound is settled for the *festive-Wednesday*
reading. Leave-one-season-out, the uplift on rest-day Wednesdays in the festive fortnight attaches to the
Wednesday, not to the eve, and it is a constant multiple rather than a fixed fraction of the rest-day gap.

---

## 1 Question and hypothesis

The forecast window for the live forecast (20 Dec 2026 – 31 Jan 2027) contains Christmas, New Year and the
January recovery. These are the days on which the incumbent is weakest. Its festive regression (festive working
days −40%, festive Wednesdays +242%, peak days a further −47%, bank holidays +23%) is estimated from one season,
so every one of those four numbers is a single draw. Two features make 2026 harder still. Christmas Eve and
New Year's Eve fall on **Thursdays**, and the Wednesdays of the festive fortnight (23 and 30 Dec) are not eves.

**H5 (pre-registered).** Pooling three Christmases (2023, 2024, 2025) lowers (i) the leave-one-season-out error
of festive-day log ratios and (ii) the festive-fold MAE, relative to single-season dummies. *Falsified if* the
LOSO error or the festive-fold MAE is not lower.

Sub-questions set for this stream:

- (a) Which day-type taxonomy, chosen by evidence?
- (b) How should seasons be weighted when fleets differed six-fold?
- (c) Did the 2025 festive-Wednesday uplift belong to the Wednesday or to the eve?
- (d) What is the bank-holiday effect when every bank holiday in the history is pooled?
- (e) What does the recommended overlay imply, day by day, for 20 Dec 2026 – 31 Jan 2027?

## 2 First principles and derivations (deduction)

### 2.1 Why calendar effects are multiplicative, and why that makes pooling possible

Let $R_t$ be dashboard revenue (ex VAT) and $y_t=\log R_t$. A calendar effect is a property of *demand and
driver behaviour on that date*. A fleet of $N$ drivers facing a holiday that halves trips per driver loses half
its revenue whatever $N$ is. Hence

$$R_t = B_t\,e^{c_t}\,\varepsilon_t \quad\Longleftrightarrow\quad y_t = b_t + c_t + e_t,$$

where $B_t$ is the ordinary-day revenue a calendar-free base model forecasts, $c_t$ the calendar log effect
(0 on ordinary days) and $e_t$ noise. Two facts in this series support the multiplicative form. The pound SD
rises with level (correlation +0.86) while the SD of $y_t$ does not. And the fleet grew from about 7 drivers at
Christmas 2023, to about 27 at Christmas 2024, to about 45 at Christmas 2025. An additive pound effect estimated
on a 7-driver fleet is meaningless for a 45-driver fleet; a *ratio* can transfer. This is the only reason the
Uber-era Christmases are usable at all, and the LOSO evidence in section 5 is the test of whether they really
transfer.

### 2.2 The same-weekday reference and the observed festive log ratio

For season $s$ (the Christmas of year $s$), let $\mathcal C_s$ be the clean days of two reference windows,
17 Nov–14 Dec and 19 Jan–15 Feb, excluding bank holidays and load glitches. Over $\mathcal C_s$ fit by
ordinary least squares, with one trimming pass at 4 robust SDs computed separately for working days and
Wednesdays:

$$y_t=\alpha_{s,k(t)}+\delta_s\,\frac{t-\bar t_s}{7}+\eta_t ,$$

with $k(t)$ the weekday and $\delta_s$ a common weekly trend. The *festive log ratio* of a day $t$ in the analysis
window 18 Dec–18 Jan is

$$r_{s,t}=y_t-\hat\alpha_{s,k(t)}-\hat\delta_s\,\frac{t-\bar t_s}{7}.$$

Its sampling variance has two parts. One is the day's own noise, $\sigma^2_{s,g}$, estimated from the
reference residuals separately for regime $g\in\{\text{working},\text{Wednesday}\}$. The other is the error of
the reference itself, $\sigma^2_{s,g}\,h_t$ with $h_t=\mathbf x_t^{\top}(X_s^{\top}X_s)^{-1}\mathbf x_t$. So

$$V_{s,t}=\sigma^2_{s,g(t)}\,(1+h_t).$$

The reference is two-sided on purpose. The harness trains calendar-free bases on `calendar_adjusted`, which
replaces flagged days by the mean of up to three clean same-weekday neighbours on each side, i.e. a two-sided
local level. The overlay must therefore measure effects against the same kind of level.

The reference also yields two structural quantities per season. The **weekday index** is
$w_s(k)=\hat\alpha_{s,k}-\tfrac16\sum_{k'\neq\mathrm{Wed}}\hat\alpha_{s,k'}$. The **rest-day depth** is
$q_s=\tfrac12(\hat\alpha_{s,\mathrm{Tue}}+\hat\alpha_{s,\mathrm{Thu}})-\hat\alpha_{s,\mathrm{Wed}}$, so a normal
Wednesday earns a share $\pi_{W,s}=e^{-q_s}$ of a working-day-equivalent level.

### 2.3 The hierarchical model

Let $d(t)$ be the day type of $t$ (section 2.7 and 5.3 choose the taxonomy) and $\mathbf x_t$ its design row
(day-type dummies plus the Wednesday channel). Then

$$r_{s,t}=\mathbf x_t^{\top}\boldsymbol\theta+a_{s,d(t)}+u_s+e_{s,t},\qquad
a_{s,d}\sim N(0,\tau_c^2),\; u_s\sim N(0,\tau_s^2),\; e_{s,t}\sim N(0,V_{s,t}),$$

with all three mutually independent. Here $a_{s,d}$ is a season × day-type deviation (this season's Boxing Day
was unusually deep) and $u_s$ a season-wide shift (this whole festive fortnight was deeper). Stacking all
observations,

$$\mathbf r=X\boldsymbol\theta+Z_c\mathbf a+Z_s\mathbf u+\mathbf e,\qquad
\Sigma=\operatorname{diag}(V)+\tau_c^2Z_cZ_c^{\top}+\tau_s^2Z_sZ_s^{\top}.$$

### 2.4 Estimator and the predictive distribution for a new season

With a weak ridge prior $\boldsymbol\theta\sim N(\mathbf 0,\lambda^2I)$, $\lambda=1$ log point (it matters only
for effects that the training seasons cannot identify), the posterior mean and covariance given the variance
components are the generalised-least-squares (GLS) expressions

$$\hat{\boldsymbol\theta}=\big(X^{\top}\Sigma^{-1}X+\lambda^{-2}I\big)^{-1}X^{\top}\Sigma^{-1}\mathbf r,\qquad
\operatorname{Cov}(\hat{\boldsymbol\theta})=\big(X^{\top}\Sigma^{-1}X+\lambda^{-2}I\big)^{-1}.$$

Plugging estimated variance components into a Bayesian posterior is what makes this *empirical* Bayes. In the
simplest case (one day type, no prior, one day per cell) this collapses to the familiar precision-weighted mean
$\hat\mu_d=\sum_s w_{s}\bar r_{s,d}/\sum_s w_s$ with $w_s=1/(\tau_c^2+\tau_s^2+V_{s,d})$. The empirical-Bayes
posterior of an *observed* season's own effect shrinks its raw ratio towards $\hat\mu_d$ by the factor
$\tau_c^2/(\tau_c^2+\bar V_{s,d}/n_{s,d})$.

A **new** season $s^\*$ contributes no data, so its effects are $\mathbf x_t^\top\boldsymbol\theta+a_{s^\*,d}+u_{s^\*}$.
The overlay's predictive mean and variance are

$$\hat c_t=\mathbf x_t^{\top}\hat{\boldsymbol\theta},\qquad
\operatorname{Var}(c_t)=\mathbf x_t^{\top}\operatorname{Cov}(\hat{\boldsymbol\theta})\,\mathbf x_t+\tau_c^2+\tau_s^2 .$$

The daily noise $e$ is excluded because the base's own error already carries it. Two days $t,t'$ of the new
season covary:

$$\operatorname{Cov}(c_t,c_{t'})=\mathbf x_t^{\top}\operatorname{Cov}(\hat{\boldsymbol\theta})\mathbf x_{t'}+\tau_s^2+\tau_c^2\,\mathbb 1[d(t)=d(t')] .$$

The consequence for weekly and monthly totals is that festive errors are positively correlated, so a total's
variance is *not* the sum of the daily variances.

### 2.5 Method-of-moments estimators of the variance components

Take working weights $W_0=\operatorname{diag}(V)^{-1}$ (that is, $\tau=0$). Let
$A=X^{\top}W_0X+\lambda^{-2}I$, the residual-forming matrix $M=W_0-W_0XA^{-1}X^{\top}W_0$, and the generalised
Cochran statistic $Q=\mathbf r^{\top}M\mathbf r$. For any quadratic form,
$\mathbb E[\mathbf r^{\top}M\mathbf r]=\operatorname{tr}(M\Sigma)+\boldsymbol\theta^{\top}X^{\top}MX\boldsymbol\theta$.
Since $MX=\lambda^{-2}W_0XA^{-1}\to0$, the second term vanishes. Using $\operatorname{tr}(M\operatorname{diag}V)=n-p$,
with $p=\operatorname{tr}(A^{-1}X^{\top}W_0X)$ the effective number of parameters:

$$\mathbb E[Q]=(n-p)+\tau_c^2\operatorname{tr}(Z_c^{\top}MZ_c)+\tau_s^2\operatorname{tr}(Z_s^{\top}MZ_s).$$

One equation cannot give two unknowns. A second comes from refitting with season fixed effects,
$X_s=[X,\,Z_s]$. Its residual-forming matrix $M_s$ annihilates $Z_s$, so $\tau_s^2$ drops out:

$$\mathbb E[Q_s]=(n-p_s)+\tau_c^2\operatorname{tr}(Z_c^{\top}M_sZ_c).$$

Solving in sequence and truncating at zero gives

$$\hat\tau_c^2=\max\!\Big(0,\tfrac{Q_s-(n-p_s)}{\operatorname{tr}(Z_c^{\top}M_sZ_c)}\Big),\qquad
\hat\tau_s^2=\max\!\Big(0,\tfrac{Q-(n-p)-\hat\tau_c^2\operatorname{tr}(Z_c^{\top}MZ_c)}{\operatorname{tr}(Z_s^{\top}MZ_s)}\Big).$$

This is Henderson's *method III* (fitting constants) in GLS form. With one day type and $\tau_s^2\equiv0$ it
reduces to the DerSimonian–Laird estimator of meta-analysis.

### 2.6 Noise-scaled heterogeneity (invented; derivation in section 4.1)

Under additive heterogeneity, a large $\hat\tau^2$ drives the weights $1/(\tau^2+V_s)$ towards *equality*.
The 7-driver 2023 season would then count as much as the 45-driver 2025 season, which is absurd here. Section
4.1 derives the alternative $\operatorname{Var}(a_{s,d})=\phi_c\,\sigma_s^2$ and
$\operatorname{Var}(u_s)=\phi_s\,\sigma_s^2$. Under it, the method-of-moments machinery above is unchanged once
the columns of $Z_c,Z_s$ are multiplied by $\sigma_s$.

### 2.7 The Wednesday channel: three encodings and the predictions that separate them

A normal Wednesday earns $L_t\pi_W$, where $L_t$ is the working-day-equivalent level (log-mean of Tuesday and
Thursday) and $\pi_W=e^{-q}$ the rest-day participation share. A working day of festive type $d$ earns
$L_te^{\mu_d}$. For a Wednesday of type $d$ inside the Part I window (22 Dec–4 Jan) there are three readings.

| Reading | Revenue | Log ratio to a normal Wednesday |
|---|---|---|
| **A, eve** | $L e^{\mu_d}\pi_W e^{\gamma_{\rm eve}\mathbb 1[\text{eve}]}$ | $\mu_d+\gamma_{\rm eve}\mathbb 1[\text{eve}]$ |
| **B, festive Wednesday (constant)** | $L e^{\mu_d}\pi_W e^{\gamma}$ | $\mu_d+\gamma$ |
| **B′, participation (invented, section 4.2)** | $L e^{\mu_d}\pi_W^{\,1-\kappa}$ | $\mu_d+\kappa q_s$ |

These readings make different predictions:

- *On 2024* (no Wednesday eve; the festive Wednesdays were Christmas Day and New Year's Day). A predicts no
  uplift on 25 Dec and 1 Jan; B and B′ predict one.
- *On 2025's level against working days.* If the 2025 eves were uplifted *because they were eves*, i.e. worked
  as working-day eves, they should sit near the working-day eve ratio of about 0.5–0.7 of working level. Under B
  they sit at $\pi_We^{\mu_d+\gamma}$, far below working level.
- *B against B′.* The rest-day depth rose from $q_{2024}=1.84$ to $q_{2025}=2.38$. B′ therefore predicts a 2025
  uplift 29% larger, in log points, than 2024's; B predicts equal uplifts.
- *For 2026* ($q=2.94$ in the eight weeks to 6 Nov 2026), the three readings give 23 and 30 Dec at about 0.75×,
  3.2× and 4.9× a normal late-2026 Wednesday respectively.

### 2.8 Bank holidays: random-walk pooling and a prequential discount

For occurrence $j$ of kind $k$ (Good Friday, or bank-holiday Monday: Easter, May, August):
$r_j=m_k(t_j)+e_j$. The effect $m_k$ follows a random walk in calendar time,
$\operatorname{Var}(m_k(T)-m_k(t_j))=\sigma_\eta^2\,(T-t_j)$ with time in years. Predicting $m_k(T)$ from past
occurrences, and treating them as conditionally independent (which ignores their shared increments), gives the
precision weights

$$w_j=\frac{1}{V_j+\sigma_\eta^2\,(T-t_j)+\tau^2},$$

a soft exponential discount of older holidays, with a DerSimonian–Laird $\tau^2$ and an $N(0,0.5^2)$ prior on
top. Here $r_j$ is the log ratio to up to three clean same-weekday neighbours on each side (only those in hist)
and $V_j$ comes from a robust local 7-day-difference SD. The discount $\sigma_\eta^2$ is chosen **inside the
overlay at every origin** by maximising the *prequential* log score
$\sum_j\log p(r_j\mid r_{<j})$ over the grid {0, 0.02, 0.05, 0.1, 0.3, 1.0}. Prequential means each holiday is
scored by its one-step-ahead predictive density given only earlier holidays. The choice uses only hist and is
therefore causal.

### 2.9 Composition with a base, and the absorption correction

The forecast is $\hat y_{T+h}=\hat b_{T+h}+\hat c_{T+h}$ (`baselines.with_overlay`). The harness adjusts only
Part I's flagged days, i.e. 22 Dec–4 Jan and bank holidays. Two of the types found here lie outside that window:
the pre-Christmas days (18–21 Dec) and the recovery fortnight (5–18 Jan). If the origin lies *inside* such a
block, the base's local level already carries part of the block's effect, and adding the full effect
double-counts. Approximating the base's level by the mean of the last $m=7$ days, the absorbed share is
$\varsigma_t=\#\{u\in(T-7,T]:d(u)=d(t)\}/7$, and the overlay applies $(1-\varsigma_t)\hat\mu_{d(t)}$ (section
4.3). Core-window days are replaced in the base's training series, so they are never absorbed.

## 3 Established methods used, with references

- **Multiplicative holiday effects in log models.** Bell, W. R. & Hillmer, S. C. (1983), *Modeling time series
  with calendar variation*, JASA 78, 526–534; Findley, D. F. et al. (1998), *New capabilities and methods of the
  X-12-ARIMA seasonal-adjustment program*, JBES 16, 127–152.
- **Random-effects pooling.** DerSimonian, R. & Laird, N. (1986), *Meta-analysis in clinical trials*,
  Controlled Clinical Trials 7, 177–188. Henderson, C. R. (1953), *Estimation of variance and covariance
  components*, Biometrics 9, 226–252 (method III). Thompson, S. G. & Sharp, S. J. (1999), *Explaining
  heterogeneity in meta-analysis*, Statistics in Medicine 18, 2693–2708 (multiplicative heterogeneity, the
  nearest relative of section 2.6).
- **Empirical Bayes and hierarchical models.** Efron, B. & Morris, C. (1975), JASA 70, 311–319. Morris, C. N.
  (1983), *Parametric empirical Bayes inference*, JASA 78, 47–55. Gelman, A. et al. (2013), *Bayesian Data
  Analysis*, 3rd ed., ch. 5. Raudenbush, S. W. & Bryk, A. S. (2002), *Hierarchical Linear Models*, 2nd ed.
- **Random-walk (local-level) parameters.** Harvey, A. C. (1989), *Forecasting, Structural Time Series Models
  and the Kalman Filter*.
- **Prequential scoring.** Dawid, A. P. (1984), *The prequential approach*, JRSS A 147, 278–292.
- **Bases.** Box, G. E. P. & Jenkins, G. M. (1976), airline model ARIMA(0,1,1)(0,1,1)$_7$. Hyndman, R. J.
  et al. (2008), *Forecasting with Exponential Smoothing*.
- **Model choice and inference.** Breiman, L. et al. (1984), *Classification and Regression Trees*, and Hastie,
  Tibshirani & Friedman (2009) §7.10, for the one-standard-error rule. Politis, D. N. & Romano, J. P. (1992) for
  the circular block bootstrap used by the harness. Hansen, Lunde & Nason (2011) for the harness's model
  confidence set.
- **Prior art in this project, built upon.** `revenue_forecast.ipynb` Part I §5.3 supplies the four calendar
  columns, the single-season weights and the observation that the two festive Wednesdays of 2025 were 2.1× and
  3.0× a normal Wednesday. `forecast_engine/calendar.py` supplies the causal `calendar_adjusted`, whose
  two-sided level fixes the reference in section 2.2. `daily_dashboard.ipynb` cell 44 has the England
  bank-holiday and notable-days generator, with substitute days such as Monday 28 Dec 2026; its "event weekend"
  suggestion motivated testing the pre-Christmas and post-festive blocks. `fleet_behaviour.ipynb` treats the
  Wednesday as a separate regime and notes "day after rest day" behaviour. That motivated keeping Wednesdays in a
  separate noise regime and modelling the festive Wednesday as a participation question, not a weekday dummy.

## 4 Invented techniques

### 4.1 Noise-scaled (fleet-size-proportional) heterogeneity

**Statement.** Model the season-level deviations as $\operatorname{Var}(a_{s,d})=\phi_c\sigma_s^2$ and
$\operatorname{Var}(u_s)=\phi_s\sigma_s^2$, with $\sigma_s^2$ the season's daily working-day noise variance and
$\phi_c,\phi_s$ dimensionless. Estimate $\phi$ by the two-equation method of moments of section 2.5 applied to
$\tilde Z_c=\operatorname{diag}(\sigma_{s(t)})Z_c$ and $\tilde Z_s=\operatorname{diag}(\sigma_{s(t)})Z_s$.

**Derivation.** The fleet's log ratio on day $t$ is, to first order (the delta method),
$r_t\approx\sum_i\omega_i\rho_{i,t}$, where $\rho_{i,t}$ is driver $i$'s ratio and
$\omega_i=B_i/\sum_jB_j$ the driver's revenue share. Write $\rho_{i,t}=\mu_d+\zeta_{i,d}+\xi_{i,t}$, where
$\zeta_{i,d}$ is a persistent personal festive choice (works Christmas week or not) and $\xi_{i,t}$ day-to-day
idiosyncrasy. With $N_{\rm eff}=1/\sum\omega_i^2$:

$$\operatorname{Var}(a_{s,d})=\operatorname{Var}\Big(\sum_i\omega_i\zeta_{i,d}\Big)\approx\frac{\omega_\zeta^2}{N_{{\rm eff},s}},\qquad
\sigma_s^2\approx\frac{\sigma_\xi^2}{N_{{\rm eff},s}}+\text{common shocks}.$$

Both scale as $1/N_{\rm eff}$, so their ratio $\phi_c=\omega_\zeta^2/\sigma_\xi^2$ is free of the season. The
data agree: $\sigma_s^2N$ is 0.34 (2023: $\sigma=0.221$, about 7 drivers), 0.53 (2024: 0.140, about 27) and 0.28
(2025: 0.079, about 45), roughly constant where $\sigma^2$ itself varies eight-fold.

**Why it should help.** A season's weight is now proportional to $1/\sigma_s^2$ however large the heterogeneity,
so a tiny, noisy fleet never receives equalised weight. The new season's predictive variance
$\phi_c\sigma_\*^2$ uses the *current* fleet's noise, so overlay uncertainty shrinks as the fleet grows.

**Outcome (section 5.3).** LOSO MAE 0.184, against 0.203 for additive DerSimonian–Laird and 0.226 for fixed-effect
pooling of the same taxonomy. **Adopted.** Its predictive SDs are about twice too wide (section 5.8).

### 4.2 Rest-day participation channel ($\kappa q_s$)

**Statement.** On a festive Wednesday the rest-day participation share rises geometrically from $\pi_W$ towards 1,
$\pi_t=\pi_W^{1-\kappa}$. Hence $\log(R_t/R_{\rm normal\,Wed})=\mu_d+\kappa q_s$, with one $\kappa$ shared by all
seasons.

**Derivation and motivation.** It is invariant to the depth of the rest-day regime: $q$ was 1.84 in 2024, 2.38
in 2025 and 2.94 by late 2026. Its appeal is dimensional: a constant uplift learnt when Wednesday was 16% of a
working day cannot be the same number when Wednesday is 5% of one, unless participation scales.

**Outcome.** **Refuted.** LOSO MAE 0.223 against 0.184 for the constant uplift (B). On the festive fold it gives
Wednesday MAE £512.0 against £57.9 for B, with total MAE £349.1 against £280.1. The implied $\kappa$ is not
stable: 0.52 and 1.08 in 2024 against 0.46 and 0.68 in 2025 (section 5.4). The abductive reading is in section 6.

### 4.3 Partial-absorption correction for unadjusted near-festive blocks

**Statement.** As in section 2.9, scale a non-core block's effect by $1-\varsigma_t$.

**Why.** It removes a double count that the base-plus-overlay composition otherwise creates whenever the origin
sits inside a block that the harness does not adjust.

**Outcome.** The double count was found abductively. On the early fold the festive-only overlay first *raised*
MAE above the incumbent overlay's £412.24 (SARIMA-on-adjusted base). The excess came from origin 10 Jan 2026,
whose base had already seen 5–10 Jan. Saved reproduction with the final taxonomy
(`absorption_early_errors.csv`): correction off £420.27, correction on £413.30. The gain is concentrated at
origin 10 Jan (£614.7 → £545.3) and origin 17 Jan (£360.3 → £346.0). **Adopted.**

### 4.4 Prequential random-walk discount for bank holidays

**Statement.** Section 2.8: the pooled bank-holiday effect by kind, with the random-walk discount chosen at each
origin by the prequential log score.

**Outcome (section 5.7).**

- Leave-future-out MAE is 0.212 over the 8 Bolt-era holidays, against 0.255 for "no effect" and 0.262 for
  exchangeable pooling.
- On the tune fold it lowers bank-holiday-day MAE to £432, against £574 for the incumbent's in-model
  coefficient, and lowers fold MAE by 9.4 against no bank-holiday effect.
- On the early fold it *raises* bank-holiday-day MAE to £732 against £417. The Uber-era Good Fridays (−0.94,
  −0.31, −0.48) predicted −0.30 for Good Friday 2026, which came in at −0.12.

**Mixed; adopted in the calendar-free candidates only.** It does not touch the Dec–Jan forecast window, which
has no non-festive bank holiday.

### 4.5 Festive transplant into the incumbent

**Statement.** Keep Part I's SARIMAX exactly. Its festive dummies still absorb past festive days in training, but
in the forecast they are set to zero and the pooled overlay (without bank holidays) is added; the in-model
bank-holiday coefficient is kept.

**Why.** It isolates the festive question from every other modelling choice.

**Outcome.** Tune identical to the incumbent (£550.24). Early £430.51 (+0.78, from one origin inside the
recovery block). Festive £280.07 against £703.10. **Adopted** as the zero-risk drop-in.

## 5 Experiments and results (induction)

Every number below comes from saved files. These are the harness backtests in
`exports/revenue_forecast/engine/backtests/`, and the scratch outputs in
`exports/revenue_forecast/engine/scratch/festive/`: `loso_*.csv`, `festive_fold_grid2.csv`,
`single_vs_pooled_festive.csv`, `ablation_errors.csv`, `bh_eval.csv`, `preview_2026.csv` and
`report_tables_out.txt`.

### 5.1 The three seasons

Load glitches were removed as impossible days: online hours > 3 but revenue per online hour < £2.5. They are
14 Dec 2023, 12 Sep 2024, 6 Oct 2024, 25 Nov 2024, 28 Jan 2025, 6 Feb 2025 and 10–12 Apr 2025. Days with no
revenue (17 Wednesdays in 2023) are missing, not zero.

| Season | Drivers at Christmas | $\sigma$ working days | $\sigma$ Wednesdays | $q_s$ (normal Wed / Tue–Thu level) | Reference trend / week |
|---|---|---|---|---|---|
| 2023 (Uber) | ≈7 | 0.221 | 0.234 | 1.57 (0.208) | +0.075 |
| 2024 (Uber) | ≈27 | 0.140 | 0.723 | 1.84 (0.159) | −0.024 |
| 2025 (Bolt) | ≈45 | 0.079 | 0.185 | 2.38 (0.093) | +0.001 |
| Recent, 8 weeks to 19 Dec 2025 | | 0.131 | | 2.31 (0.099) | |
| Recent, 8 weeks to 6 Nov 2026 | | 0.090 | | 2.94 (0.053) | |

The Wednesday was already a low day in the Uber era (about 16–21% of the adjacent working days). The rota
deepened it rather than created it.

### 5.2 Raw log ratios by day type (final taxonomy)

Mean $r_{s,t}$ (number of days in brackets). Working days are relative to the same weekday; Wednesdays are
relative to a normal Wednesday.

| Type (dates) | 2023 working | 2024 working | 2025 working | Wednesdays |
|---|---|---|---|---|
| pre (18–21 Dec) | +0.19 (3) | −0.18 (3) | −0.12 (4) | −0.18 (2023), −0.34 (2024) |
| run-up (22–23 Dec) | −0.44 (2) | −0.24 (2) | −0.28 (2) | — |
| Christmas Eve (24 Dec) | −0.64 (Sun) | −0.67 (Tue) | — | **+0.84 (2025)** |
| peak (25 Dec, 1 Jan) | −2.53 (2) | — | −1.21 (2) | **+0.34 (2024, 2 days)** |
| shoulder (26 Dec, 2 Jan) | −0.25 (2) | −0.99 (2) | −0.90 (2) | — |
| holiday, weekday | −0.03 (3) | −0.40 (4) | −0.31 (2) | **+1.18 (2025, NYE)** |
| holiday, weekend | −0.56 (2) | −0.54 (3) | −0.65 (4) | — |
| recovery (5–18 Jan) | −0.11 (11) | −0.22 (12) | −0.05 (12) | −0.75, +0.01, −0.45 |

Three regularities emerge:

- The shape is stable across eras: run-up about −0.3; weekend holiday days about −0.6 in all three seasons;
  Christmas Eve −0.64 and −0.67 on both working-day eves.
- The 7-driver 2023 season is extreme on the peak days (−2.53: the fleet barely worked).
- Every festive Wednesday is far *above* a normal Wednesday.

### 5.3 Leave-one-season-out (H5 part i)

Each season was predicted from the others (`others`) or from the single nearest other season (`nearest`, i.e.
Part I's approach). Errors are in log points over all days 18 Dec–18 Jan. The primary criterion is the mean of
the 2024 and 2025 hold-outs, since 2023 is dominated by noise.

| Specification | 2023 | 2024 | 2025 | **Mean 2024–25** | Mean of 3 | RMSE 24–25 | Working-day MAE | Wednesday MAE | 80% coverage |
|---|---|---|---|---|---|---|---|---|---|
| Part I dummies, single season (nearest) | 0.396 | 0.248 | 0.247 | **0.247** | 0.297 | 0.343 | 0.210 | 0.498 | 0.53 |
| Part I dummies, pooled fixed effect | 0.344 | 0.245 | 0.269 | 0.257 | 0.286 | 0.369 | 0.225 | 0.469 | 0.53 |
| Part I dummies, pooled EB (scaled) | 0.435 | 0.285 | 0.306 | 0.295 | 0.342 | 0.389 | 0.262 | 0.519 | 0.78 |
| Date-by-date (32 types), pooled EB | 0.367 | 0.248 | 0.260 | 0.254 | 0.292 | 0.352 | 0.245 | 0.307 | 0.89 |
| Semantic (12 types), pooled EB | 0.370 | 0.217 | 0.239 | 0.228 | 0.275 | 0.327 | 0.219 | 0.280 | 0.89 |
| Coarse (5 types), pooled EB | 0.353 | 0.210 | 0.189 | 0.199 | 0.250 | 0.264 | 0.186 | 0.277 | 0.97 |
| coarse6 (+ shoulder days) | 0.364 | 0.206 | 0.185 | 0.195 | 0.252 | 0.249 | 0.183 | 0.267 | 0.97 |
| coarse6e1 (+ Christmas Eve) | 0.357 | 0.194 | 0.182 | 0.188 | 0.244 | 0.242 | 0.175 | 0.257 | 0.97 |
| **coarse6e1w (+ weekend/weekday holiday split) — selected** | **0.347** | **0.206** | **0.162** | **0.184** | **0.238** | 0.239 | 0.174 | 0.237 | 0.97 |
| coarse6e1w, single season (nearest) | 0.437 | 0.342 | 0.350 | 0.346 | 0.376 | 0.494 | 0.305 | 0.614 | 1.00 |
| coarse6e1w, pooled fixed effect | 0.344 | 0.205 | 0.247 | 0.226 | 0.265 | 0.325 | 0.201 | 0.382 | 0.55 |
| coarse6e1w, additive DerSimonian–Laird | 0.346 | 0.220 | 0.185 | 0.203 | 0.250 | 0.286 | 0.192 | 0.255 | 0.98 |
| coarse6e1w, random-walk drift 0.03 | 0.343 | 0.206 | 0.183 | 0.195 | 0.244 | 0.260 | 0.183 | 0.264 | 0.94 |
| coarse6e1w, Wednesday channel none | 0.388 | 0.315 | 0.234 | 0.274 | 0.312 | 0.469 | 0.189 | 0.806 | 0.92 |
| coarse6e1w, Wednesday = eve (reading A) | 0.355 | 0.276 | 0.234 | 0.255 | 0.288 | 0.446 | 0.165 | 0.810 | 0.94 |
| coarse6e1w, Wednesday = participation $\kappa q$ | 0.347 | 0.205 | 0.240 | 0.223 | 0.264 | 0.326 | 0.181 | 0.496 | 0.95 |

Source: `loso_final_table.csv`. The weekday-compression term $\beta w_s(t)$ was also tested; it is estimated at
−0.48 (SE 0.10) on all three seasons but did not lower LOSO error (`loso_grid3.csv`). The weekend/weekday split
is its discrete, more robust form.

**Paired test, selected against Part I single-season dummies** (`h5_tests_out.txt`): −0.0632 log points (SE
0.0269, 64 days) on 2024–25; −0.0589 (SE 0.0234, 93 days) on all three seasons; better on 61% of days.

**How the taxonomy was chosen.** It was searched in four rounds on the same LOSO: `loso_board.csv`,
`loso_board2.csv`, `loso_grid3.csv` and `loso_grid4/5.csv`. The top four specifications (0.184–0.195) lie within
about one paired SE of one another. The selected coarse6e1w is the minimum on both the two-season and the
three-season criteria. A strict one-standard-error rule would pick coarse6e1, with 0.0037 (SE 0.0101) separating
the two. That is exposed as `OVERLAYS["festive_hier_e1"]`. Section 9 discusses the selection optimism.

### 5.4 The Wednesday-versus-eve confound (abduction made testable)

**Implied uplift of each festive Wednesday** above "normal Wednesday × day-type effect". Here $\mu_d$ is from a
fit with no Wednesday channel; $\kappa$ is uplift / $q_s$.

| Season | Date | Type | $r$ vs normal Wed | $\mu_d$ | Uplift | $q_s$ | Implied $\kappa$ |
|---|---|---|---|---|---|---|---|
| 2024 | Wed 25 Dec | peak (Christmas Day) | −0.184 | −1.132 | 0.948 | 1.837 | 0.52 |
| 2024 | Wed 1 Jan | peak (New Year's Day) | +0.856 | −1.132 | 1.988 | 1.837 | 1.08 |
| 2025 | Wed 24 Dec | Christmas Eve | +0.842 | −0.250 | 1.092 | 2.376 | 0.46 |
| 2025 | Wed 31 Dec | New Year's Eve | +1.184 | −0.442 | 1.626 | 2.376 | 0.68 |

**The eves and peak days relative to the working-day level** (`eve_vs_working.csv`):

| Season | Christmas Eve | New Year's Eve | Christmas Day | New Year's Day |
|---|---|---|---|---|
| 2023 | Sun **0.53** | Sun **0.51** | Mon 0.03 | Mon 0.21 |
| 2024 | Tue **0.51** | Tue **0.71** | *Wed 0.13* | *Wed 0.38* |
| 2025 | *Wed 0.22* | *Wed 0.30* | Thu 0.28 | Thu 0.32 |

Three readings of these tables:

1. **2024 refutes reading A.** Its festive Wednesdays were *not* eves, yet carried uplifts of 0.95 and 1.99 log
   points; New Year's Day 2024 (a Wednesday) even earned more relative to working level (0.38) than the
   working-day New Year's Days of 2023 and 2025.
2. **2025's eve level refutes the "worked as eves" variant.** The 2025 eve-Wednesdays earned 0.22 and 0.30 of
   working level, far below every working-day eve (0.51–0.71). They were rest days with an uplift, not working
   days.
3. **B fits better than B′.** The mean uplifts are 1.47 (2024) and 1.36 (2025), nearly equal, as B predicts. B′
   predicted 1.47 × 2.376 / 1.837 = 1.90 for 2025. LOSO and the festive fold agree: A scores 0.255 and B′ 0.223
   against B's 0.184; festive-fold Wednesday MAE is £246.8 for A, £512.0 for B′ and £57.9 for B.

**Encoded winner: reading B.** Every Wednesday in 22 Dec–4 Jan receives $\mu_{d}+\gamma$, with
$\hat\gamma=1.451$ (SE 0.175) on all three seasons, i.e. ×4.3 relative to "normal Wednesday × day effect". The
eves themselves, in 2026 Thursdays, receive the working-day eve effect $\hat\mu_{\rm eve}=-0.608$ (SE 0.217)
for Christmas Eve, and the weekday-holiday effect −0.296 for New Year's Eve.

### 5.5 Festive fold (H5 part ii): one origin, 19 Dec 2025, 43 days

At this origin the incumbent's training window (from 1 Oct 2025) contains no festive day, so `overlay_incumbent`
and `sarimax_airline_x` carry **no** festive information. My overlays see Christmases 2023 and 2024 only. The
fitted effects at that origin were: Christmas Eve −0.604, run-up −0.277, peak −1.641, shoulder −0.720, weekday
holiday −0.271, weekend holiday −0.503, recovery −0.194, pre −0.087, $\gamma=1.412$, with $\phi_c=5.38$ and
$\phi_s=0$.

**Registered candidates** (harness scoreboard; one origin, so no per-origin bootstrap):

| Model | MAE | MASE | RMSE | Weekly-total MAE | Working-day MAE | Wednesday MAE | Bias | Window total error |
|---|---|---|---|---|---|---|---|---|
| **festive_sarima_adj_hier** | **280.07** | 0.814 | 358.89 | 837.53 | 316.10 | 57.91 | −33.62 | 1.38% |
| **festive_incumbent_hier** | **280.07** | 0.814 | 358.89 | 837.53 | 316.10 | 57.91 | −33.62 | 1.38% |
| festive_ets_adj_hier | 302.36 | 0.879 | 395.73 | 1183.45 | 341.36 | 61.87 | +118.64 | 5.20% |
| ets_damped_adj_overlay (baseline) | 624.65 | 1.815 | 923.85 | 3709.44 | 688.83 | 228.88 | −431.02 | 15.22% |
| sarimax_airline_x (incumbent) | 703.10 | 2.043 | 1006.14 | 4321.31 | 779.51 | 231.85 | −611.23 | 20.30% |

A day-level circular block bootstrap (blocks of 7 days, 2,000 draws) gives the paired absolute-error difference
against the incumbent: −423.0, 90% [−760.8, −104.7] for festive_sarima_adj_hier; −423.0, [−777.5, −99.4] for
festive_incumbent_hier (same series, a different random stream); −400.7, [−779.8, −57.2] for
festive_ets_adj_hier. These are day-level, not origin-level, intervals: 43 correlated days of one season.

**Pooled against single season on the same bases** (`single_vs_pooled_festive.csv`, `h5_tests_out.txt`):

| Overlay | SARIMA-adj base MAE | ETS-adj base MAE | Wednesday MAE (SARIMA) |
|---|---|---|---|
| Part I dummies, single season (Christmas 2024 only) | 395.01 | 342.56 | 217.18 |
| Part I dummies, pooled fixed effect (2023 + 2024) | 395.94 | 346.20 | 358.70 |
| coarse6e1w, pooled fixed effect | 327.17 | 357.73 | 284.36 |
| **coarse6e1w, pooled EB with noise-scaled heterogeneity (selected)** | **280.07** | **302.36** | **57.91** |

Paired, selected minus single-season Part I: SARIMA base −114.9, 90% [−216.8, −5.4]; ETS base −40.2, 90%
[−156.0, +89.5].

**Overlay × base grid** (`festive_fold_grid2.csv`; MAE in £/day, core = 22 Dec–4 Jan):

| Overlay | SARIMA-adj | ETS-adj | Seasonal-naive-adj | Core-window MAE (SARIMA) | From 5 Jan MAE (SARIMA) |
|---|---|---|---|---|---|
| incumbent (no festive information) | 703.1 | 624.6 | 652.2 | 1468.4 | 316.1 |
| **festive_hier (coarse6e1w)** | **280.1** | **302.4** | **363.7** | 263.9 | 284.2 |
| festive_hier_e1 (one-SE alternative) | 314.6 | 330.5 | 389.1 | 371.3 | 283.4 |
| festive_hier_c6 | 316.0 | 333.3 | 385.8 | 376.6 | 282.8 |
| festive_hier_eve (reading A) | 301.3 | 318.1 | 369.2 | 332.6 | 282.2 |
| festive_hier_part (participation, B′) | 349.1 | 375.6 | 393.4 | 475.2 | 284.6 |
| festive_pooled_part1 (Part I pooled) | 395.9 | 346.2 | 354.1 | 525.0 | 316.1 |

festive_hier is best with the SARIMA and ETS bases. With the seasonal-naive base, whose forecasts run high (bias
+£201.6 with festive_hier), the pooled Part I overlay scores slightly better overall (354.1 against 363.7). That is
a bias offset, not better festive structure: in the core window it scores 400.7 against festive_hier's 276.8. The
gain is overwhelmingly in the core window (SARIMA base 1468 → 264).

### 5.6 Tune and early folds; bank-holiday days

Only bank holidays (and, on the early fold, the tail of the recovery block) touch these folds. They therefore
test that the overlay does no harm away from Christmas, and test the bank-holiday component.

**Tune** (primary; 25 origins; reference `sarimax_airline_x`):

| Model | MAE | MASE | Weekly-total MAE | Working-day MAE | Wednesday MAE | Bias | Δ MAE | 90% interval | Wins |
|---|---|---|---|---|---|---|---|---|---|
| festive_sarima_adj_hier | **547.81** | 1.149 | 2089.07 | 583.43 | 328.18 | −61.97 | −2.43 | [−8.33, +4.54] | 15/25 |
| festive_incumbent_hier | 550.24 | 1.154 | 2159.03 | 586.28 | 328.00 | −65.45 | 0.00 | [0.00, 0.00] | 0/25 |
| sarimax_airline_x | 550.24 | 1.154 | 2159.03 | 586.28 | 328.00 | −65.45 | — | — | — |
| festive_ets_adj_hier | 555.21 | 1.168 | 2355.07 | 594.33 | 313.97 | +197.39 | +4.98 | [−68.57, +71.67] | 11/25 |
| ets_damped_adj_overlay | 559.57 | 1.178 | 2385.47 | 599.40 | 313.97 | +201.83 | +9.34 | [−70.02, +76.70] | 11/25 |

**Early** (12 origins):

| Model | MAE | MASE | Weekly-total MAE | Δ MAE | 90% interval | Wins |
|---|---|---|---|---|---|---|
| ets_damped_adj_overlay | 406.55 | 0.932 | 2090.03 | −23.18 | [−81.13, +34.78] | 7/12 |
| festive_ets_adj_hier | 416.77 | 0.956 | 2168.53 | −12.96 | [−77.07, +51.15] | 7/12 |
| festive_sarima_adj_hier | 420.44 | 0.961 | 2214.07 | −9.28 | [−35.02, +16.39] | 5/12 |
| sarimax_airline_x | 429.73 | 0.981 | 2231.47 | — | — | — |
| festive_incumbent_hier | 430.51 | 0.983 | 2238.81 | +0.78 | [0.00, +1.56] | 0/12 |

**Ablation with the SARIMA-on-adjusted base** (`ablation_errors.csv`; festive column for coarse6 at that stage):

| Overlay | Tune MAE | Early MAE | Bank-holiday-day MAE, tune (18 days) | Bank-holiday-day MAE, early (12 days) |
|---|---|---|---|---|
| overlay_incumbent | 551.51 | 412.24 | 652 | 425 |
| festive only, no bank holidays | 557.17 | 413.29 | 990 | 425 |
| festive + pooled bank holidays (auto drift) | **547.81** | 420.43 | **432** | 732 |
| Part I dummies pooled (bank holidays exchangeable) | 552.55 | 422.44 | 715 | 863 |
| *incumbent SARIMAX itself* | 550.24 | 429.73 | 574 | 417 |

The bank-holiday component is worth −9.4 on tune and costs +7.1 on early. The early cost is the Good Friday
2026 miss (+£847 error on each of 6 origins).

### 5.7 Bank holidays, leave-future-out

Each holiday from 2024 was predicted from strictly earlier holidays (`bh_eval.csv`; log points):

| Period | n | No effect | Exchangeable pooling | Drift 0.3 | Part I (mean since Oct 2025) | **Prequential auto** |
|---|---|---|---|---|---|---|
| 2024–2026 | 15 | 0.245 | 0.245 | 0.218 | 0.235 | 0.249 |
| Bolt era 2025–26 | 8 | 0.255 | 0.262 | 0.221 | 0.236 | **0.212** |
| 2026 | 5 | 0.305 | 0.295 | 0.248 | 0.275 | **0.242** |

The 2026 bank-holiday Mondays were +0.27, +0.50, +0.51 and +0.12 against roughly 0 before. Good Friday was
−0.94, −0.31, −0.48 and then −0.12. The prequential rule picked drift 0.3 at the early and first tune origins
and 1.0 from late June 2026: in effect, *recent holidays only*.

### 5.8 Calibration of the overlay SD

At nominal 80%, LOSO coverage of $\hat c_t\pm1.2816\sqrt{\widehat{\operatorname{Var}}(c_t)+V_{s,t}}$ is 0.97.
The SD factor that would give 80% is 0.47 (2024–25) or 0.55 (all seasons). The median $|z|$ is 0.33, with
heavy tails beyond: the 2023 peak days.

### 5.9 Preview for 20 Dec 2026 – 31 Jan 2027 (research data, hist to 6 Nov 2026)

Fitted on all three seasons: Christmas Eve −0.608 (0.217), run-up −0.279 (0.156), peak −1.306 (0.170), shoulder
−0.840 (0.156), weekday holiday −0.296 (0.155), weekend holiday −0.604 (0.153), pre −0.111 (0.152), recovery
−0.104 (0.150), $\gamma$ = 1.451 (0.175), with $\phi_c=5.18$ and $\phi_s=0$.

The "illustrative £" column multiplies the effect by the weekday level of the eight weeks to 6 Nov 2026 (no
growth). The assembly must recompute with its base at the final origin.

| Date | Day | Effect (log) | SD | Multiplier | Illustrative £ | coarse6e1 effect | Reading A effect | Part I overlay effect |
|---|---|---|---|---|---|---|---|---|
| 20 Dec | Sun | −0.111 | 0.256 | 0.895 | 5,987 | −0.111 | −0.111 | 0 |
| 21 Dec | Mon | −0.111 | 0.256 | 0.895 | 4,356 | −0.111 | −0.111 | 0 |
| 22 Dec | Tue | −0.279 | 0.258 | 0.757 | 3,172 | −0.277 | −0.278 | −0.513 |
| **23 Dec** | **Wed** | **+1.173** | 0.311 | **3.231** | **798** | +1.338 | **−0.278** | +1.224 |
| **24 Dec** | **Thu (Christmas Eve)** | **−0.608** | 0.298 | **0.545** | **2,843** | −0.693 | −0.598 | −0.513 |
| 25 Dec | Fri (Christmas Day) | −1.306 | 0.266 | 0.271 | 1,683 | −1.310 | −1.195 | −1.156 |
| 26 Dec | Sat (Boxing Day) | −0.840 | 0.258 | 0.432 | 3,085 | −0.836 | −0.839 | −0.513 |
| 27 Dec | Sun | −0.604 | 0.256 | 0.546 | 3,656 | −0.479 | −0.604 | −0.513 |
| 28 Dec | Mon (substitute bank holiday) | −0.296 | 0.257 | 0.744 | 3,620 | −0.479 | −0.295 | −0.513 |
| 29 Dec | Tue | −0.296 | 0.257 | 0.744 | 3,116 | −0.479 | −0.295 | −0.513 |
| **30 Dec** | **Wed** | **+1.155** | 0.305 | **3.174** | **784** | +1.136 | **−0.295** | +1.224 |
| **31 Dec** | **Thu (New Year's Eve)** | **−0.296** | 0.257 | **0.744** | **3,881** | −0.479 | −0.295 | −0.513 |
| 1 Jan | Fri (New Year's Day) | −1.306 | 0.266 | 0.271 | 1,683 | −1.310 | −1.195 | −1.156 |
| 2 Jan | Sat | −0.840 | 0.258 | 0.432 | 3,085 | −0.836 | −0.839 | −0.513 |
| 3 Jan | Sun | −0.604 | 0.256 | 0.546 | 3,656 | −0.479 | −0.604 | −0.513 |
| 4 Jan | Mon | −0.296 | 0.257 | 0.744 | 3,620 | −0.479 | −0.295 | −0.513 |
| 5–18 Jan | all days, Wednesdays included | −0.104 | 0.254 | 0.901 | | −0.103 | −0.104 | 0 |
| 19–31 Jan | | 0 | 0 | 1 | | 0 | 0 | 0 |

Window total (illustrative, 20 Dec–31 Jan): £175,632, against £214,129 with no calendar effect and £184,227 with
the Part I overlay.

The two days where the readings part company most are **23 and 30 Dec** (reading B about £800, reading A about
£185) and **Christmas Eve** (the selected overlay 0.545×, Part I's festive dummy 0.60×). At the final origin
(19 Dec 2026) the absorption rule will scale the pre-Christmas effect on 20–21 Dec by 5/7, because 18–19 Dec will
already be in hist. The recent reference ($q$, $\sigma^2$) will also be refreshed. No new season enters, so the
day-type effects above will not change.

## 6 Abductive reading of the results

1. **Festive structure transfers across eras, in ratio form.** Two small Uber-era seasons (7 and 27 drivers)
   predicted the 45-driver Bolt-era 2025: LOSO 2025 MAE 0.162 log points; festive fold £703 → £280. The best
   explanation is that the festive ratio is governed by London demand and by individual drivers' holiday-taking,
   both scale-free. Prediction: the 2026 ratios will resemble the 2023–2025 profile, not a new one. The exception
   is the rest-day rota, which is a *policy* and need not be scale-free (point 3 and section 9).

2. **Pooling pays only together with resolution and correct weighting.** Pooling Part I's crude dummies does not
   help (0.257 against 0.247 single-season); pooling a rich taxonomy with noise-scaled weights does (0.184). A
   rich taxonomy on one season is the worst option (0.346). The explanation is a *calendar-mix confound*. Part
   I's single "festive" dummy averages days of very different depth (run-up −0.28, weekend holiday −0.60,
   shoulder −0.90). Its value therefore depends on which weekdays and dates the season's calendar happened to
   contain, and it transfers badly to a season with another mix. A finer, mix-invariant taxonomy fixes this but
   needs at least two seasons to estimate. Hence the real value of extra seasons is that they *afford* a
   mix-invariant taxonomy; averaging alone is not the gain. Correct weighting matters because a 7-driver
   season's Christmas Day (−3.5) would otherwise dominate.

3. **The festive-Wednesday uplift is a constant multiple, not an eve effect and not a fixed fraction of the gap.**
   Reading A fails in both directions. B′ overshoots 2025 by about 1 log point because its implied κ fell from
   about 0.8 to about 0.57 as the rest day deepened. B fits both seasons with one $\gamma\approx1.4$. The best
   explanation is that, in the festive fortnight, a roughly fixed multiple of the usual Wednesday workforce
   chooses to work. Such drivers trade a lost Christmas or Boxing Day for a Wednesday, so participation is
   anchored to the normal Wednesday crew, not to the whole fleet. Testable prediction for 2026: 23 and 30 Dec at
   about 3.2× a normal late-2026 Wednesday, not about 0.75× (A) nor about 4.9× (B′).

4. **Bank-holiday effects drift fast, and the rota appears to have changed their sign.** Before October 2025,
   bank-holiday Mondays averaged about 0. In 2026 they were +0.12 to +0.51, and the prequential discount chose
   "recent only". The best explanation is that under a fixed rota, supply on a bank-holiday Monday is fixed while
   demand is Sunday-like (the Sunday/Monday ratio in late 2026 is about +0.3 log points), so revenue rises.
   Before the rota, drivers took the holiday off and supply fell with demand. Prediction: if the rota holds,
   2027's bank-holiday Mondays will again be positive. This also explains why the Uber-era Good Friday prior
   failed on the early fold.

5. **The weekly cycle flattens during the holiday fortnight.** Weekend holiday days fall about 0.60 log points,
   weekday ones about 0.30 (continuous form: $\beta=-0.48\pm0.10$). The explanation: when every day is a leisure
   day, the commuting and nightlife contrasts that create the Friday–Saturday premium vanish, so the high days
   fall most in ratio terms. This is why Boxing Day on a Saturday (2026) is set at 0.43×, not at a mean festive
   multiplier.

6. **The early-fold regression was an artefact of composition, not of the overlay.** It appeared only at the
   origins inside the recovery block and vanished with the absorption correction (420.27 → 413.30). This
   confirms the reading that the base had already absorbed the block's level.

## 7 Verdict on the hypothesis

**H5 is confirmed, with one qualification.**

- **(i) LOSO.** The pooled hierarchical overlay lowers the LOSO error of festive log ratios against single-season
  dummies: 0.184 against 0.247 log points on the 2024–25 hold-outs, paired −0.063 (SE 0.027); 0.238 against 0.297
  over all three seasons, paired −0.059 (SE 0.023).
- **(ii) Festive fold.** MAE falls from £395.01 (single-season Part I dummies, same SARIMA base) to £280.07,
  paired 90% [−216.8, −5.4]. With the ETS base the fall is £342.56 → £302.36, 90% [−156.0, +89.5], not
  distinguishable. Against the incumbent as it stands (no festive information at that origin), £703.10 →
  £280.07, day-level 90% [−760.8, −104.7].
- **Qualification.** Pooling by itself, applied to Part I's four dummies, does **not** lower LOSO error (0.257
  against 0.247). The gain needs the pooled seasons to be used for a finer, calendar-mix-invariant taxonomy
  together with precision weights that respect fleet size.

The sub-questions are answered as follows. The taxonomy is coarse6e1w. Season weights should follow noise-scaled
heterogeneity. The Wednesday reading is B, a constant festive-Wednesday uplift. Bank holidays should be pooled
with a fast random-walk discount; the evidence there is mixed, and it does not affect the Dec–Jan window.

## 8 Recommendations for the engine assembly

1. **Overlay for every calendar-free base.** Use `OVERLAYS["festive_hier"]` (coarse6e1w, constant
   festive-Wednesday uplift, noise-scaled EB, prequential bank holidays). Under the frozen rule's step 5 it is the
   overlay with the lowest LOSO error. If a strict one-standard-error rule is preferred, use `festive_hier_e1`
   (LOSO 0.188; festive fold £314.6 with the SARIMA base).
2. **Holiday-capable candidates for the pool.**
   - `festive_incumbent_hier` is the zero-risk drop-in: tune 550.24 (identical), early 430.51, festive 280.07.
   - `festive_sarima_adj_hier`: tune 547.81, early 420.44, festive 280.07.
   - `festive_ets_adj_hier`: tune 555.21, early 416.77, festive 302.36.

   All three pass the festive guard (≤ £703.10) by a wide margin. Bases are exposed in `BASES`
   (`festive_sarima_adj`, `festive_ets_adj`, `festive_snaive_adj`) for re-pairing.
3. **Encode reading B for 2026.** 23 and 30 Dec get about 3.2× a normal Wednesday. Christmas Eve 2026 (Thursday)
   is a working day at 0.545×; New Year's Eve 2026 (Thursday) is a weekday holiday at 0.744×. Do **not** carry
   Part I's +242% "festive Wednesday" onto the Thursday eves, and do not drop the uplift from 23 and 30 Dec.
4. **Intervals.** The overlay SDs are conservative by about 2×: multiply `overlay_sd` by about 0.5 before
   combining it in quadrature with the base's log-error quantiles. For weekly and monthly totals, treat festive
   effect errors as *correlated* through $\operatorname{Cov}(\hat\theta)$ (section 2.4), not as independent.
   Part I's empirical quantiles by regime × horizon band contain no festive days at the tune origins, so festive
   days need this extra term.
5. **Bank holidays.** The pooled random-walk component helps tune and hurts early; net, it is a wash on
   bank-holiday days. If minimal risk is preferred, use `festive_hier_nobh` with an in-model bank-holiday
   coefficient (as in `festive_incumbent_hier`). It does not affect 20 Dec–31 Jan.
6. **Recompute at the final origin.** Only the recent reference and the absorption of 18–19 Dec change; the
   day-type effects of section 5.9 are already the all-three-seasons estimates.
7. **Structural-risk flag.** The festive-Wednesday uplift is a rota-policy phenomenon. Its SE (0.175) measures
   sampling uncertainty only; a policy change over the 2026 festive weeks would sit outside it (section 9). Widen
   the Wednesday intervals in the festive fortnight and monitor the first festive Wednesday as soon as it
   matures.

## 9 Limitations

- **Three seasons (two at the festive origin).** Every season-level variance component rests on 2–3 draws; the
  estimate $\hat\phi_s=0$ means "not detectable", not "absent". The Uber-era seasons are small fleets with load
  glitches (removed by rule, section 5.1) and zero-revenue Wednesdays in 2023, which are missing and so untested
  by the Wednesday channel.
- **Selection optimism.** About fifteen taxonomy × channel × heterogeneity combinations were compared on the same
  LOSO folds, in four rounds. The top four differ by less than about one paired SE, so the true out-of-sample error
  of the selected overlay is likely somewhat above 0.184. The festive fold is not independent of the 2025 LOSO
  hold-out (same season). The final weekend/weekday split was adopted after the coarse6w variant had been seen on
  the festive fold, which is mild contamination; the one-SE alternative coarse6e1 is the guarded fallback (festive
  £314.6).
- **The reference defines the effect.** Ratios are measured against a two-sided interpolated same-weekday level.
  The pre-Christmas and recovery effects in particular are relative to it, and a base that extrapolates a
  different trend into January will interact with them.
- **Overlay SDs mis-calibrated** (about 2× too wide at 80%, heavy-tailed beyond).
- **Bank holidays.** About five a year, and an apparent regime change in 2026, so every estimator's error is about
  0.2 log points and the component's value is fold-dependent.
- **Post-origin information, disclosed.** The plan document that this stream read as context (`forecast-engine-plan.md`,
  deviations log) reports that Wednesday 23 Dec 2026 was worked at near working-day level: £4,139 (immature), 31
  drivers, although the roster shows a rest day. That observation lies after the frozen origin. **No choice in
  this stream used it.** Every selection above follows the stated research criteria (LOSO, festive fold, tune),
  and the Wednesday decision rests on the 2024 and 2025 evidence of section 5.4. But it cannot be unknown, and it
  matters: it is far above every research-based encoding (reading B about £800, reading A about £185, Part I about
  £840). If confirmed, it implies that the rota was suspended for festive 2026, a regime no historical season
  contains, and the 23 and 30 Dec forecasts of any research-based overlay will be badly low. The assembly should
  treat festive-Wednesday forecasts as the most fragile numbers in the window.
- **Substitute bank holiday.** Monday 28 Dec 2026 is treated as a weekday holiday-block day; no substitute day
  falls inside a festive window in the history, so its extra effect, if any, is unidentified.
- **Bank-holiday discount.** The random-walk discount ignores the covariance that shared increments induce between
  past occurrences (an exact Kalman filter would include it); with five holidays a year the difference is
  immaterial.
