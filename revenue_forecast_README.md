# `revenue_forecast.ipynb`: models and techniques

This notebook forecasts daily fleet revenue 43 days ahead, from 20 December 2026 to 31 January 2027, with calibrated 80% intervals. It also scores how abnormal each day and month was, finds when revenue changed for good, models driver revenue per hour (RPH), and forecasts monthly RPH from the bottom up, driver by driver and week by week.

This README lists every model and technique the notebook uses, what each is for, and why it was chosen. The section numbers (§) match the notebook's headings.

## How to run it

1. Open `revenue_forecast.ipynb` in Cursor.
2. Pick the `.venv` kernel.
3. Choose **Run All**. A full run against the warehouse takes about 6 minutes.

The run pulls fresh data from `unifieddwh` through a **read-only** connection, using the `DWH_*` keys in `.env`. The notebook asserts that the session is read-only.

To rerun from the saved CSV snapshots without touching the warehouse, set `refresh_from_warehouse=False` in the configuration cell (§2.2).

All outputs go to `exports/revenue_forecast/`: figures, CSV tables, the holdout ledger and `provenance.json`.

## What is forecast

The target is **daily dashboard revenue ex VAT**, defined by the same rules as the Daily Dashboard.

- **Trip date by source.** Autocab and CabTreasure use the pickup due date, Uber uses the booking date, and Bolt and every other source use the actual trip date.
- **VAT rule.** Price is divided by 1.2 for Autocab and CabTreasure, and for every source before 21 September 2026.

January 2026 reconciles with the dashboard to the penny (£81,359.90 and 4,608.84 online hours). The notebook stops if that ever fails.

Training runs from 1 October 2025, the first full month of the Wednesday rest-day rota, to the last mature day.

## Part I: the forecast (§1–§16)

### Data discipline

| Technique | § | Purpose | Why |
|---|---|---|---|
| Frozen `Config` dataclass with assertions | 2.2 | Holds every experimental choice (dates, horizon, folds, interval level, thresholds) in one place | Nothing is hidden in function defaults, and impossible settings, such as overlapping folds, fail immediately |
| Grain and key checks | 3.1–3.2 | Asserts one row per date × source | Duplicated rows silently inflate revenue |
| Dashboard reconciliation | 3.3 | Recomputes January 2026 revenue and hours, and asserts they match the dashboard | Proves the target is the number the business already uses |
| Data-arrival check, `t − 2` buffer | 3.4 | Measures how late each day's trips land in the warehouse | Late loads (25–26 Oct 2026 arrived about 1.5 days late) would teach the model a fake collapse |
| Holdout ledger | 2.3, 14 | Logs every look at the holdout window to a CSV | A holdout is only honest if nobody tunes against it; the log is the proof |

### Understanding the series

| Technique | § | Purpose | Why |
|---|---|---|---|
| Step test with drift at 21 Sep 2026 | 4.2 | Tests whether the price-basis (VAT) change shows in raw prices and in dashboard revenue | Confirms the dashboard rule keeps the series continuous (raw −14%, dashboard +2.5%) |
| Hours × rate decomposition, $\ln R = \ln H + \ln \text{RPH}$ | 5.2 | Splits growth into more online hours and a higher rate | Shows whether growth came from capacity or from productivity |
| Robust weekday profile (median ± robust SD) | 5.3 | Summarises the weekly cycle | Medians are not dragged around by outlier days |
| Christmas 2025 ratio table | 5.4 | Measures festive effects against a normal same-weekday | It is the only festive season in the data, so it must be studied before it is modelled |
| Log transform | 6.1 | Models $\ln$ revenue | Spread grows with level in £ (correlation +0.86) but not in logs (−0.25); effects become percentages |
| ADF and KPSS tests | 6.2 | Test stationarity with opposite null hypotheses | Agreement between them justifies the seasonal differencing used by SARIMAX |
| ACF and PACF | 6.3 | Show memory after differencing at lag 7 | One spike at lag 7 in the ACF points to a seasonal moving-average term (the "airline" model) |
| Robust STL decomposition (period 7) | 7 | Splits log revenue into trend, weekly cycle and remainder | Bisquare robustness weights stop outlier days distorting the trend and the season |
| Modified z-score within weekday | 7.1 | Flags unusual days using median and MAD | Robust to the outliers it is hunting; judged within the weekday, so Wednesdays are compared with Wednesdays |
| Least-squares single mean-shift search | 8.1–8.2 | Dates the start of the Wednesday rest-day regime (week of 29 Sep 2025) | One-break case of Bai–Perron; picks the training start objectively |
| Hinge search and OLS-residual CUSUM | 8.3 | Tests whether weekly growth bent | Decides whether a straight trend is enough |

### The linear algebra (§9)

| Technique | Purpose | Why |
|---|---|---|
| Design matrix $X$ (trend, hinge, weekday dummies, calendar flags) | Writes the regression as $y = Xw + \varepsilon$ | Makes every assumption a visible column |
| Rank via SVD and the null-space vector | Shows the dummy-variable trap and fixes it by dropping one weekday | A rank-deficient $X$ has infinitely many solutions |
| QR vs SVD vs normal equations vs statsmodels | Solves least squares four ways; they agree to about $10^{-14}$ | QR avoids squaring the condition number, as the normal equations do ($\kappa(X) = 20.5$ here) |
| Hat matrix $H = QQ^\top$ and leverage | Shows least squares as an orthogonal projection, and flags influential days | Checks $H^2 = H$ and $\text{trace}(H) = p$ numerically |
| HAC (Newey–West) standard errors and Ljung–Box | Gives honest uncertainty for the weights | Residuals are autocorrelated, so ordinary standard errors are too small |

### Validation and models

| Technique | § | Purpose | Why |
|---|---|---|---|
| Rolling-origin backtest | 10, 12 | 25 Saturday origins, each forecasting 43 days, all ending before the holdout | Time order must be respected; this is how the forecast will actually be used |
| "Break it" demo: random vs rolling split | 10.3 | Shows that a random split understates error by about 29% | Demonstrates leakage rather than asserting it |
| Metrics: MAE, RMSE, bias, MASE, weekly-total MAE | 10.2 | Score daily and weekly accuracy | MASE compares against the seasonal naive; weekly totals matter for planning |
| Naive, seasonal naive, 4-week weekday median | 11 | Baselines | A model that cannot beat these is not worth using |
| OLS hinge regression | 11 | Trend with one bend, weekday and calendar effects | Transparent, and links to the linear algebra in §9 |
| ETS(A,Ad,A) with damped trend | 11 | Exponential smoothing | Damping stops the trend running away over 43 days |
| STL + ETS | 11 | ETS on the seasonally adjusted series | Separates the weekly cycle from the trend |
| SARIMAX (0,1,1)(0,1,1)$_7$ with calendar regressors | 11 | The "airline" model plus festive, festive-Wednesday, festive-peak and bank-holiday effects | The ACF pattern calls for it, and only it can carry holiday effects through its errors. **Selected model.** |
| Combination (mean of OLS hinge and SARIMAX) | 11 | Forecast averaging | Combinations often beat their parts |
| Pre-declared selection rule | 12.3 | Lowest tune MASE among holiday-aware models, which must beat the seasonal naive | Fixed before any score was seen, so the choice cannot be cherry-picked |
| Circular block bootstrap of paired MAE differences | 12.1 | Confidence interval for "better than the baseline" | Origins overlap and are correlated; blocks keep that structure |

### Uncertainty and the forecast

| Technique | § | Purpose | Why |
|---|---|---|---|
| Empirical interval quantiles by regime × horizon band | 13 | 80% daily intervals from past errors | The models' own intervals over-covered working days (97%) and under-covered Wednesdays (56%) |
| Window-total log-ratio intervals | 13.2 | Intervals for weekly and monthly totals | Daily errors are correlated, so a total's interval is not the sum of daily ones |
| Calendar-weight uncertainty by simulation | 15 | Widens festive-day intervals using the SARIMAX covariance of the festive weights | Festive effects come from one Christmas, so their uncertainty must be in the band |
| Single logged holdout (7 Nov–19 Dec 2026) | 14 | One honest out-of-sample score | Holdout MASE 0.68; 91% daily coverage; 8 of 8 totals inside their intervals |
| SARIMAX path simulation | 15.1 | Model-based cross-check of the totals | A second, independent route to the same intervals |
| Interactive Plotly chart (hover values) | 15.2 | Shows the date, £, 80% range and interval source for each day | Also saved as `12_final_forecast.html`, which opens offline |

## Part II: anomalies and sudden changes (§17)

| Technique | § | Purpose | Why |
|---|---|---|---|
| Bell-curve check: skewness, kurtosis, Shapiro–Wilk, Jarque–Bera, Student-t df, Q–Q plots | 17.1 | Tests whether ±2/±3 SD rules are valid on raw revenue, STL residuals and SARIMAX surprises | Raw £ totals fail, because growth and Wednesdays inflate the SD. Residuals are heavy-tailed (kurtosis about +30), with about 10 times the bell curve's share beyond 3 SD |
| Expected false alarms per year | 17.1 | Converts a threshold into "x days a year by chance" | Scanning 445 days makes some "rare" days inevitable |
| Log scale as the log-normal treatment | 17.1 | Handles non-negative, right-skewed £ | Poisson and negative binomial suit counts such as trips, not pounds |
| Robust STL score (retrospective) | 17.2 | Modified z of the STL remainder, cut-off 3.5 (Iglewicz–Hoaglin) | The median/MAD yardstick is not inflated by the outliers it hunts (no "masking") |
| SARIMAX one-step surprise (prospective) | 17.2 | Modified z of the standardised one-step forecast error | It is what a monitor running each morning would see; flags the first day of a change |
| Known-event labels | 17.2 | Tags flags as festive window, bank holiday, late data load or no known cause | An anomaly with a known cause is an event, not a mystery |
| Interactive anomaly timeline | 17.2 | Hover any day for its revenue, both scores and its cause | Saved as `14_anomaly_timeline.html` |
| Month deviation from the robust growth path, HAC z-score | 17.3 | Was the month's level abnormal? | A month mean is close to normal by the central limit theorem, so ±2/±3 SE is fair here, with autocorrelation-aware errors |
| Robust within-month SD and Brown–Forsythe test | 17.3 | Was the month noisier? | Separates "the month was low" from "the month was erratic" |
| Growth-adjusted year-on-year gap | 17.3 | Same month last year, minus the growth the path predicts | Only one prior year exists, so a z-score needs more years; a gap is honest |
| Optimal partitioning into straight-line segments (exact; same optimum as PELT), BIC penalty, sensitivity at 0.5×/1×/2× | 17.4 | Dates lasting changes in level and growth from weekly means | Exact, needs no extra library, and stable across penalties (breaks at 22 Dec 2025, 16 Feb 2026, 8 Jun 2026) |
| Page's two-sided CUSUM with Siegmund ARL | 17.4 | Online alarm for sustained drift in the surprises | The classic monitor; more alarms than the ARL predicts reveal clustered surprises |

## Part II: driver RPH (§18)

| Technique | § | Purpose | Why |
|---|---|---|---|
| Driver-day panel with dashboard rules, anonymous codes | 18.1 | One row per driver per day: hours after breaks, POB, revenue, zone mix | Same definitions as the dashboard; no names leave the warehouse |
| RPH = utilisation × fare yield (additive in logs) | 18.0, 18.2 | Splits RPH into share of time with a passenger and £ per passenger hour | Shows which lever moved, for drivers and for the fleet by month |
| Leakage rule and lagged rolling averages | 18.4 | Prediction uses only past 14- and 28-day driver averages | Same-day POB "explains" 100% of same-day RPH by identity, which is useless |
| Crossed mixed-effects model (driver and week random effects, weekday and zone-mix fixed effects) | 18.3 | Separates skill, week shocks and luck | Raw driver averages mix skill with location, timing and luck |
| ICC (intraclass correlation) | 18.3 | Share of variation that is stable driver skill: the signal-to-noise ratio | Says how far driver rankings can be trusted |
| Model with and without zone mix | 18.3 | How much apparent skill is really location | Zone mix stands in for the missing manager-directed flag |
| Empirical Bayes shrinkage (BLUPs) | 18.3 | Pulls drivers with few days towards the fleet mean | Lowers total error (James–Stein); a 1-day driver is not ranked on one lucky day |
| Out-of-sample shrinkage test | 18.4 | Predicts each driver after 20 Sep 2026 from data before it | Shrinkage is a claim about prediction, so it is tested as one |
| Two-step location–scale model (Harvey log-variance regression) | 18.5 | Noise SD by month, monthly SNR and 80% band widths | GAMLSS and MELSM in spirit; their full versions need R or PyMC |
| Within-driver robust SD | 18.5 | Steady vs erratic drivers | The MELSM idea of driver-specific noise |

### Considered and not built (§18.6)

- **Manager-directed flag.** No such field exists in the warehouse.
- **Zone random effect.** Approximated by Central London and airport revenue shares.
- **Full GAMLSS, MELSM, PyMC or Gamma GLMM.** These need R or PyMC, neither of which is installed.
- **MinT and THieF reconciliation.** There is only one forecast level so far, so there is nothing to reconcile.
- **BSTS and Fourier yearly terms.** They need more than one year of history.
- **GPBoost, TabPFN and gradient-boosted trees.** Planned as a next step.
- **Deep learning.** Skipped, because the data is too small.

## Part III: forecasting RPH from the bottom up (§19)

Monthly RPH is total revenue divided by total online hours. It is forecast two ways, at two levels, and every method is backtested on each month of 2026 from the data before it.

| Technique | § | Purpose | Why |
|---|---|---|---|
| Driver × week panel (Sunday–Saturday weeks, light checks only) | 19.0 | One row per driver per week: revenue and online hours | Weeks end on the forecast origin; short days are kept because fleet RPH counts every hour |
| **A. Bottom-up ratio**: recency-weighted weekly revenue and hours per driver, summed, then divided | 19.1 | The "forecast revenue, then hours" route | Revenue and hours add up across drivers and weeks; RPH does not |
| **B. Bottom-up direct**: recency-weighted weekly RPH per driver, averaged with forecast hours as weights | 19.1 | The "forecast RPH straight" route | Tests whether forecasting the ratio itself is better than its parts |
| Exponential recency weights (half-life 4 weeks, 8-week window, zero weeks counted after joining) | 19.1 | Each driver's current level | Recent weeks matter most; a driver cutting back pulls down their own forecast |
| Theil–Sen drift on fleet log RPH ("+ drift" versions) | 19.1 | Adds the recent RPH trend | Averages of the past run behind a rising series; Theil–Sen is robust to odd weeks |
| **C. Top-down ratio** and **D. top-down direct**: damped-trend exponential smoothing (damped Holt) on fleet weekly revenue, hours and RPH | 19.1 | Fleet-level versions of both routes | Damping stops a recent rise being extended forever |
| Baselines: last month's RPH, last 4 weeks' RPH | 19.1 | The bar every method must clear | A forecast that cannot beat "same as last month" adds nothing |
| Monthly rolling-origin backtest, 1 and 2 months ahead | 19.2 | MAE, bias, MAPE and worst month for each method | Same honest design as §12, at monthly grain |
| Paired win count against last month | 19.2 | How often each method beats the baseline | With 12 months, one month can move an average |
| Driver-level hours-weighted WAPE and bias | 19.2 | How close each driver's forecast is to their next month | Weighted by hours, so a 2-hour driver counts little |
| Active-set coverage | 19.2 | Share of each month's hours from drivers who could be forecast | New joiners cannot be forecast one by one |
| Empirical 80% interval from backtest log errors | 19.3 | Range for December 2026 and January 2027 RPH | From the chosen method's own errors; rough, as there are only 11–12 |
| Christmas 2025 ratio (sensitivity only) | 19.3 | Shows what last year's late-December dip would do | One year of evidence, so not used as the forecast |

**Result.** One month ahead, no method beat "same as last month" (MAE £0.49), so the rule chose the baseline; the bottom-up ratio method was close (£0.53). Two months ahead, the damped-trend RPH model (D) was best. Top-down revenue ÷ hours (C) was the worst by far. At driver level, the direct method (B) was the most accurate (hours-weighted WAPE about 6%, against 8.5% for giving everyone the fleet average).

## Outputs (`exports/revenue_forecast/`)

**Figures:**
- `01`–`12`: the forecast story, ending with `12_final_forecast.png` and `.html`
- `13_bell_curve_check.png`
- `14_anomaly_timeline.html`
- `15_monthly_abnormality.png`
- `16_change_points.png`
- `17_driver_shrinkage.png`
- `18_rph_backtest.png`, `19_rph_forecast.html` (hover for values)

**Tables:**
- `tune_scoreboard.csv`, `holdout_scoreboard.csv`, `backtest_tune_errors.csv`
- `final_daily_forecast.csv`, `final_window_totals.csv`, `final_month_totals.csv`, `final_model_comparison.csv`
- `anomaly_daily_flags.csv`, `anomaly_monthly.csv`, `change_points_weekly.csv`
- `driver_variance_components.csv`, `driver_effects_anonymised.csv`, `driver_monthly_noise.csv`
- `rph_backtest.csv`, `rph_driver_level_backtest.csv`, `rph_forecast.csv`, `rph_driver_week_forecast.csv` (anonymous driver codes)

**Records:**
- `holdout_ledger.csv`
- `provenance.json`, which holds versions, configuration and run times
- `snapshot_*.csv` and `snapshot_meta.json`, the data as pulled
