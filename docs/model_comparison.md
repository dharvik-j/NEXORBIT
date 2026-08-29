# Model Comparison — Phase 2 Track A

All figures measured on held-out data. Target: `log10(residual / km)`.
`MAE (dex)` is mean absolute error in log space; `median ×` is `10**median|error|`,
read as "typically wrong by this factor".

## The ladder (brief §11)

### Split: grouped_by_object — no object spans folds

| Model | MAE (dex) | median × | R² | Spearman ρ | fit (s) |
|---|---|---|---|---|---|
| constant | 0.7579 | 4.40× | −0.037 | +0.442 | 0.00 |
| physics power law | 0.7458 | 4.94× | +0.066 | +0.255 | 0.01 |
| linear | 0.5237 | 2.68× | +0.475 | +0.693 | 0.02 |
| **random forest** | **0.2968** | **1.63×** | **+0.795** | **+0.898** | 0.70 |
| gradient boosting | 0.3109 | 1.70× | +0.785 | +0.890 | 2.48 |

### Split: temporal — train on earlier epochs, test on later

| Model | MAE (dex) | median × | R² | Spearman ρ |
|---|---|---|---|---|
| constant | 0.8647 | 5.95× | −0.125 | −0.062 |
| physics power law | 0.8171 | 6.33× | +0.057 | +0.365 |
| linear | 0.5342 | 2.78× | +0.526 | +0.742 |
| **random forest** | **0.3492** | **1.85×** | **+0.767** | **+0.879** |
| gradient boosting | 0.3546 | 1.88× | +0.766 | +0.876 |

## Does complexity buy anything?

**Yes, decisively — and the improvement replicates across both splits.**

| Split | physics baseline | best model | MAE reduction |
|---|---|---|---|
| grouped_by_object | 0.7458 dex (4.94×) | 0.2968 dex (1.63×) | **−60.2%** |
| temporal | 0.8171 dex (6.33×) | 0.3492 dex (1.85×) | **−57.3%** |

Agreement between two independent split regimes is the main evidence that this
is a real effect rather than a splitting artefact.

## Findings worth stating plainly

**1. The physics-only baseline barely beats a constant** (0.746 vs 0.758 dex,
R² = +0.066). This is the most interesting negative result in Phase 2. The
propagation interval alone explains almost nothing here — because Δt is narrowly
distributed (p1 = 0.064 d, p99 = 1.009 d). Nearly all the variance comes from
*which object* it is, not *how long* it was propagated. A power law in Δt, the
textbook first approximation, is close to useless on this data.

**2. Random forest beats gradient boosting**, modestly but consistently on both
splits (0.297 vs 0.311; 0.349 vs 0.355), and fits 3.5× faster. Selected on that
basis. The margin is small enough that it should not be treated as a general
claim about the two algorithms.

**3. Grouped beats temporal** (0.297 vs 0.349 dex). Expected: the temporal split
tests extrapolation to later epochs while training on a fixed 55-day window.
The gap is the honest cost of forecasting forward in time.

**4. The fitted power-law exponent is 0.83** (grouped) and 0.68 (temporal), below
the physical 1–2 expectation for along-track growth. Consistent with the narrow
Δt range — the fit is dominated by sub-daily intervals where other effects
dominate.

## Uncertainty model

Quantile gradient boosting at 0.05 / 0.50 / 0.95, grouped split:

| Metric | Value |
|---|---|
| point estimate MAE | 0.3108 dex (1.66×) |
| R² | +0.764 |
| **empirical coverage of nominal 90%** | **85.4%** |
| median interval width | 1.20 dex |
| below lower bound | 6.8% |
| above upper bound | 7.8% |

**The intervals are too narrow.** Reported as measured. The miss is roughly
symmetric (6.8% / 7.8%), which suggests a global width problem rather than a
skew — a good candidate for conformal recalibration in Phase 3.

## Error structure

By regime (random forest, grouped split):

| Regime | n | MAE (dex) | median × |
|---|---|---|---|
| LEO | 4,890 | 0.3040 | 1.69× |
| MEO | 157 | 0.3415 | 1.91× |
| GTO/HEO | 39 | 0.3501 | 1.80× |
| GEO | 252 | 0.4202 | 2.08× |

GEO is hardest. Plausibly because GEO residuals are dominated by station-keeping
manoeuvres, which are unpredictable from element sets alone — a manoeuvre is not
an error-growth process. **HYPOTHESIS, not established.**

By propagation interval:

| Δt band (d) | n | MAE (dex) | median residual (km) |
|---|---|---|---|
| 0–0.25 | 1,091 | 0.3797 | 0.173 |
| 0.25–0.5 | 2,282 | 0.3081 | 0.233 |
| 0.5–1.0 | 1,902 | 0.2742 | 0.560 |
| 1.0–7.0 | 63 | 0.3338 | 1.018 |

The model is *worst* at the shortest intervals, where the residual is smallest
and dominated by element-set fit noise rather than propagation — i.e. where
there is least real signal to predict. That is the expected shape.
