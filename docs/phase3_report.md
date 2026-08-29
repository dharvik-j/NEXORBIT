# PHASE 3 — TRUST, XAI & ROBUSTNESS REPORT

**Phase:** 3 · **Foundation:** Phase 2 @ `f026efd` · **Date:** 2026-08-29
**Tests:** 125 passing (42 + 48 + 35)

Marked **FACT** (measured) · **OBSERVATION** (inference) · **HYPOTHESIS** (untested).

---

## 1. Objective

Can the Phase 2 model be trusted, explained, and bounded? Phase 3 does not make
it bigger. It asks whether the 60% improvement was real, whether the uncertainty
means anything, and where the model fails.

**Two Phase 2 conclusions were overturned by evidence.** Both are recorded below
rather than defended.

## 2. Experiments and splits

Five experiments under `experiments/phase3/`. All use the same dataset (`ds1`,
26,930 pairs / 17,093 objects) and feature version (`fv1`, 18 features).

**New split introduced — `grouped_by_population`.** Shells are binned on
(inclination 1°, semi-major axis 50 km). Splitting by *object* does not test
population dependence: two Starlink satellites in one shell are different
objects, so one can train the model and the other can score it. Splitting by
*shell* is the test. This is now the primary evaluation protocol.

## 3. Population-identity findings (Steps 1–2)

**FACT.** 4 feature sets × 3 split regimes, identical protocol:

| Feature set | object split | **population split** | temporal |
|---|---|---|---|
| A full (18) | 0.2968 | **0.3456** | 0.3492 |
| B no-population (13) | 0.3075 | 0.3664 | 0.3479 |
| C physics-only (8) | 0.3125 | 0.3576 | 0.3527 |
| D population-only (5) | 0.4377 | 0.4956 | 0.4969 |

**The signal survives.** Holding out whole shells costs **+16.4%** MAE
(0.2968 → 0.3456). Removing the population features costs only **+6.0%**.
Physics-only features still beat the physics power-law baseline (0.7458) by
**52.1%** under population hold-out.

**But Phase 2's L-5 hypothesis was partly correct.** Permutation importance
*reorders* under population hold-out:

| rank | object split | **population split** |
|---|---|---|
| 1 | log10_dt_days (+0.166) | **bstar (+0.083)** |
| 2 | **inclination_deg (+0.102)** | dt_days (+0.057) |
| 3 | apogee_alt_km (+0.088) | log10_dt_days (+0.055) |
| 6 | — | **inclination_deg (+0.045)** |

**OBSERVATION.** Inclination's Phase 2 prominence was inflated by population
identity. When shells are held out, the model falls back on the drag term — a
genuine physical driver. The physics signal was always dominant; Phase 2's
protocol simply let a shortcut score well alongside it.

**Verdict: Phase 2's headline survives with a quantified haircut.** The honest
number is **0.3456 dex (1.78× typical error), −53.7% against the physics
baseline** — not the 0.2968 / −60.2% reported in Phase 2.

## 4. Calibration methodology and results (Step 3)

**Method: split (inductive) conformal prediction**, two variants — absolute
(constant width) and normalised (adaptive, using a difficulty model fitted on
*training* residuals only). Protocol: fit on train → calibrate on val → evaluate
on test, all disjoint.

Why conformal: it gives a finite-sample coverage guarantee under exchangeability
with no distributional assumption, and wraps the existing model without
retraining it. The finite-sample correction `ceil((n+1)(1−α))/n` is used and
pinned by a test — omitting the `+1` is the standard way conformal quietly
under-covers.

**FACT — Phase 2's under-coverage is fixed.**

| model | nominal 80% | 90% | 95% |
|---|---|---|---|
| Phase 2 quantile ensemble | — | 85.4% | — |
| random forest + conformal | 86.8% | 95.3% | 98.1% |
| **gradient boosting + conformal** | **79.6%** | **90.5%** | **95.3%** |

**FACT — a correction to my own first reading.** The over-coverage seen with
random forest is **not** distribution shift alone: gradient boosting stays
calibrated under the *same* population hold-out. The effect is model-specific.
An exchangeability diagnostic (calibrate on half the test fold, evaluate on the
other half — same shells, therefore exchangeable) returned 80.5 / 90.0 / 95.7%,
confirming the conformal machinery itself is correct.

**Conditional coverage** (guaranteed marginally, not conditionally — measured
and reported):

| stratum | coverage @ nominal 90% |
|---|---|
| LEO / MEO / GEO / GTO-HEO | 95.3 / 96.9 / 97.2 / 100.0% (RF) |
| perigee 0–400 km | 99.0% |
| perigee 600–2000 km | 94.8–95.1% |
| **horizon 1–7 days** | **86.2% — under-covered** |

The 1–7 day band is the extrapolation region flagged as Phase 2 limitation M-3
(99% of training intervals are under 1 day). Coverage degrading exactly there is
the expected failure and confirms M-3 empirically.

**Adaptivity earns its place.** Normalised intervals span 0.52–4.42 dex (8.4×
adaptive) and are narrower than the constant-width interval on 62% of
predictions at equal coverage.

## 5. XAI findings (Step 4)

**SHAP was considered and not adopted.** For a tree ensemble on 18
low-dimensional tabular features, permutation importance plus partial dependence
answers the same questions — what the model relies on, and in which direction —
without a new dependency, and both are model-agnostic so the whole Phase 2
ladder stays comparable on one scale. `local_contributions` supplies
per-prediction attribution by direct perturbation, with its limits stated (a
marginal effect, not an exact additive decomposition).

**Generated summary, built from measured values only:**

> High predicted uncertainty is primarily associated with higher drag
> sensitivity, longer propagation horizon and lower perigee altitude.

Every clause traces to a measured importance and a measured partial-dependence
direction. Phrases are deduplicated (`dt_days` and `log10_dt_days` describe one
driver), which a test pins.

**Local explanation** works end to end: for the highest-uncertainty test
prediction, the model predicted 64.4 km with a 90% interval of [0.97, 4268] km;
the actual residual was 156.5 km — inside the interval.

## 6. Robustness results (Step 5)

Stressors perturb **test features only**; the model and calibration are never
refitted, which is the deployed condition.

| condition | MAE degradation | coverage @90% |
|---|---|---|
| clean baseline | — | 95.2% |
| noise 10% on `log10_dt_days` | +0.9% | 95.0% |
| noise 10% on `inclination_deg` | +0.8% | 95.0% |
| missing `element_set_number` | **+0.0%** | 95.2% |
| noise 10% on `perigee_alt_km` | +5.2% | 94.3% |
| missing `perigee_alt_km` | +6.3% | 92.7% |
| missing `inclination_deg` | +8.2% | 94.0% |
| missing `bstar` | +18.3% | 92.8% |
| B* ×10 | +21.0% | 92.1% |
| noise 10% on `bstar` | +23.1% | 92.1% |
| B* ×0.1 | +28.3% | 91.2% |
| noise, all features 5% | +57.5% | 79.8% |
| noise, all features 25% | **+106.5%** | 69.9% |

**FACT.** The model tolerates a missing or noisy *single* feature. It does not
tolerate broad input corruption.

**FACT.** `element_set_number` contributes **exactly nothing** — a removal
candidate for Phase 4.

**OBSERVATION — the important one.** Calibrated intervals lose validity *before*
the point estimate does. At 5% broad noise, MAE degrades 57% while coverage
falls from 95.2% to 79.8%. A deployed system must therefore monitor input
quality; the stated confidence silently stops meaning what it says under
degraded input.

**FACT.** `bstar` is the single most load-bearing feature — consistent with the
Step 1–2 finding that drag is the true physical driver.

## 7. Anomaly vs data quality (Step 6)

Phase 2 flagged 2.09% of element changes as "drag cannot explain this" using a
one-sided rule on the semi-major axis. That rule ignores each object's **own
fitted decay rate** (`ndot`), so it cannot distinguish a manoeuvre from an object
decaying quickly.

Phase 3 uses `da/a = −(2/3)·dn/n` with Δn predicted from the TLE's own `ndot`.
Deliberately **not** from the observed mean-motion change: `sma_km` is derived
*from* mean motion, so that would be circular. A test pins this.

**FACT:**

| label | n | share |
|---|---|---|
| nominal | 26,518 | 98.44% |
| **possible_manoeuvre** | **265** | **0.98%** |
| decay_regime | 143 | 0.53% |
| implausible_fit | 12 | 0.04% |

**Phase 2's rule over-flagged by ~2.1×.** Roughly half its detections were
objects decaying exactly as their own elements predicted.

The classification is physically coherent:
- `possible_manoeuvre` — LEO objects at 340–465 km perigee with +10 to +17 km
  rises: the constellation orbit-raising signature.
- `implausible_fit` — NORAD 40482–40485 (GTO) with −330 to −362 km changes.
  These are precisely the objects Phase 2's Isolation Forest surfaced and could
  not classify; they are bad fits, not manoeuvres.
- `decay_regime` — perigee 169–225 km, decaying.

**Rate by regime: GEO 3.09% vs LEO 0.91%.** GEO station-keeps constantly. This
independently corroborates Phase 2 limitation L-3 (manoeuvres contaminate the
residual target) and explains why GEO had the worst MAE.

**STILL NOT GROUND TRUTH.** `possible_manoeuvre` means "exceeds what the element
set's own decay rate explains". Confirming it needs operator ephemerides this
repository does not have.

## 8. Model comparison and final decision (Step 7)

| criterion | random_forest | **gradient_boost** |
|---|---|---|
| MAE (dex) | **0.3456** | 0.3591 |
| R² | +0.743 | +0.742 |
| Spearman ρ | **+0.855** | +0.850 |
| coverage @ nominal 90% | 95.3% | **90.5%** |
| **calibration gap** | 5.3% | **0.5%** |
| median interval width | 1.787 | **1.586** |
| fit time | **0.56 s** | 2.27 s |
| inference (8.6k rows) | 46.2 ms | **21.7 ms** |
| median stress degradation | **+11.1%** | +13.9% |
| worst-case degradation | +106.5% | +108.5% |

Extra Trees was also evaluated (MAE 0.4261) and rejected.

### DECISION: **MODIFY — switch to gradient boosting.**

Gradient boosting is 3.9% worse on point accuracy and better on the criteria
that matter for this model's purpose: **10× better calibrated**, **11% sharper
intervals**, **2.1× faster inference**, equivalent robustness.

This model exists to estimate *uncertainty*. A point estimate that is 4% more
accurate but whose stated 90% interval actually covers 95% is less useful than a
slightly weaker estimate whose interval means what it says. Phase 2 selected
random forest on MAE alone, which was the wrong criterion for the task.

## 9. Limitations

**Carried forward, unchanged.** L-1 target is a proxy not truth · L-2 not
covariance and no directional structure · L-3 manoeuvres contaminate the target
(now *quantified* — GEO 3.09%) · L-4 sampling too sparse for manoeuvre detection
· L-6 92% LEO imbalance · L-7 provenance unknown.

**Resolved or revised in Phase 3.**
- **L-5 → resolved.** Population dependence measured: +16.4% cost, not fatal.
- **M-1 → fixed.** Calibration achieved (90.5% at nominal 90%).
- **M-3 → confirmed empirically.** The 1–7 day horizon under-covers at 86.2%.

**New in Phase 3.**
- **P3-1.** Conditional coverage is *not* guaranteed and is measurably uneven
  (86.2% to 100.0% across strata).
- **P3-2.** Calibration degrades faster than accuracy under input corruption.
- **P3-3.** Calibration assumes exchangeability with deployment data. Operating
  on populations absent from the calibration set changes coverage.
- **P3-4.** `element_set_number` contributes nothing; carried only for
  compatibility with `fv1`.
- **TD-13.** The difficulty model in normalised conformal is a second random
  forest, doubling fit cost. Not profiled as a problem at this scale.

## 10. Scientific confidence

**MEDIUM** — unchanged from Phase 2, for a different balance of reasons.

*Raised by:* the signal survived the strongest available leakage test;
uncertainty is now genuinely calibrated rather than reported broken; failure
regions are mapped; two prior conclusions were corrected on evidence.

*Still capped by:* the target remains a proxy for true error (L-1), and without
precise ephemerides that is permanent. It is not covariance (L-2). 92% LEO.
Provenance unresolved.

## 11. Final model

```
gradient boosting (HistGradientBoostingRegressor, seed 20260829)
  + normalised split conformal calibration
  evaluated on grouped_by_population
  MAE 0.3591 dex (1.83x typical) · R2 +0.742
  90% interval covers 90.5%, median width 1.586 dex
```

## 12. Phase 4 prerequisites

**Blockers still open, still the user's decisions:**
1. **NOACK's license** — undecided since Phase 1.
2. **TLE data provenance** — source, date, terms still unrecorded.

**Data requirements established by Phase 3:**
3. **Dense per-object TLE history** (daily+, months) — hard prerequisite for
   manoeuvre detection (L-4).
4. **Precise ephemerides** — the only way past L-1/L-2. Without them, the target
   stays a proxy and the output stays a scalar, not covariance.
5. **Longer propagation intervals** in training data — the 1–7 day band
   under-covers and 7+ days is unsupported (M-3).

**Engineering:**
6. **Input-quality monitoring** — required before any deployment, given P3-2.
7. **Pair pre-filtering** — 310M pairs measured in Phase 1; algorithmic, must
   precede any language-level optimisation.
8. **Route propagation through the orbital layer** (TD-8, carried).

**C++:** still not justified. Phase 2's conclusion holds — the binding
constraint is algorithmic, and inference is 21.7 ms for 8,600 rows.
