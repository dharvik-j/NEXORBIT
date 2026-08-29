# PHASE 2 — MODEL INTELLIGENCE REPORT

**Project:** NOACK — space-object intelligence and mitigation decision support
**Phase:** 2 — Intelligence model development
**Foundation:** Phase 1 `noack/` package @ `aed1006`
**Date:** 2026-08-29

Marked **FACT** (measured) · **OBSERVATION** (inference) · **HYPOTHESIS**
(untested) · **LIMITATION**.

---

## 1. Problem definition

Phase 2 answers one question: *what intelligence can ML add to orbital safety
that physics alone does not already provide?*

Four tracks were investigated. Two produced working systems, one was declined on
evidence, one is blocked.

| Track | Question | Outcome |
|---|---|---|
| **A** Propagation uncertainty | How wrong is a propagated element set? | **DELIVERED** — 60% better than physics baseline |
| **B** Anomaly detection | Which orbital changes are unexplainable? | **DELIVERED** — physics rule wins over learned model |
| **C** Threat intelligence | Which conjunctions matter? | **BLOCKED** — no inputs, and no label even after Phase 4 |
| **D** Manoeuvre optimisation | What manoeuvre, at what cost? | **CLASSICAL BASELINE DELIVERED**, RL declined |

## 2. Why ML is needed

The honest answer is: for most of orbital safety, **it is not**. Propagation,
frames, geometry, and transfer ΔV are solved deterministically, and Phase 1
demonstrated the cost of reaching for ML before the physics works.

ML earns its place at exactly one point in this pipeline: **public two-line
element sets ship with no uncertainty information at all.** There is no closed
form for how a TLE degrades. That gap is real, it is what deterministic
conjunction assessment is missing, and it is what Track A estimates.

**FACT.** The physics-only baseline (a power law in propagation interval)
achieves MAE 0.746 dex against a constant predictor's 0.758 — R² = +0.066. Physics
alone explains almost nothing here. The learned model reaches 0.297 dex. That
gap **is** the answer to §2.

## 3. Dataset

**FACT.** Built from the Phase 1 corpus. Full detail in `dataset_strategy.md`.

| Quantity | Value |
|---|---|
| TLE records ingested | 59,557 |
| Distinct objects | 24,907 |
| **Usable samples (pairs)** | **26,930** |
| Objects contributing | 17,093 |
| Features | 18 (`fv1`) |
| Rejected | 12,297 (8,789 interval out of range; 3,500 single-record; 8 implausible) |

Target distribution (km): p5 0.021 · p50 **0.289** · p95 16.25 · max 3,035.
Regimes: LEO 92.2% · GEO 4.5% · MEO 2.7% · GTO/HEO 0.7%.

**Carried from Phase 1:** the median residual (0.289 km) is about a third of the
1 km threshold SDARC screened against, and p75 (1.94 km) exceeds it outright.

## 4. Data provenance

**LIMITATION, unresolved.** Source, retrieval date, and license of the TLE corpus
remain unrecorded — inherited from Phase 1 and **not fixed here**. No Phase 2
result should be redistributed until this is established. Flagged again in §28.

## 5. Target / label design

**Chosen: Option 2 in the brief's taxonomy — historical orbital residuals.**

```
r_prop  = SGP4(elements(t0), t1)     old elements propagated forward
r_fresh = SGP4(elements(t1), t1)     fresh elements at their own epoch
residual_km = |r_prop − r_fresh|
```

**What it is:** an empirical, measured *consistency* residual between successive
public element sets.

**What it is not:** true position error against a precise ephemeris (none exist
in this repository), and **not covariance**.

**Why it is not circular:** there is no closed-form expression for TLE error
growth — it is precisely what public two-line data omits. Features come only
from the earlier element set plus the interval; the target derives from a later
set the model never sees.

Track B uses a separate, explicitly **weak, physics-derived** label (Option 1),
used only for measuring agreement — never as a training target.

## 6. Leakage analysis

**FACT.** Run *before* any training, and asserted in the experiment script.

| Check | grouped | temporal |
|---|---|---|
| index overlap between folds | 0 | 0 |
| partition covers all rows | True | True |
| objects shared train/test | **0** | 4,159 (by design) |
| duplicate feature rows train/test | 1 | 0 |
| strongest feature-target \|r\| | 0.425 (`inclination_deg`) | 0.425 |
| features with \|r\| > 0.95 | **none** | **none** |
| test epochs follow train epochs | — | **True** |

Six leakage classes were addressed: target, temporal, object, duplicate,
physics-formula, and preprocessing. Object leakage was the live risk — objects
contribute up to 5 near-duplicate pairs, so a random split would have inflated
results. The grouped split eliminates it (0 shared objects).

A test injects a deliberate leak and asserts the checker catches it, so the
check is verified rather than assumed.

## 7. Feature engineering

18 physically meaningful features, version `fv1`. Full catalogue in
`feature_engineering.md`. No raw TLE strings reach any model.

**Structural guarantee:** `build_features(elements, dt_days, checksum_ok)` takes
one element set and a scalar. It is *incapable* of seeing the later element set.
A test pins the signature. Phase 1 found SDARC's frame defect survived because
nothing prevented it; the lesson is applied here.

Measured importance (permutation, MAE degradation in dex): `log10_dt_days`
+0.166 · `inclination_deg` +0.102 · `apogee_alt_km` +0.088 · `eccentricity`
+0.075 · `ndot` +0.062 · `sma_km` +0.061 · `perigee_alt_km` +0.058.

**OBSERVATION.** The ordering is physically coherent — interval, then geometry,
then explicit drag terms.

## 8–9. Baseline and advanced models

Full table in `model_comparison.md`.

### Grouped split (no object spans folds) — headline

| Model | MAE (dex) | median × | R² | ρ |
|---|---|---|---|---|
| constant | 0.7579 | 4.40× | −0.037 | +0.442 |
| physics power law | 0.7458 | 4.94× | +0.066 | +0.255 |
| linear | 0.5237 | 2.68× | +0.475 | +0.693 |
| **random forest** | **0.2968** | **1.63×** | **+0.795** | **+0.898** |
| gradient boosting | 0.3109 | 1.70× | +0.785 | +0.890 |

### Temporal split — confirmation

| Model | MAE (dex) | median × | R² |
|---|---|---|---|
| physics power law | 0.8171 | 6.33× | +0.057 |
| **random forest** | **0.3492** | **1.85×** | **+0.767** |

## 10. Uncertainty approach

Quantile gradient boosting at 0.05 / 0.50 / 0.95 gives a genuine 90% prediction
interval rather than a bare point estimate.

| Metric | Value |
|---|---|
| point estimate MAE | 0.3108 dex (1.66×) |
| **empirical coverage vs nominal 90%** | **85.4%** |
| median interval width | 1.20 dex |
| below lower / above upper | 6.8% / 7.8% |

**The intervals are too narrow, and this is reported as measured.** Widening them
to hit 90% would manufacture the number the brief forbids manufacturing. The
near-symmetric miss points at a global width problem — a conformal
recalibration task for Phase 3.

## 11. Anomaly detection (Track B)

**The physical asymmetry:** drag removes energy, so for an unpowered object the
semi-major axis can only *decrease*. A significant **rise** cannot be drag.

| Detector | P@100 | P@1000 | lift@100 |
|---|---|---|---|
| robust z-score on Δa rate | 100.0% | 55.6% | 47.8× |
| isolation forest | 44.0% | 45.8% | 21.0× |

**FACT.** 2.09% of samples show an unexplainable Δa rise (>0.5 km).

**OBSERVATION — the interesting part.** Isolation Forest's top-500 contains **248
items the physics rule does not flag** (vs 19 for the z-score), so it *is* finding
a different signal. Inspection of the top-ranked items shows it is dominated by
decaying objects (perigee 140–170 km) and unstable GTO element fits — **data
quality, not manoeuvres**. It is relabelled accordingly and retained for that job.

**For manoeuvre detection specifically, the physics rule wins.** That is a valid
scientific result and is reported as one.

**FACT — the spot-check failed, and why.** ISS (25544) shows max Δa of −0.0035 km
across its 5 records: no reboost was captured. With a mean of 2.39 records per
object over 55 days, a manoeuvre is only visible if it happens to fall between
two element sets of that object. **The sampling is too sparse, not the detector
too weak.** This is a hard Phase 4 data requirement.

## 12. Threat intelligence (Track C)

**BLOCKED — on two independent counts.**

**1. Inputs do not exist.** Miss distance, TCA, relative velocity, and encounter
geometry are all absent. Building them is Phase 4, which brief §26 forbids here.

**2. No label exists — and Phase 4 does not fix this.** Operator manoeuvre
decisions are not public; there have been roughly five catastrophic on-orbit
collisions in history; no CDM or Pc values are present. A threshold on miss
distance would be circular by Phase 1 §9.

**No model was trained, because training one would have required inventing the
label.** Recorded as a negative result.

**Forward path.** The defensible Phase 4+ formulation is a *deterministic* Pc
calculation using a Track A-derived uncertainty as its covariance input, with ML
confined to ranking and screening acceleration.

## 13. Optimization / RL investigation (Track D)

**Classical baselines delivered and validated:**

| Check | NOACK | Published | Verdict |
|---|---|---|---|
| Hohmann LEO(300 km)→GEO ΔV | 3,892.6 m/s | ~3,935 m/s | **PASS** |
| transfer time | 5.28 h | ~5.25 h | **PASS** |
| bi-elliptic crossover | between 12 and 15 | ~11.94 | **PASS** |

**Why plane changes must be a last resort** — a constraint SDARC's optimizer never
encoded:

| Manoeuvre | ΔV (m/s) |
|---|---|
| raise 500 → 2000 km | 713 |
| inclination change 5° @ 500 km | 664 |
| inclination change 28.5° @ 500 km | 3,748 |

**Avoidance ΔV falls inversely with warning time** — 185 mm/s at 30 min lead
versus 1.3 mm/s at 72 h for a 1 km along-track separation.

> **The operational conclusion: early, confident warning is worth far more than a
> clever optimizer.** That is a direct argument for investing in Track A
> uncertainty and Phase 4 screening rather than in a learned policy.

**RL declined**, on five grounds: no environment exists; no reward can be written
without Pc; the classical solution is *exact* (RL cannot beat optimal); the
action space is continuous and tiny; and Phase 1 precedent — SDARC reached for
DDQL before it had working physics.

**Where RL may earn its place (Phase 5):** sequenced multi-target ADR campaigns
under a fuel budget, and manoeuvre scheduling across many objects and windows.
Both combinatorial and sequential. Neither formulable until Phase 4 exists.

## 14. Model comparison

**Does complexity buy anything? Yes, decisively — and it replicates.**

| Split | physics baseline | best model | MAE reduction |
|---|---|---|---|
| grouped_by_object | 0.7458 dex (4.94×) | 0.2968 dex (1.63×) | **−60.2%** |
| temporal | 0.8171 dex (6.33×) | 0.3492 dex (1.85×) | **−57.3%** |

Random forest edges gradient boosting on both splits and fits 3.5× faster. The
margin is small; recorded as a selection on this dataset, not a general claim.

## 15. Metrics

Reported in **both** unit systems throughout, because log-space MAE is not an
operationally meaningful number and kilometre-space MAE is dominated by outliers:

- **log space** — MAE/RMSE in dex, plus median factor error `10**MAE`, read as
  "typically wrong by a factor of N".
- **physical space** — MAE and median absolute error in km.
- **ranking** — Spearman ρ (+0.898 best), which matters if the output is used to
  prioritise rather than to quantify.
- **intervals** — empirical coverage, width, and directional miss.

## 16. Calibration

Covered in §10. **85.4% against nominal 90%, under-covered, uncorrected,
reported as measured.**

## 17. Error analysis

**By regime** (random forest, grouped):

| Regime | n | MAE (dex) | median × |
|---|---|---|---|
| LEO | 4,890 | 0.3040 | 1.69× |
| MEO | 157 | 0.3415 | 1.91× |
| GTO/HEO | 39 | 0.3501 | 1.80× |
| GEO | 252 | **0.4202** | 2.08× |

**HYPOTHESIS.** GEO is hardest plausibly because GEO residuals are dominated by
station-keeping manoeuvres — and a manoeuvre is not an error-growth process.
Untested; it links directly to limitation L-3.

**By propagation interval:** MAE is *worst* in the 0–0.25 day band (0.3797) where
the residual is smallest and dominated by element-set fit noise — i.e. where
there is least real signal. That is the expected shape, not a defect.

## 18. Visualization analysis

Seven figures, `phase2_01` … `phase2_07`. Detail in `visualization.md`.

Three findings came from plotting rather than from the metrics table: the physics
baseline is visibly no better than a constant; there is a noise floor at small
residuals that explains the short-interval MAE; and the interval under-coverage
is symmetric, which diagnoses it as a width problem rather than a skew.

## 19. Performance

| Stage | Measured |
|---|---|
| dataset build (26,930 pairs from 59,557 records) | 2.4 s |
| random forest fit | 0.70 s |
| gradient boosting fit | 2.48 s |
| quantile ensemble (3 models) | 2.4 s |
| Isolation Forest fit / inference (26,938) | 2.61 s / 0.30 s |
| full test suite (90 tests) | 6.4 s |

**No GPU used and none justified** (brief §18). There is no neural model and no
batch large enough to amortise transfer cost. **No C++ justified either** — the
Phase 1 conclusion holds: the binding constraint at Phase 4 scale is 310M
unenumerated pairs, an algorithmic problem, not a language one.

## 20. Reproducibility

Seed `20260829` throughout. Every run writes an `ExperimentRecord` with dataset
and feature versions, hyperparameters, library versions, git commit, platform,
and timings.

**FACT — a caveat worth recording.** `RandomForestRegressor` with `n_jobs=-1` is
**not bit-exact** across repeated `predict()` calls: thread-parallel aggregation
varies float summation order. Measured max difference **3.33e-16** (one ULP).
With `n_jobs=1` it is bit-identical. Benchmarks are therefore reproducible to
~1e-12, not to the bit — encoded in the test suite rather than assumed.

## 21–23. Limitations

Full treatment in `model_limitations.md`. Summary:

**Scientific.** The target is a proxy not truth (L-1) · it is not covariance and
has no directional structure (L-2) · manoeuvres contaminate the residual (L-3) ·
sampling too sparse for manoeuvre detection (L-4) · inclination importance is
probably population identity (L-5, hypothesis) · 92% LEO imbalance (L-6) ·
provenance unknown (L-7).

**Model.** Intervals under-covered (M-1) · reproducible to 1e-12 not bit (M-2) ·
**extrapolation beyond 7 days untested** (M-3 — and that is exactly where Phase 1
found SDARC operating, at median −52 days) · no temporal model (M-4) · noise
floor at small residuals (M-5).

**Engineering.** TD-8 `dataset.py` propagates outside the orbital layer · TD-9 no
model persistence · TD-10 independent quantile models can cross · TD-11 no CI ·
TD-12 Alpha-5 designators still dropped.

## 24–25. Best model and why

**Random forest on the grouped-by-object split, for Track A propagation-residual
magnitude.**

| Metric | Value |
|---|---|
| MAE | **0.2968 dex** |
| typical factor error | **1.63×** |
| R² | **+0.795** |
| Spearman ρ | **+0.898** |
| improvement over physics baseline | **−60.2% MAE** |
| fit time | 0.70 s |

Selected because it wins on both split regimes, fits 3.5× faster than gradient
boosting, and its feature reliance is physically coherent. The replication across
two independent splits is the main evidence the result is real.

**Defensible claim:** *estimates the magnitude of TLE-to-TLE propagation
inconsistency to within a factor of ~1.6 on objects never seen in training, 60%
better in MAE than a physics-only power law.*

## 26. What failed

1. **The physics baseline** — barely beat a constant (R² = +0.066). Δt alone
   explains almost nothing on this corpus. An informative failure: it is *why*
   ML has a role here.
2. **Isolation Forest for manoeuvre detection** — lost to a two-line physics rule.
   It found data-quality anomalies instead, and was relabelled rather than
   discarded.
3. **The ISS manoeuvre spot-check** — no reboost detected. Traced to sampling
   density, and turned into a Phase 4 data requirement.
4. **Interval calibration** — 85.4% against a 90% target. Left uncorrected and
   handed to Phase 3.
5. **Track C** — blocked before a line of model code was written.

## 27. What must NOT be carried forward

- ❌ Any claim that NOACK "predicts collision risk" — Track C is blocked.
- ❌ Any use of Track A output as **covariance**. It is a scalar magnitude with no
  directional structure.
- ❌ Applying the model beyond ~7 day propagation intervals (M-3).
- ❌ Calling flagged element changes "manoeuvres" (L-4).
- ❌ Calling Track D results "optimal avoidance manoeuvres" — they are classical
  baselines.
- ❌ SDARC's DDQL, in any repaired form. D-8 records why.

## 28. Phase 3 requirements

**Blockers carried forward, unchanged and still the user's decisions:**

1. **NOACK's license** — still undecided (Phase 1 §20). Gates all reuse.
2. **TLE data provenance** — still unrecorded. Gates redistribution.

**Phase 3 work implied by Phase 2 evidence:**

3. **Recalibrate the intervals** — conformal prediction on a held-out
   calibration fold. The symmetric miss makes this tractable.
4. **Test the inclination hypothesis (L-5)** — SHAP or a population-stratified
   ablation to determine whether the model relies on population identity rather
   than physics. This is the single most important explainability question.
5. **Separate manoeuvres from error (L-3)** — Tracks A and B measure overlapping
   phenomena; GEO's poor MAE is the visible symptom.
6. **Robustness testing** — missing features, noise injection, distribution shift.
   None performed in Phase 2; all are Phase 3 scope.
7. **Route propagation through the orbital layer** (TD-8).

**Phase 4 requirements identified by Phase 2:**

8. **Dense per-object TLE history** — daily or better, over months. Hard
   prerequisite for credible manoeuvre detection (L-4).
9. **Conjunction geometry** — miss distance, TCA, relative velocity, encounter
   geometry. Unblocks Track C's *inputs* (but not its label).
10. **Precise ephemerides** if true error is ever to be measured rather than
    proxied (L-1). Without them, L-1 and L-2 are permanent.
11. **Pair pre-filtering** — 310M pairs, measured in Phase 1. Algorithmic, and
    must precede any language-level optimisation.

## 29. Exact files changed

**Created — `noack/src/noack/ml/` (8 modules):**
`__init__.py` · `features.py` · `dataset.py` · `splits.py` · `models.py` ·
`evaluation.py` · `anomaly.py` · `maneuver.py` · `registry.py`

**Created — experiments (5):**
`experiments/phase2/probe_track_a.py` · `run_track_a.py` · `run_track_b.py` ·
`run_track_c_d.py` · `make_figures.py`

**Created — tests:** `tests/test_ml.py` (48 tests)

**Created — docs (8):** `phase2_report.md` · `ml_architecture.md` ·
`dataset_strategy.md` · `feature_engineering.md` · `model_comparison.md` ·
`experiment_tracking.md` · `model_limitations.md` · `visualization.md` ·
`phase2_decisions.md` · `external_references.md`

**Created — outputs:** 7 figures (`phase2_01`…`phase2_07`), 11 experiment records

**Modified:** `evaluation.py` — added `IntervalMetrics.as_dict()` (slots
dataclasses have no `__dict__`)

**Dependency added:** `scikit-learn` 1.9.0

**No SDARC file was touched in Phase 2.** Its working tree still carries only the
single Phase 1 encoding fix.

## 30. Git commits

See `git -C noack log --oneline`. Phase 2 commits are prefixed `phase2:`.

## 31. Tests

**90 passing** (42 Phase 1 + 48 Phase 2), 6.4 s.

Phase 2 coverage per brief §23: feature generation · missing values · split
integrity · **leakage checks, including an injected leak the checker must catch**
· inference shape · determinism to stated tolerance · invalid input handling ·
metric correctness including edge cases · reproducibility under fixed seed ·
**physics-boundary enforcement**.

The boundary test asserts that `models`, `evaluation`, and `splits` contain no
reference to `sgp4`, `Sgp4Propagator`, or `noack.orbital` — so a future change
that pulls propagation into a model fails the suite.

## 32. Phase 2 readiness score

### Success criteria (brief §30)

| Criterion | Status |
|---|---|
| Scientifically meaningful target selected | ✅ Track A |
| Target selection justified | ✅ feasibility probe before modelling |
| Dataset audited | ✅ `dataset_strategy.md` |
| Labels/targets documented | ✅ incl. what it is *not* |
| Leakage analysis completed | ✅ 6 classes, verified by injected leak |
| Temporal/object splitting correct | ✅ both, both reported |
| Baseline model exists | ✅ constant + physics power law |
| Advanced model exists | ✅ RF, GBM, quantile ensemble |
| Reproducible training | ✅ seed + registry, tolerance stated |
| Evaluation correct | ✅ dual units, ranking, intervals |
| Uncertainty handled honestly | ✅ under-coverage reported uncorrected |
| Multiple approaches compared | ✅ 5-model ladder × 2 splits |
| Anomaly detection evaluated | ✅ physics rule wins |
| Threat intelligence evaluated | ✅ blocked, with evidence |
| RL investigated after classical baseline | ✅ declined on 5 grounds |
| No unsupported claims | ✅ §27 lists forbidden claims |
| Scientific visualizations | ✅ 7 figures |
| Model artifacts versioned | ⚠️ configs+metrics versioned; **models not persisted (TD-9)** |
| Experiments reproducible | ✅ to 1e-12, caveat recorded |
| Tests pass | ✅ 90/90 |
| Performance measured | ✅ |
| Limitations documented | ✅ 12 entries |
| Phase 3 requirements identified | ✅ 7 |
| Phase 4 requirements identified | ✅ 4 |

**23 of 24 fully met; 1 partial (TD-9).**

### Score: **8.5 / 10**

**What earns it.** A target chosen from a feasibility probe rather than from
preference. A 60% improvement over the physics baseline, replicated on an
independent split. Leakage checked before training and verified by injecting a
leak. Uncertainty reported under-covered rather than quietly widened. Two tracks
declined on evidence — including RL, which the reference repository's own failure
argues against. A reproducibility caveat found and encoded rather than ignored.

**What holds it back.** The target is a proxy, and without precise ephemerides
that is permanent (L-1, L-2). Intervals are not yet calibrated (M-1). Models are
not persisted (TD-9). The two Phase 1 blockers — license and data provenance —
are still open and still the user's decisions.

### Recommendation

**Phase 2 is ready to close.**

Phase 3 has clear, evidence-driven work: recalibrate the intervals, and test
whether the model is leaning on population identity rather than physics (L-5).
That second question is the one most likely to change what Phase 2 is worth.

**STOP. Awaiting explicit authorization for Phase 3.**
