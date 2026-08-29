# Phase 2 Decisions

Each decision records the evidence it rests on, so a later phase can reopen it
against new evidence rather than taste.

---

## D-1 — Track A (propagation residual) is the primary ML target

**Decision.** Predict the magnitude of TLE-to-TLE propagation inconsistency.

**Evidence.** A feasibility probe run *before* any modelling found 27,036 usable
samples with a 778× dynamic range, and the signal is physically coherent:
residuals grow with Δt (0.157 → 0.795 km across bands) and are **28× larger
below 600 km** (5.81 km vs 0.21 km) — the drag regime.

**Why not collision prediction.** Phase 1 §9 established the circularity: a model
whose features are physics-derived and whose label is a threshold on those same
quantities re-derives a formula it was handed. Track A has no closed-form
solution — TLE error growth is precisely what public two-line data omits — so
learning it is not circular.

**Status.** Validated. +60.2% MAE reduction over the physics baseline, replicated
on an independent split.

---

## D-2 — The target is a consistency residual, and is labelled as such

**Decision.** Call it "TLE-to-TLE consistency residual" everywhere, never
"position error" and never "covariance".

**Evidence.** Both element sets in a pair carry their own fit error. There are no
precise ephemerides in this repository, so true error is unobservable.

**Consequence.** The claim NOACK may make is bounded accordingly
(`model_limitations.md`, "What must not be claimed").

---

## D-3 — Grouped-by-object splitting is primary; temporal is reported alongside

**Decision.** Report both; treat grouped as the headline.

**Evidence.** Objects contribute up to 5 consecutive pairs sharing a regime and
drag coefficient. A random split would place near-duplicates on both sides. This
is the same duplication that broke SDARC's screening (Phase 1, D-2: 59,557
records for 24,907 objects).

**Result.** Grouped 0.297 dex, temporal 0.349 dex. Agreement across two
independent regimes is the main evidence the effect is real.

---

## D-4 — Random forest selected over gradient boosting

**Decision.** Random forest is the Phase 2 best model.

**Evidence.** Lower MAE on both splits (0.297 vs 0.311 grouped; 0.349 vs 0.355
temporal) and 3.5× faster to fit (0.70 s vs 2.48 s).

**Caveat recorded.** The margin is small. This is a selection on this dataset,
not a general claim about the two algorithms.

---

## D-5 — Log-space target

**Decision.** Train on `log10(residual / km)`.

**Evidence.** The raw target spans ~5 decades (p5 0.021 km, max 3,035 km). A
model fitted on kilometres is dominated by a handful of diverged objects.

**Benefit.** Errors become scale-free and interpretable: 0.3 dex means "wrong by
a factor of 2" at every magnitude, which is the operationally meaningful
statement for an uncertainty estimate.

---

## D-6 — Under-coverage reported, not corrected

**Decision.** Report 85.4% empirical coverage against a nominal 90% and leave it
uncorrected in Phase 2.

**Reasoning.** Recalibration is a Phase 3 concern (brief §12–13 assign
calibration to trust). Silently widening the intervals to hit 90% would
manufacture the number the brief explicitly forbids manufacturing.

---

## D-7 — Track C (conjunction threat intelligence) declared BLOCKED

**Decision.** No model trained. Recorded as a negative result.

**Evidence.** Blocked on two independent counts:
1. **Inputs do not exist.** Miss distance, TCA, relative velocity, and encounter
   geometry are all absent — building them is Phase 4, which brief §26 forbids here.
2. **No label exists**, and Phase 4 does not fix this. Operator manoeuvre
   decisions are not public; there have been ~5 catastrophic collisions ever;
   no CDM/Pc values are present. A threshold on miss distance would be circular.

**Forward path.** The defensible Phase 4+ formulation is a deterministic Pc
calculation using a Track A-derived uncertainty as the covariance input, with ML
confined to ranking and screening.

---

## D-8 — Reinforcement learning declined for Track D

**Decision.** Classical ΔV baselines delivered; RL not attempted.

**Evidence.**
- No environment exists — an agent needs conjunction geometry to act against.
- No reward can be written — it needs residual risk, which needs Pc, which needs
  covariance.
- The classical solution is **exact**: two-impulse coplanar transfer is closed
  form. RL cannot beat optimal.
- The action space is continuous and tiny (3 components, 1–2 burns), which is
  where direct numerical optimisation dominates.
- **Phase 1 precedent:** SDARC reached for DDQL before it had working physics.
  Repeating that would repeat its error.

**Where RL may earn its place (Phase 5, with evidence).** Sequenced multi-target
ADR campaigns under a fuel budget, and manoeuvre scheduling across many objects
and windows — both combinatorial and sequential. Neither is formulable until
Phase 4 exists.

**Validation delivered.** Hohmann LEO→GEO gives 3,892.6 m/s against a published
~3,935 m/s; the bi-elliptic crossover reproduces at a radius ratio near 11.94.

---

## D-9 — Physics rule retained as the Track B production detector

**Decision.** The one-sided Δa rise rule is the primary anomaly detector;
Isolation Forest is retained as a secondary, different-signal detector.

**Evidence.** The physics rule exploits a real asymmetry — drag removes energy,
so semi-major axis cannot rise without a manoeuvre or a data fault. The learned
detector's top-500 contains 248 items the physics rule does not flag, but
inspection shows these are dominated by decaying objects (perigee 140–170 km)
and unstable GTO element fits, not manoeuvres.

**Honest conclusion.** For manoeuvre detection specifically, the physics rule
wins. The learned detector is a useful *data-quality* detector, which is a
different and still valuable job — relabelled accordingly.

---

## D-10 — scikit-learn added; no deep-learning framework

**Decision.** Add scikit-learn 1.9.0. Do not add TensorFlow or PyTorch.

**Evidence.** The largest model fits in 2.5 s on CPU. There is no workload here
that a neural network or GPU would improve (brief §18): no sequence model was
justified, and 27k rows × 18 features is squarely tree-ensemble territory.
Phase 1 also recorded that SDARC's TensorFlow dependency was commented out of its
own requirements and its DDQL never ran — adding a heavyweight framework without
a workload for it would repeat that pattern.
