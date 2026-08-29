# Model Limitations — Phase 2

Marked **FACT** (measured), **OBSERVATION** (inference from evidence),
**HYPOTHESIS** (untested), **LIMITATION**.

## Scientific limitations

**L-1 — The target is a proxy, not truth. (FACT)**
The Track A target measures *consistency between successive TLEs*, not true
position error against a precise ephemeris. Both element sets carry their own
fit error, so the residual can both over- and under-state true error. This is
the single most misusable result in Phase 2.

**L-2 — This is not covariance. (FACT)**
A learned scalar error magnitude is not a 6×6 state covariance matrix. It has no
directional structure — no along-track / cross-track / radial decomposition —
and real TLE error is strongly anisotropic, dominated by the along-track
component. Conjunction probability requires the full matrix. Track A output is
an *input* to that work, not a substitute for it.

**L-3 — Manoeuvres are not error. (OBSERVATION)**
Where an object manoeuvres between two element sets, the residual measures the
manoeuvre, not propagation error. GEO shows the worst MAE (0.42 dex), and GEO
objects station-keep constantly. Tracks A and B are measuring overlapping
phenomena, and neither cleanly separates them.

**L-4 — Sampling is too sparse for manoeuvre detection. (FACT)**
Mean 2.39 records per object over 55 days. The ISS spot-check found no reboost
because the sampling missed it, not because the detector failed. Credible
manoeuvre detection needs daily-or-better per-object history over months.

**L-5 — Inclination importance is probably population identity. (HYPOTHESIS)**
Inclination ranks 2nd in permutation importance. It is likely acting as a proxy
for large shared-inclination populations (sun-synchronous, Starlink shells) that
also share element-set quality — not as a causal physical driver. Untested;
Phase 3 explainability should probe it.

**L-6 — Regime coverage is badly imbalanced. (FACT)**
92.2% LEO. GTO/HEO has 39 test samples. Non-LEO numbers are weakly supported and
are always reported with their `n` attached.

**L-7 — Data provenance is still unknown. (FACT, inherited from Phase 1)**
Source, retrieval date, and license of the TLE corpus remain unrecorded. Phase 2
did not resolve this, and no result should be redistributed until it is.

## Model limitations

**M-1 — Intervals are under-covered. (FACT)** 85.4% empirical against a nominal
90%. The miss is near-symmetric (6.8% low / 7.8% high), suggesting a global
width problem rather than a skew. Not corrected in Phase 2; conformal
recalibration is a Phase 3 task.

**M-2 — Reproducible to 1e-12, not to the bit. (FACT)** `n_jobs=-1` tree
aggregation varies float summation order; measured 3.33e-16 difference.
`n_jobs=1` is bit-exact.

**M-3 — Extrapolation beyond 7 days is untested. (LIMITATION)** 99% of training
intervals are under 1 day. The model has effectively no evidence about
week-scale propagation — which is exactly where Phase 1 found SDARC operating
(median −52 days). Applying it there would be unsupported.

**M-4 — No temporal model. (LIMITATION)** Each pair is treated independently.
Per-object history exists and is unused. A sequence model is a plausible Phase 3
experiment but was not justified by Phase 2 evidence.

**M-5 — Worst performance where the signal is smallest. (OBSERVATION)** MAE is
highest in the 0–0.25 day band, where the residual approaches element-set fit
noise. There may be a noise floor the model cannot pass.

## Engineering limitations / technical debt

| # | Item | Impact |
|---|---|---|
| TD-8 | `dataset.py` calls `Satrec.sgp4()` directly rather than through `noack.orbital` | Propagation happens outside the layer that owns it. Works, but it is the exact class of drift Phase 1 warned about. Route through the orbital layer in Phase 3. |
| TD-9 | No model artifact serialisation | The registry records metrics and config but does not persist fitted models; every run refits. Acceptable at 2.5 s, not later. |
| TD-10 | `QuantileEnsemble` fits three independent models | Quantiles can cross; currently patched by sorting. A single multi-quantile model would be cleaner. |
| TD-11 | No CI | 90 tests, manual invocation only. Carried from Phase 1 (TD-6). |
| TD-12 | Alpha-5 designators unsupported | 110 records (0.2%) dropped. Carried from Phase 1 (TD-1). |

## What must not be claimed

- ❌ "NOACK predicts collision risk" — Track C is **blocked**; no such model exists.
- ❌ "NOACK estimates orbital covariance" — see L-2.
- ❌ "NOACK detects satellite manoeuvres" — see L-4. The defensible claim is
  "flags element changes that drag cannot explain".
- ❌ "Optimal avoidance manoeuvres" — Track D provides classical *baselines* only.
- ✅ "Estimates the magnitude of TLE-to-TLE propagation inconsistency to within a
  factor of ~1.6 on held-out objects, 60% better in MAE than a physics-only
  power law."
