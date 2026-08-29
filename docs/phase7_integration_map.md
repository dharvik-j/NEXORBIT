# PHASE 7 — INTEGRATION MAP

What already existed, what connects to what, and the short list of things that
genuinely did not exist yet. The rule for this phase was **do not rebuild**, so
this document is written to be checkable: every "REUSED" row names the module
that was called, not a description of similar behaviour.

---

## 1. Inventory — what Phases 1–6 already provided

| Capability | Module | Phase | Phase 7 action |
|---|---|---|---|
| TLE / OMM ingestion, checksums, dedup, freshness | `data/tle.py`, `data/providers.py`, `data/catalog.py` | 1 | **REUSED** unchanged |
| Time systems, Julian date, GMST | `orbital/timescales.py` | 1 | **REUSED** unchanged |
| TEME / ECEF / geodetic frames | `orbital/frames.py` | 1 | **REUSED** unchanged |
| SGP4 propagation, batch sampling | `orbital/propagation.py`, `export/scenario.py` | 1 | **REUSED** unchanged |
| Orbit regime classification | `orbital/regimes.py` | 1 | **REUSED** unchanged |
| Feature engineering, residual dataset | `ml/features.py`, `ml/dataset.py` | 2 | **REUSED** unchanged |
| Population-grouped splits, leakage checks | `ml/splits.py` | 2 | **REUSED** unchanged |
| Gradient boosting / RF / quantile models | `ml/models.py` | 2 | **REUSED** unchanged |
| Normalised split conformal intervals | `ml/calibration.py` | 3 | **REUSED** unchanged |
| Permutation importance, PD, local attribution | `ml/evaluation.py`, `ml/explain.py` | 3 | **REUSED** unchanged |
| Conjunction screening, TCA refinement | `conjunction/*` | 4 | **REUSED** unchanged |
| Threat ranking | `threat/ranking.py` | 4 | **REUSED** unchanged |
| CW dynamics, deviations, RK4 reference | `mitigation/dynamics.py` | 5 | **REUSED** unchanged |
| Manoeuvre model, delta-v, propellant | `mitigation/maneuver.py` | 5 | **REUSED** unchanged |
| Evaluation with mandatory secondary screening | `mitigation/evaluate.py` | 5 | **EXTENDED** (one method) |
| Multi-objective ranking, Pareto front | `mitigation/optimize.py` | 5 | **REUSED** unchanged |
| ADR / deorbit planning | `mitigation/adr.py` | 5 | **REUSED** unchanged |
| Fragmentation model with labelled assumptions | `simulation/scenarios.py` | 5 | **REUSED** unchanged |
| Bundle export, state sampling | `export/scenario.py` | 6 | **EXTENDED** (fragment sidecar) |
| React / R3F scene, objects, trajectories, HUD | `web/src/**` | 6 | **EXTENDED** (new panels + paths) |

## 2. What did not exist, and had to be built

Four things. Each is a gap, not a replacement.

| New | Why nothing existing covered it |
|---|---|
| `export/launch.py` | Nothing in Phases 1–6 placed an object below orbit. A launch site is a geodetic coordinate that must be rotated into TEME, and the ascent between pad and insertion is not orbital mechanics at all. |
| `export/failure.py` | Phase 5 answers "what manoeuvre AVOIDS this?" Phase 7 asks the inverse — "what error CAUSES it?" — which is a different search over a different space, and a fragment cloud that has no element set for SGP4 to propagate. |
| `ManeuverEvaluator.refined_miss` | Phase 5's public surface answers questions about *manoeuvres*. The failure solver asks about an arbitrary RSW *error*, which is not a manoeuvre and must not be recorded as one. Eight lines delegating to the existing `_pair_miss`; no computation was copied. |
| `fragments.f32` sidecar | Phase 6 shipped fragment *velocities* and the browser extrapolated in a straight line. Phase 7 requires every rendered object to correspond to a calculated state. |

## 3. The chain, end to end

```
CelesTrak GP (OMM) + SATCAT
        │  data/providers.py → data/catalog.py     [Phase 1]
        ▼
  19,141 distinct objects, provenance + freshness banded
        │  orbital/regimes.py                       [Phase 1]
        ▼
  threat selection: real FRESH LEO debris
        │  export/scenario.py :: sample_states → SGP4   [Phase 1]
        ▼
  2,002 objects × 361 epochs, TEME, states.f32
        │
        ├─► ml/dataset.py → ml/models.py → ml/calibration.py   [Phases 2–3]
        │        └─ calibrated 90% interval for BOTH objects at this lead time
        │        └─ ml/evaluation.py + ml/explain.py → why
        │
        ├─► mitigation/evaluate.py :: baseline                 [Phases 4–5]
        │        └─ refined TCA, miss distance, relative speed
        │              │
        │              ├─► maneuver.candidate_grid → evaluate → optimize.rank
        │              │        └─ secondary screening (hard constraint)
        │              │        └─ RE-SCREENING with the SAME evaluator
        │              │
        │              └─► export/failure.py :: solve_impact_delta_v
        │                       └─ calls evaluate.refined_miss, 1,126 times
        │                       └─ simulation/scenarios.py :: generate_fragments
        │                       └─ failure.propagate_fragments (two-body + J2)
        │                       └─ failure.count_cascade_conjunctions (cKDTree)
        │
        └─► export/launch.py :: ascent_profile
                 └─ orbital/frames.py + timescales.gmst_at for the pad
                 └─ ends EXACTLY on the canonical SGP4 insertion state
        │
        ▼
  export/scenario.py :: ScenarioBundle.write
        │  manifest.json objects.json trajectories.json events.json
        │  mitigation.json timeline.json states.f32 fragments.f32
        ▼
  web/src/data/loader.ts  ── live source, or local bundle on any failure
        ▼
  web/src/sim/interpolate.ts  ── display interpolation ONLY, never propagation
        ▼
  R3F scene + HUD panels
```

## 4. Joins that had to be got right

**One propagator for any before/after comparison.** The mitigated miss and the
baseline miss are produced by the same `ManeuverEvaluator`, so the difference
measures the manoeuvre rather than a change of engine. `test_phase7.py ::
test_the_null_manoeuvre_reproduces_the_baseline_exactly` pins this: doing
nothing must reproduce the baseline to `rel=1e-12`.

**The failure solver optimises the same quantity the ranking reports.** Both go
through `refined_miss`; `test_refined_miss_matches_what_evaluate_reports`
asserts the two paths agree exactly, so the two halves of the demonstration stay
comparable.

**The ascent hands off to the canonical state.** The last ascent sample equals
the first nominal SGP4 sample to within 10 mm, checked on both sides of the
language boundary (`test_profile_ends_exactly_at_the_canonical_insertion_state`
in Python, `the ascent starts at the surface, ends on orbit` in vitest).

**The globe is oriented against TEME.** Objects are in a quasi-inertial frame;
a fixed globe would put every object over the wrong ground. The manifest carries
`gmstRad` from `timescales.gmst_at` and `earthRotationRateRadS`, and the scene
applies `gmst0 + rate·t`. No orbital mechanics is duplicated in the browser.

**The fragment cloud starts where the solved collision actually is.** Not at the
baseline conjunction point — the failure trajectory has its own TCA. Checked in
both suites.

## 5. Deliberate non-integrations

| Not done | Why |
|---|---|
| Live API as a startup dependency | The frozen bundle is the contract. A configured live source is *preferred*, but any failure falls back and the HUD says so. |
| SGP4 for fragments | Fragments have no element set. SGP4 is a mean-element theory and cannot represent them. Two-body + J2 is used and named in the manifest. |
| Collision probability | Public element sets carry no covariance. `test_no_collision_probability_is_published_anywhere` greps the shipped manifest, so the rule cannot be satisfied by renaming a field. |
| A second Earth/orbit renderer | The Phase 6 scene was extended in place: two trajectory kinds, one marker colour parameter, one fragment source swap. |
| RL manoeuvre selection | Phase 2 measured that it did not beat the analytic optimiser. Phase 7 does not resurrect it. |

## 6. Files changed in Phase 7

**New:** `src/noack/export/launch.py`, `src/noack/export/failure.py`,
`tests/test_phase7.py`, `web/.env.example`, `web/public/textures/*`,
`docs/phase7_integration_map.md`, `docs/final_architecture.md`,
`docs/final_demo.md`, `docs/phase7_report.md`.

**Extended:** `src/noack/export/scenario.py` (fragment sidecar, Earth rotation
rate), `src/noack/mitigation/evaluate.py` (`refined_miss`),
`experiments/phase6/build_scenario.py` (launch, ML, failure, cascade sections),
`web/src/data/{types,loader}.ts`, `web/src/scene/{Earth,Scene,Trajectories}.tsx`,
`web/src/ui/Panels.tsx`, `web/src/App.tsx`,
`web/src/__tests__/scenario.test.ts`.

**Unchanged:** every module in `data/`, `orbital/`, `ml/`, `conjunction/`,
`threat/`, `simulation/`, and all of `mitigation/` except the eight-line
`refined_miss` addition.
