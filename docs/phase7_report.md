# PHASE 7 — FINAL INTEGRATION, VALIDATION & DEMONSTRATION

**Foundation:** Phase 6 @ `4212d56` · **Date:** 2026-08-29
**Tests:** 319 Python + 67 frontend = **386 passing**
**Bundle:** 9.79 MB · **Frontend build:** 1,012 kB (282 kB gzip), clean `tsc`

---

## 1. What Phase 7 actually did

The rule was **do not rebuild**. Measured against that:

| | |
|---|---|
| Modules reused unchanged | **31 of 33** |
| Modules extended | **2** (`export/scenario.py` +21 lines, `mitigation/evaluate.py` +13) |
| Modules created | **2** (`export/launch.py`, `export/failure.py`) |
| Modules rewritten or replaced | **0** |
| Lines deleted from `src/noack/` | **0** |

`docs/phase7_integration_map.md` has the full inventory with the reason for each
row. The four genuinely new pieces are: a launch that is not orbital mechanics,
an inverse-problem solver that asks what error *causes* a collision rather than
what manoeuvre avoids one, a public entry point so that solver does not have to
fabricate a mislabelled `Maneuver`, and a binary sidecar so fragments can be
rendered from integrated states instead of extrapolated in the browser.

## 2. The demonstration, end to end

| Stage | Result |
|---|---|
| Catalogue | 19,141 distinct objects, CelesTrak GP (OMM) + SATCAT, provenance and freshness per object |
| Scene | 2,002 objects × 361 epochs = 722,000 states, TEME, 30 s sampling |
| Launch | Kourou, kinematic, −0.18 → 862.16 km, ends **exactly** on the SGP4 insertion state |
| Threat | **29750 FENGYUN 1C DEB** — real catalogue data |
| Conjunction | **4.830 km** at T+01:35:48, **14.793 km/s** relative |
| Uncertainty | primary 0.027 km, secondary 0.019 km, combined **0.033 km**, margin **145.4×** |
| Mitigation | along-track posigrade **20 m/s**, 4.830 → **37.904 km**, 2.40 kg, no secondary hazard |
| Failure | solved RSW **[+0.625, −2.188, −2.813] m/s**, \|Δv\| **3.617 m/s** at T+00:19:08 → **0.059 km**, IMPACT |
| Cascade | 120 fragments, spread 0 → **987 km** rms, **27** new approaches within 25 km |

## 3. The failure case, and why it is the honest part

The brief's hardest requirement was that the crash be a consequence of the
simulated state, not a scripted animation. Three attempts were needed, and the
first two are worth recording because they are the ways this goes wrong.

**Attempt 1 — along-track sweep only.** Bottomed out at **4.556 km** against a
4.830 km baseline. Along-track error slides the spacecraft along its own path
and cannot close a gap between two orbit *tracks*. Nothing was wrong with the
search; the search space was wrong.

**Attempt 2 — along-track × cross-track, ±8 m/s.** Reached **1.949 km** with an
**11.06 m/s** error — and the refinement walked past the edge of its own box,
which is the signature of an optimum the box does not contain. Cross-track
displacement is `(δv_W/n)·sin(n·Δt)`, and the error had been placed at the
mitigation burn epoch, where `n·Δt = 5.89 rad` and `|sin| = 0.39`. Less than
half the available leverage, so the solver was paying for a bad epoch in Δv.

**Attempt 3 — epoch chosen for leverage, 3-D refinement.** Placing the error at
`(k+½)π/n` before TCA and refining in all three RSW axes gives **3.617 m/s** and
a **0.059 km** miss. The magnitude fell by a factor of three and the miss by a
factor of 33, from the same encounter geometry.

Two properties of the result matter more than the numbers:

- **`IMPACT` is a comparison, not a decision.** 0.059 km ≤ 0.200 km contact
  threshold. A test asserts `impact == (minMissKm <= contactThresholdKm)`, so
  the flag cannot drift away from the measurement.
- **The published Δv reproduces the published miss.** `test_reported_miss_is_
  reproducible_from_the_reported_error` re-runs the evaluator on the recorded
  RSW vector and requires it to land within 50 m of the recorded miss. That is
  the test that would catch a solver quietly replaced by a constant.

The search cost 1,126 evaluations, and that count is exported. A hand-picked
number would have no search behind it.

## 4. Defects found and fixed in this phase

| # | Defect | How it surfaced | Fix |
|---|---|---|---|
| 1 | `CascadeResult.summary()` reported "0 new close approaches" while 27 had been found | Build log contradicted itself in one line | Screening is a separate step; the summary no longer reports a count the object does not hold |
| 2 | Ascent clamp lifted the launch pad 5 km off the real site | `test_profile_starts_at_the_pad` at `1e-9` | Endpoints exempt from the clamp; the WGS84 ellipsoid is below the equatorial radius everywhere off the equator |
| 3 | Published margin disagreed with the ratio of the published numbers | Frontend test computed 145.47 against a published 145.31 | `combinedKm` was rounded to 4 dp — two significant figures at 0.03 km. Now 6 dp |
| 4 | Fragments drawn by straight-line extrapolation | Phase 7's "every object must correspond to a calculated state" | Integrated states exported as `fragments.f32`; verified in-browser as exactly +120 rendered points |
| 5 | Trajectory reveal frozen at T+0 | The ascent would never have grown, since the clock lives in a ref | `revealRef` instead of a numeric prop |
| 6 | 40 MB catalogue cache committed | Phase 7 forbids committing caches | Untracked and gitignored; `NOACK_OFFLINE=1` still reads it |
| 7 | Scenario build could hang indefinitely on a slow CDN | A build hung for 9 minutes on 2.3 s of CPU | `NOACK_OFFLINE=1` builds from cache; a live source was never supposed to be a hard dependency |

Two existing tests were updated rather than weakened. The trajectory-radius test
was **split by kind** — an orbital path below 6400 km is a bug, an ascent below
6400 km is the point of it — and the launch case gained four new assertions
including the exact handoff to the canonical state. The kinds list was extended
because the bundle legitimately gained two trajectory kinds.

## 5. Performance

Measured by `experiments/phase7/validate_performance.py`; raw JSON in
`outputs/experiments/phase7_performance.json`. Memory is measured in a separate
pass from every timing, because Phase 1 found `tracemalloc` inflating a
benchmark 16× and changing a conclusion.

| Stage | Measurement |
|---|---|
| Catalogue parse + dedup | 1.39 s → **13,773 objects/s** (31,844 raw records) |
| Propagation | 722,000 states in **0.141 s** → **5,118,741 states/s** |
| Refined TCA (3 h window, 10 s bracket + golden section) | **9.06 ms** |
| Mitigation, 67 candidates each a full re-screen | 3.33 s → **49.7 ms/candidate** |
| Ranking with Pareto front | **1.23 ms** |
| ML dataset build (26,930 rows) | 1.47 s |
| Model fit (13,029 rows) | 2.23 s |
| Conformal calibration (6,819 rows) | 0.37 s |
| ML inference, one object | **29.4 ms** median, 31.2 ms p95 |
| ML inference, batch of 2,000 | 33.1 ms → **60,512 predictions/s** |
| Failure solve, 1,126 evaluations | 15.4 s → **13.7 ms/evaluation** |
| Fragment propagation, 7,320 states | 0.57 s → 12,843 states/s |
| Frontend `DOMContentLoaded` | **278 ms** |
| GPU render cost | **0.189 ms/frame** at 848,548 px, 15 draw calls |
| CPU per-frame state update, 2,002 objects | **0.047 ms** → 23.5 ns/object |
| Peak Python heap, full sample pass | **68.4 MB** |
| Bundle | **9.79 MB** (`states.f32` 8.47 MB, `fragments.f32` 86 KB) |

**One figure that needs explaining rather than quoting.** Single-object
inference costs 29.4 ms while 2,000 objects cost 33.1 ms in total. That is not a
vectorisation win — it is almost entirely fixed overhead in the conformal
difficulty model, a 200-tree random forest with `n_jobs=-1` whose thread pool
dominates a single-row call. The operationally relevant number is the 29.4 ms an
analyst waits for; the 60,512/s is what a batch job gets.

**The GPU number is a render benchmark, not a frame rate.** It drives the
renderer synchronously and blocks on `finish()`, with no vsync and no
compositing, so it measures render cost rather than presented frames. It is
reported that way because a hidden browser pane throttles `requestAnimationFrame`
to about 1 Hz, which makes any rAF-derived figure in this environment
meaningless. The adaptive render-scale governor still measures real frame rate at
runtime and degrades resolution rather than pretending a target is met.

## 6. Integration and failure testing

**67 frontend tests, 319 Python tests.** The Phase 7 additions:

- **41 Python tests** covering the launch profile (including that the site is
  rotated into TEME rather than left in ECEF — the exact defect Phase 1 measured
  at 7,319 km median error in the reference project), the impact solver, the
  cascade, the evaluator-reuse contract, the end-to-end chain, and invariants of
  the shipped bundle.
- **12 adapter tests** covering every way a live source can fail: connection
  refused, HTTP 500, a 404 on one document, valid JSON of the wrong shape, a
  truncated state buffer, a truncated fragment buffer, and a source that accepts
  the connection then goes quiet. All seven end with the local bundle loaded, a
  non-empty reason, and a complete bundle — never a partial one.
- **20 further frontend tests** on the new manifest sections.

Some assertions are deliberately duplicated across the language boundary. The
Python and TypeScript sides must agree on the contract, and a check that exists
on only one side does not prove they do.

**Verified in the browser, not from source.** The fragment cloud was confirmed
by benchmarking rendered point count with the cascade off and on: 4,402 → 4,522,
exactly +120. The fallback was confirmed by pointing `VITE_NOACK_API` at an
unreachable port and reloading: the status bar reads `LOCAL BUNDLE` in amber with
`LIVE SOURCE UNAVAILABLE — SERVING THE FROZEN BUNDLE`, and the scene is fully
functional.

## 7. The Earth

The Phase 7 addendum required a realistic Earth and forbade a generic blue
sphere, a procedural planet, a flat map, or scattered green dots.

Delivered: **NASA Blue Marble Next Generation** topography and bathymetry for the
day side, **Black Marble / VIIRS** city lights for the night side, and a water
mask derived from the day texture for specular glint. All public domain, credited
in `web/public/textures/ATTRIBUTION.md`, 570 KB total.

Lighting is computed against a fixed sun direction in **world** space — an
earlier version dotted a view-space normal against a world-space sun, which made
the terminator rotate with the camera. The terminator is a soft band because
that is what limb twilight looks like from orbit; the atmosphere is a separate
back-face additive shell outside the rotating group.

**The globe is oriented by GMST, and that is correctness rather than decoration.**
Objects live in TEME, which does not rotate with the planet. A fixed globe would
put every object over the wrong ground and make every ground track meaningless.
The manifest carries `gmstRad` from the Phase 1 time-system module and
`earthRotationRateRadS`; the scene applies `gmst0 + rate·t`. No orbital mechanics
is duplicated in the browser.

The procedural version this replaced ran at **2 FPS** — roughly 2.4 billion hash
operations per frame from 24 six-octave 3D noise evaluations per fragment.
Sampling three textures costs a handful of operations.

## 8. Where every number comes from

Applying the brief's final honesty check to the headline figures:

| Number | Source |
|---|---|
| 19,141 objects | CelesTrak GP + SATCAT, after checksum validation and de-duplication |
| 4.830 km miss | `mitigation/evaluate.py`, coarse 10 s bracket + golden-section TCA |
| 14.793 km/s | Same evaluator, relative speed at the refined TCA |
| 0.033 km uncertainty | Phase 2 gradient boosting + Phase 3 normalised split conformal at 90%, quadrature sum of two objects |
| 145.4× margin | 4.8295 / 0.033211, both published to sufficient precision to reproduce it |
| 20 m/s → 37.904 km | Phase 5 optimiser, target constraint 3× baseline or 15 km, secondary screening as a hard constraint |
| 3.617 m/s | Solved over 1,126 evaluations of the Phase 5 evaluator; sweep + 4 refinement passes in RSW |
| 0.059 km | Same evaluator, on the solved deviation; reproducible from the published Δv |
| 120 fragments, 987 km | `simulation/scenarios.py` sampling (σ = 80 m/s, labelled a scenario assumption) + two-body/J2 integration |
| 27 approaches | cKDTree screening of the fragment cloud against the catalogue at 25 km |
| Every performance figure | `experiments/phase7/validate_performance.py`, best-of-n, memory measured separately |

**Nothing in this table is estimated, and nothing is extrapolated.**

## 9. What this system still does not do

Stated plainly, because the brief asked for a final honesty pass and because
every one of these is a real limitation rather than a hedge.

1. **No collision probability.** Public element sets carry no covariance. Pc
   would be fabricated, so it is not computed anywhere and a test greps the
   shipped manifest to keep it that way.
2. **The uncertainty model is not position error.** It predicts TLE-to-TLE
   propagation consistency, which is a proxy. It is calibrated and its coverage
   is measured, but it is not a covariance and must not be read as one.
3. **The launch is not a trajectory model.** No thrust, no staging, no drag. It
   is labelled `KINEMATIC` in the panel, the manifest, the schema and the tests.
4. **The fragmentation model is not the NASA standard breakup model.** An
   isotropic Gaussian with a stated σ. It makes no claim about real fragment
   yield or size distribution.
5. **The demonstration satellite is not a real spacecraft**, and the scenario is
   not a real conjunction. The threat object and its elements are real.
6. **No spacecraft commanding of any kind.** No telemetry uplink, no command
   packets, no ground-station control. Mitigation is analysis and
   decision-support, and the delta-v figures are planning figures.
7. **The scenario is a frozen bundle at a fixed epoch.** A live source is
   supported and preferred when configured, but it is never required, and the
   HUD always says which one is in use.
8. **The CW deviation model is linear** and valid for small separations over
   part of an orbit. Phase 5 validated it against RK4 to better than 0.6% over
   the window used here; it is not a general-purpose propagator.

## 10. Reproducing this

```bash
python -m pytest -q                                    # 319 tests
python experiments/phase6/build_scenario.py            # rebuild the bundle
python experiments/phase7/validate_performance.py      # performance figures
```

```bash
cd web && npm install && npm test && npm run dev
```

`NOACK_OFFLINE=1` builds from `outputs/catalog_cache` without touching the
network. `web/.env.example` documents the two optional frontend variables; both
are compiled into the browser bundle, so neither may ever hold a credential, and
nothing in this project needs one.

---

## Phase gate

| Requirement | Status |
|---|---|
| Do not rebuild what exists | 31 of 33 modules unchanged, 2 extended, 0 replaced, 0 lines deleted |
| Single coherent system, phases connected | End-to-end chain tested at every join |
| Launch scenario | Kinematic, labelled, exact handoff to SGP4 |
| Velocity-error scenario | Solved over 1,126 evaluations, not chosen |
| Collision simulation | Consequence of the solved state; `IMPACT` is a threshold comparison |
| Kessler cascade | 120 integrated fragments, re-screened, 27 approaches found |
| Mitigation / ADR visualisation | Phase 5 ranking, Pareto front, rejections with reasons |
| API adapter with fallback | 12 tests over 7 failure modes; verified live |
| No secrets committed | Nothing needs one; `.env.example` documents the pattern; `.env*` gitignored |
| No caches or junk committed | 40 MB catalogue cache untracked and ignored |
| Integration tests | 41 Python + 32 frontend added |
| Performance validated | Every stage measured, memory in a separate pass |
| Realistic Earth | NASA imagery, GMST-oriented, terminator, city lights, atmosphere |
| Every object a calculated state | Fragments now integrated; verified as +120 rendered points |
| Documentation | Integration map, final architecture, demo script, this report |
| Honesty pass | §8 traces every headline number; §9 states every limitation |
