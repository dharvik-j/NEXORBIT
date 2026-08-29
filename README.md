# NOACK

**Space situational awareness, orbital intelligence, collision-risk analysis and
mitigation decision-support.**

Real catalogue data from CelesTrak, SGP4 propagation, calibrated machine-learned
uncertainty, conjunction screening, manoeuvre optimisation with mandatory
secondary-risk screening, active debris removal, and a 3D orbital command
center — built so that every number on screen traces back to a computation or a
source field.

---

## Quick start (Windows)

```bash
run.cmd
```

Double-click **`run.cmd`** in this folder, or run the command above. It opens
**http://localhost:5180**. Press Ctrl+C in the window to stop.

There are **two modes**, sharing one engine and one loaded bundle:

| | Route | For |
|---|---|---|
| **Engineering Mode** | `http://localhost:5180/#/` | Every panel, every number, free exploration |
| **Mission Demo** | `http://localhost:5180/#/demo` | A guided 14-beat cinematic walkthrough |

The `▶ MISSION DEMO` button at the top of the Engineering Mode opens the demo;
`← Exit demo` comes back. Neither re-fetches the bundle.

The scenario bundle is committed, so nothing else is needed. No network at
runtime, no API key, no configuration.

---

## 1. What this does

Given a real catalogue of orbiting objects, NOACK answers four questions and
shows its working for each:

1. **Where is everything?** — SGP4 propagation of real element sets in TEME.
2. **How much should I distrust that?** — a calibrated 90% interval from a
   learned model, with an explanation of what drove it.
3. **What is about to go wrong?** — conjunction screening and refined
   time-of-closest-approach.
4. **What can be done about it?** — collision-avoidance manoeuvres with
   secondary-risk screening as a hard constraint, and debris-removal
   prioritisation with transfer costs.

It then demonstrates all four in a single continuous scenario: a launch, an
orbit, a solved velocity error, a resulting collision, and the debris cascade
that follows.

## 2. Architecture

```
   ┌──────────────────────────────────────────────────────────────┐
   │  SOURCES   CelesTrak GP (OMM) · CelesTrak SATCAT · TLE file  │
   │            public, unauthenticated, cached on disk           │
   └───────────────────────────┬──────────────────────────────────┘
                               ▼
   ┌──────────────────────────────────────────────────────────────┐
   │  DATA         checksums · de-duplication · freshness bands    │
   │  src/noack/data/            provenance stamped on every object│
   └───────────────────────────┬──────────────────────────────────┘
                               ▼
   ┌──────────────────────────────────────────────────────────────┐
   │  ORBITAL ENGINE  (canonical, authoritative)                   │
   │  src/noack/orbital/   SGP4 · TEME⇄ECEF⇄geodetic · GMST        │
   │                       every position anywhere comes from here │
   └───────┬──────────────────────────────────────┬───────────────┘
           │                                      │
           ▼                                      ▼
   ┌───────────────────────┐        ┌─────────────────────────────┐
   │  ML INTELLIGENCE      │        │  SCREENING                  │
   │  src/noack/ml/        │        │  src/noack/conjunction/     │
   │  · uncertainty        │        │  · shell filter             │
   │  · conformal calib.   │        │  · orbit-path filter        │
   │  · explainability     │        │  · golden-section TCA       │
   │  · anomaly detection  │        │  src/noack/threat/ ranking  │
   │  NEVER moves an orbit │        └─────────────┬───────────────┘
   └───────┬───────────────┘                      ▼
           │                        ┌─────────────────────────────┐
           │                        │  MITIGATION + ADR           │
           │                        │  src/noack/mitigation/      │
           │                        │  · CW dynamics, Δv, fuel    │
           │                        │  · secondary screening      │
           │                        │  · Pareto ranking           │
           │                        │  · debris removal plans     │
           │                        └─────────────┬───────────────┘
           └────────────────┬─────────────────────┘
                            ▼
   ┌──────────────────────────────────────────────────────────────┐
   │  SCENARIO EXPORT   src/noack/export/                          │
   │  launch profile · solved failure · fragment cascade           │
   │  → 6 JSON documents + states.f32 + fragments.f32              │
   └───────────────────────────┬──────────────────────────────────┘
                               ▼  HTTP (local bundle, or a live prefix)
   ┌──────────────────────────────────────────────────────────────┐
   │  3D COMMAND CENTER   web/                                     │
   │  React · TypeScript · three.js · React Three Fiber · Vite     │
   │  interpolates between engine samples for DISPLAY ONLY         │
   │  never propagates · never converts a frame                    │
   └──────────────────────────────────────────────────────────────┘
```

`docs/final_architecture.md` gives the full version, including which test
enforces each boundary.

## 3. Tech stack

| Layer | Stack |
|---|---|
| Engine | Python 3.11, NumPy, `sgp4` 2.27 (Vallado reference port), SciPy (cKDTree) |
| ML | scikit-learn — gradient boosting, random forest, quantile regression, isolation forest |
| Tests | pytest (330), vitest (77) |
| Frontend | React 18, TypeScript 5.6, three.js 0.169, React Three Fiber 8, Drei, Vite 5 |
| Figures | Plotly + Kaleido |

## 4. What the ML does — and what it is not allowed to do

**Physics determines every orbital state. The ML never moves an object.**

The model predicts *how much to distrust a propagated position*, which is a
different question from *where the object is*. It is trained on TLE-to-TLE
propagation residuals: propagate an element set forward, compare against the
next published set for the same object, and learn the size of the disagreement
from the elements and the interval alone.

| Capability | Where |
|---|---|
| Feature engineering (frozen vector, no future information) | `ml/features.py` |
| Residual dataset from real element sets | `ml/dataset.py` |
| Population-grouped splits + leakage checks | `ml/splits.py` |
| Gradient boosting, RF, quantile, and two baselines | `ml/models.py` |
| Split-conformal calibration with finite-sample correction | `ml/calibration.py` |
| Permutation importance, partial dependence, local attribution | `ml/evaluation.py`, `ml/explain.py` |
| Anomaly detection | `ml/anomaly.py` |

**The model ladder ships with the result.** Open *Predicted uncertainty →
Against a physics-only baseline* in the app:

| Model | MAE (dex) | R² | Typical error |
|---|---|---|---|
| constant (train median) | 0.7663 | −0.013 | 4.34× |
| **physics power law** | 0.7612 | 0.069 | 4.77× |
| **gradient boosting** | **0.3591** | **0.742** | **1.85×** |

The learned model reduces mean absolute error by **52.8%** against a
two-parameter physics-only power law (`error ∝ dt^0.771`). If it ever stops
beating that baseline, the honest response is to drop the model — and a test
asserts the comparison rather than the conclusion.

**Calibration is checked on held-out data.** Empirical coverage on the test fold
— neither fitted nor calibrated on — is **90.5%** against a 90% nominal:
*calibrated*.

The chain the UI makes explicit is:

```
physics state → ML prediction → calibrated interval → margin → decision
```

## 5. What the orbital physics does

SGP4 is the only propagator for catalogued objects, and any before/after
comparison runs both sides through it, so a difference measures the manoeuvre
rather than a change of engine. A test pins the null manoeuvre to reproduce the
baseline to one part in 10¹².

One exception, named in the manifest: **collision fragments have no element
set**, so SGP4 — a mean-element theory — cannot represent them. They are
integrated with two-body + J2, never applied to a catalogue object.

Frames, GMST and Julian dates are Phase 1 modules. The globe in the browser is
rotated by `gmst₀ + rate·t` from the manifest, because the objects live in TEME
which does not rotate with the planet; a fixed globe would put every object over
the wrong ground.

## 6. Collision detection

Two-stage broad phase, then refinement:

1. **Shell filter** — apogee/perigee bands. On the real 19,141-object catalogue
   this alone rejects only ~53%, because most LEO objects share an altitude band.
2. **Orbit-path filter** — mutual-node geometry. A *necessary* condition for an
   encounter, with no false negatives for two-body motion.
3. **TCA refinement** — coarse bracket then golden-section search.

For the flagship pair the refined result is **4.830 km at 14.793 km/s**. At that
relative speed the two objects are inside 50 km for under seven seconds, which
is why the TCA is refined rather than read off a sampled grid.

**There is no collision probability anywhere, deliberately.** Pc requires
covariance; public element sets carry none, so any Pc here would be fabricated.
A test searches the shipped manifest for the concept so it cannot reappear under
a different field name.

## 7. Avoidance and ADR

**Collision avoidance** (`mitigation/`) evaluates a grid of candidate burns
using Clohessy–Wiltshire dynamics validated against RK4. For each: Δv,
propellant, burn duration, timing, post-manoeuvre miss, and **secondary
screening against neighbouring objects as a hard constraint** — a manoeuvre that
creates a worse approach than it solves is rejected with a stated reason.

Mitigation must *reach* a safe separation, not merely improve on it. The target
is 3× the baseline miss or 15 km, whichever is larger. Selected for the flagship
scenario: along-track posigrade **20 m/s, 4.830 → 37.904 km**, 2.40 kg
propellant, no secondary hazard.

**Active debris removal** (`mitigation/adr.py`) ranks debris for removal on a
transparent weighted sum — altitude congestion, remaining lifetime, mass proxy
(radar cross-section where SATCAT has it), screening exposure, and removal cost.
Every component is displayed, and the score is reproducible from them; a test
recomputes it. Transfer cost is a single retrograde impulse at apogee from the
vis-viva equation. It is **not a mission design**: no rendezvous, capture,
attitude control or servicer mass budget is modelled, and the panel says so.

## 8. The 3D simulation

Earth is **NASA public-domain imagery** — Blue Marble Next Generation for the
day side, Black Marble / VIIRS city lights for the night side, and a derived
water mask for specular glint. Attribution in
`web/public/textures/ATTRIBUTION.md`. Lighting is computed against a fixed sun
direction in world space, giving a real terminator; the atmosphere is a
back-face additive shell. Camera stays in the orbital view.

The scenario, in order:

1. **Launch** from Kourou — a *kinematic* ascent profile, labelled as such.
2. **Insertion** — the profile ends exactly on the SGP4 state, to within 10 mm.
3. **Nominal orbit** — green, the canonical prediction. Toggleable, so the gold
   satellite can be left visually dominant.
4. **Controlled error** — 0.35 m/s along-track, applied through the Phase 5 CW
   machinery.
5. **Divergence** — reported as a *number*, because tens of kilometres is under
   0.006 Earth radii and genuinely sub-pixel. Nothing is scaled up for effect.
6. **Failure case** — a velocity error **solved**, not chosen (see below).
7. **Collision** — flagged only because the solved miss reaches the contact
   threshold.
8. **Cascade** — 120 integrated fragments, re-screened against the catalogue.

**The crash is a consequence of the state.** The question is inverted: given a
real conjunction, *what velocity error would cause it?* The answer comes from a
sweep of the RSW error space with four refinement passes — **1,126 evaluations**
of the same evaluator the mitigation ranking uses. Result: **3.617 m/s** RSW
`[+0.625, −2.188, −2.813]` driving the miss from 4.830 km to **0.059 km**. The
`IMPACT` label appears only because 0.059 ≤ the 0.200 km contact threshold; had
the search bottomed out above it, the panel would read `NEAR MISS`. A test
re-runs the evaluator on the published Δv and requires it to reproduce the
published miss.

Not every velocity error causes a collision, and the system does not claim
otherwise — an along-track-only search on this same encounter bottoms out at
4.556 km and produces no impact at all.

## 9. Real data vs synthetic

| | |
|---|---|
| **REAL** | 2,001 catalogued objects with real elements, epochs, owners, provenance and freshness. The threat object **29750 FENGYUN 1C DEB**. All ADR targets. |
| **SYNTHETIC** | One demonstration satellite (`NOACK-DEMO-1`, NORAD 99001), the launch profile, the deliberate velocity errors, the collision, and all 120 fragments. |

Synthetic objects carry `simulated: true` through the schema, the object panel
and the tests. A test asserts that **exactly one** catalogue object is
synthetic. **No collision described here occurred in space.**

## 10. Dataset sources

| Source | Use | Terms |
|---|---|---|
| [CelesTrak GP](https://celestrak.org/NORAD/elements/) (OMM/JSON) | Element sets | Public, unauthenticated |
| [CelesTrak SATCAT](https://celestrak.org/satcat/) | Object type, owner, RCS, launch date | Public, unauthenticated |
| Local TLE file | Phase 2/3 residual dataset (26,930 rows) | Derived from the above |
| NASA Blue Marble NG / Black Marble | Earth imagery | Public domain |

Responses are cached in `outputs/catalog_cache/` (gitignored — regenerable).

## 11. API configuration

**No API key is required for anything.** Every source is public and
unauthenticated, and the core demonstration runs entirely from the committed
bundle.

`web/.env.example` documents two *optional* variables for pointing the app at a
live API instead of the frozen bundle:

```bash
# VITE_NOACK_API=http://localhost:8000/data
# VITE_NOACK_API_TIMEOUT_MS=4000
```

Both are `VITE_*`, which means they are **compiled into the browser bundle and
readable by anyone who loads the page** — so neither may ever hold a credential.
If a deployment needs an authenticated upstream, put the credential in a server
in front of this app and point `VITE_NOACK_API` at that server.

Failure is handled, not hidden: unset, unreachable, slow, or returning something
that fails validation, the frozen bundle loads and the status bar shows
`LOCAL BUNDLE` in amber with the reason. Twelve tests cover seven distinct
failure modes.

## 12. Installation

Already installed on this machine. From scratch:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\pip install -e ".[dev]"
```

```bash
cd web && npm install
```

Requires Python 3.11+ and Node.js LTS. The package installs in **editable**
mode, which bakes in an absolute path — if you move the folder, rerun the `pip
install -e` line.

## 13. Running it

| Command | What it does |
|---|---|
| `run.cmd` | Start the command center at **http://localhost:5180** |
| `rebuild-scenario.cmd offline` | Rebuild the bundle from the local cache (~45 s) |
| `rebuild-scenario.cmd` | Same, but fetch a fresh catalogue from CelesTrak |
| `run-tests.cmd` | Both test suites (~3 min) |

The launchers locate Python and Node themselves and print exactly what to do if
they cannot find them. Without them:

```bash
python experiments/phase6/build_scenario.py
```

```bash
cd web && npm run dev
```

## 14. Testing

```bash
run-tests.cmd
```

**330 Python + 77 frontend = 407 tests.**

| Suite | Covers |
|---|---|
| `test_data.py` (20) | Parsing, checksums, de-duplication, provenance, freshness |
| `test_orbital.py` (22) | Time systems, frames, SGP4, regimes |
| `test_ml.py` (48) | Features, splits, leakage, models, physics-boundary |
| `test_phase3.py` (35) | Conformal coverage, XAI, robustness |
| `test_phase4.py` (76) | Screening, TCA, events, pipeline |
| `test_phase5.py` (77) | CW dynamics, Δv, secondary risk, ADR, Monte Carlo |
| `test_phase7.py` (52) | Launch, failure solver, cascade, ADR, ladder, end-to-end |
| `scenario.test.ts` (65) | Bundle schema, trajectories, interpolation, filters |
| `loader.test.ts` (12) | API adapter and every fallback path |

The frontend suite reads the **real exported bundle**, so a backend change that
breaks the contract fails there rather than in the browser. Some assertions are
duplicated across the language boundary on purpose.

## 15. Reproducibility

Every result is seeded (`SEED = 20260829`) and the scenario epoch is fixed at
`2026-08-29T00:00:00Z`, so the bundle rebuilds identically from the same
catalogue snapshot.

```bash
rebuild-scenario.cmd offline
```

```bash
python experiments/phase7/validate_performance.py
```

Performance figures land in `outputs/experiments/phase7_performance.json`. Each
phase's numbers come from its own runnable script under `experiments/`.

Two figures drift legitimately between rebuilds: `generatedUtc`, and per-object
`ageDays`/`freshness`, which are computed against wall-clock time.

## 16. Demo scenario — what to click

### The guided version

Open **http://localhost:5180/#/demo** and press **START MISSION**. Fourteen
beats run themselves, with `Play / Pause / Step / Back / Restart` throughout and
a *"How was this calculated?"* panel on every beat:

```
OBSERVE → ML ANALYSIS → LAUNCH → CRUISE → CONTROLLED ERROR → DIVERGENCE
→ CONJUNCTION → COLLISION → CASCADE → REWIND → CORRECTED ANALYSIS
→ MITIGATION → SAFE TRAJECTORY → MISSION COMPLETE
```

The ML beat animates the ten-stage pipeline and shows the **actual 18-element
feature vector** fed to the model, then its real output and calibrated interval.
Every beat is badged `REAL CATALOGUE DATA` or `SYNTHETIC`. Rewind resets the
clock only — nothing is recomputed, because nothing can be: the scenario was
solved once, offline.

### The manual version

Full script with talking points: `docs/final_demo.md`. In Engineering Mode:

1. **Open** http://localhost:5180. Click any object — note the real epoch, data
   age and freshness. Exactly one object is labelled `SIMULATED`.
2. **Press Play.** The pale blue ascent grows from Kourou. Say it is kinematic.
3. **Timeline → Conjunction detected.** 4.830 km at 14.793 km/s against a real
   FENGYUN 1C fragment.
4. **Left rail → Predicted uncertainty.** Expand *Against a physics-only
   baseline* for the ladder and the test-fold coverage. Read the caveat aloud.
5. **Right rail → Mitigation.** 20 m/s → 37.904 km. Open *rejected* to show the
   reasons are real. Press **Apply mitigation**.
6. **Trajectories → Failure case.** The solved 3.617 m/s error and the 0.059 km
   impact. This is the part that matters.
7. **Trajectories → Cascade.** Let the clock run past impact: 120 fragments,
   27 new close approaches. Open *Assumptions*.
8. **Right rail → Debris removal.** A ranked target, its Δv, and the weights
   behind the score.
9. **Reset** to replay.

## 17. Known scientific limitations

Stated plainly. Each is real, not a hedge.

1. **No collision probability.** Public element sets carry no covariance.
2. **The uncertainty model predicts propagation consistency, not position
   error.** It is a calibrated proxy, and it is not a covariance.
3. **The launch is not a trajectory model.** No thrust, staging or drag.
4. **The fragmentation model is not the NASA standard breakup model.** An
   isotropic Gaussian with a stated σ; no claim about fragment yield or size
   distribution.
5. **The demonstration satellite is not a real spacecraft** and the scenario is
   not a real conjunction.
6. **No spacecraft commanding of any kind.** No telemetry uplink, no command
   packets, no ground-station control. Δv figures are planning figures.
7. **The scenario is a frozen bundle at a fixed epoch.** A live source is
   supported but never required.
8. **The CW deviation model is linear**, valid for small separations over part
   of an orbit — validated against RK4 to better than 0.6% over this window.
9. **ADR transfer costs are single-impulse estimates**, not mission designs.
10. **Screening exposure is a broad-phase pair count**, a necessary condition
    for an encounter rather than a confirmed conjunction.

## 18. Repository layout

```
src/noack/          the engine (data, orbital, ml, conjunction, mitigation,
                    threat, simulation, export)
tests/              407 tests
experiments/        the runnable studies behind every number
docs/               33 documents — start with final_architecture.md
outputs/            figures, experiment results, models
web/                the 3D command center
run.cmd  rebuild-scenario.cmd  run-tests.cmd
```

| Document | What it is |
|---|---|
| `docs/final_architecture.md` | Layer responsibilities and the test enforcing each boundary |
| `docs/final_demo.md` | Seven-minute demonstration script |
| `docs/phase7_integration_map.md` | What was reused, extended and built, with reasons |
| `docs/phase7_report.md` | Results, defects found, performance, honesty pass |
| `docs/claims_verification.md` | Every claim about the reference project, checked |
| `docs/model_limitations.md` | What the uncertainty model does and does not mean |

## Attribution

Earth imagery is NASA public domain — Blue Marble Next Generation and Black
Marble / VIIRS. Sources and terms in `web/public/textures/ATTRIBUTION.md`.
Orbital data from CelesTrak.
