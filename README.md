# NOACK

Space situational awareness, orbital intelligence, collision-risk analysis and
mitigation decision-support.

Real catalogue data from CelesTrak, SGP4 propagation, calibrated uncertainty,
conjunction screening, manoeuvre optimisation with mandatory secondary-risk
screening, and a 3D command center — all of it built so that every number on
screen traces back to a computation or a source field.

---

## Run it

Double-click **`run.cmd`**, or from a terminal in this folder:

```bash
run.cmd
```

It installs the frontend dependencies the first time, starts the server, and
opens **http://localhost:5180**. Press Ctrl+C in the window to stop it.

The scenario bundle is committed, so this is all that is needed. Nothing here
touches the network at runtime, and nothing needs a credential.

### The other two scripts

```bash
rebuild-scenario.cmd offline
```

Reruns the whole backend and rewrites the scenario bundle: catalogue ingestion,
SGP4 sampling, the uncertainty model, conjunction screening, the mitigation
search, the solved failure case, and the fragment cascade. About 45 seconds.
Drop `offline` to fetch a fresh catalogue from CelesTrak instead of using the
local cache — that takes a few minutes and needs the network.

```bash
run-tests.cmd
```

319 Python tests and 67 frontend tests. About three minutes. The frontend tests
read the real exported bundle, so a backend change that breaks the contract
fails there rather than in the browser.

### If a script cannot find your tools

`rebuild-scenario.cmd` looks for a Python that can import the project, and
`run.cmd` looks for Node.js. Both print what to do if they come up empty. The
usual cause is that the folder was moved: the package is installed in *editable*
mode, which bakes in an absolute path, and the fix is one command:

```bash
python -m pip install -e ".[dev]"
```

---

## What you are looking at

| | |
|---|---|
| Objects on screen | **2,001 real catalogued objects** + 1 simulated, from a catalogue of 19,141 |
| Source | CelesTrak GP (OMM) + SATCAT — public, unauthenticated |
| Propagator | SGP4 (sgp4 2.27, Vallado reference port), TEME frame |
| Demonstration satellite | `NOACK-DEMO-1` — **simulated**, and labelled so everywhere |
| Threat | **29750 FENGYUN 1C DEB** — real catalogue data, real elements, real provenance |
| Conjunction | 4.830 km at T+01:35:48, 14.793 km/s relative |
| Calibrated uncertainty | 0.033 km combined, 90% conformal — margin 145.4× |
| Mitigation | along-track posigrade 20 m/s, 4.830 → 37.904 km, 2.40 kg |
| Solved failure | 3.617 m/s RSW error → 0.059 km — an **impact**, and solved rather than chosen |
| Cascade | 120 integrated fragments, 27 new close approaches within 25 km |

`docs/final_demo.md` is a seven-minute walkthrough of the above, including which
claims to avoid making.

---

## Four things worth knowing before you trust it

**There is no collision probability anywhere, deliberately.** Pc needs
covariance, and public element sets carry none — so any Pc here would be
fabricated. The system reports miss distance, relative speed, and a calibrated
propagation-consistency interval, and says in the manifest that the interval is
not a covariance. A test searches the shipped manifest to keep it that way.

**The crash is a consequence of the state, not an animation.** The velocity
error that causes it was *solved* — a sweep over the RSW error space with four
refinement passes, 1,126 evaluations of the same evaluator the mitigation
ranking uses. The `IMPACT` label appears only because 0.059 km ≤ the 0.200 km
contact threshold; had the search bottomed out above it, the panel would read
`NEAR MISS`.

**The launch is not a trajectory model.** No thrust, no staging, no drag. It is
a kinematic profile between two real endpoints — a real launch site rotated into
TEME, and the exact SGP4 insertion state — and it is labelled `KINEMATIC` in the
panel, the manifest, the schema and the tests.

**The frontend never propagates anything.** Every position came from the Python
engine at an explicit epoch. The browser interpolates between samples for
display and nothing else.

`docs/phase7_report.md` §9 lists every remaining limitation.

---

## Layout

```
src/noack/          the engine
  data/             TLE/OMM ingestion, checksums, dedup, freshness
  orbital/          time systems, frames, SGP4, regime classification
  ml/               features, splits, models, conformal calibration, XAI
  conjunction/      screening and TCA refinement
  mitigation/       CW dynamics, manoeuvres, evaluation, optimisation, ADR
  simulation/       fragmentation with labelled assumptions
  export/           scenario bundle, launch profile, failure solver
tests/              319 tests
experiments/        the runnable studies behind each phase's numbers
docs/               33 documents — start with final_architecture.md
outputs/            figures, experiment results, models
web/                the command center (React, three.js, Vite)
```

## Documentation

| Document | What it is |
|---|---|
| `docs/final_architecture.md` | Layer responsibilities, prohibitions, and which test enforces each |
| `docs/final_demo.md` | Seven-minute demonstration script |
| `docs/phase7_integration_map.md` | What was reused, extended, and built, with reasons |
| `docs/phase7_report.md` | Results, defects found, performance, honesty pass |
| `docs/claims_verification.md` | Every claim about the reference project, checked |
| `docs/model_limitations.md` | What the uncertainty model does and does not mean |

## Manual commands

If you would rather not use the launchers:

```bash
python -m pytest
```

```bash
python experiments/phase6/build_scenario.py
```

```bash
python experiments/phase7/validate_performance.py
```

```bash
cd web && npm install && npm run dev
```

`NOACK_OFFLINE=1` makes the backend build from `outputs/catalog_cache` without
touching the network.

## Configuration

Nothing in this project needs a secret, because every data source is public and
unauthenticated. `web/.env.example` documents two optional frontend variables
for pointing the app at a live API instead of the frozen bundle. Both are
`VITE_*`, which means they are compiled into the browser bundle and readable by
anyone who loads the page — so neither may ever hold a credential.

If the live source is unset, unreachable, slow, or returns something that fails
validation, the frozen bundle loads and the status bar says so in amber.

## Attribution

Earth imagery is NASA public domain — Blue Marble Next Generation and Black
Marble / VIIRS. Sources and terms in `web/public/textures/ATTRIBUTION.md`.
