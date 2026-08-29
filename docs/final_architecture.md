# NOACK — FINAL ARCHITECTURE

The system as it stands after Phase 7. This is the reference document: what each
layer is responsible for, what it is forbidden from doing, and where the
boundaries are enforced by tests rather than by convention.

---

## 1. Shape

```
┌─────────────────────────────────────────────────────────────────────┐
│  SOURCES                                                            │
│  CelesTrak GP (OMM, JSON) · CelesTrak SATCAT · local TLE file       │
│  Public, unauthenticated, cached on disk. No paid API anywhere.     │
└───────────────────────────────┬─────────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│  DATA LAYER          src/noack/data/                                │
│  tle.py        line parsing, checksum validation, epoch decoding    │
│  providers.py  fetch + cache + provenance stamping                  │
│  catalog.py    SpaceObject, SATCAT join, dedup, freshness banding   │
│  FORBIDDEN: inventing a field the source did not supply.            │
└───────────────────────────────┬─────────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│  ORBITAL LAYER       src/noack/orbital/                             │
│  timescales.py Julian date, GMST                                    │
│  frames.py     TEME ⇄ ECEF ⇄ geodetic, with the transport term      │
│  propagation.py SGP4 (sgp4 2.27, Vallado reference port)            │
│  regimes.py    LEO/MEO/GEO/HEO from mean motion + eccentricity      │
│  THE CANONICAL ENGINE. Every position anywhere in the system that   │
│  belongs to a catalogued object came from here.                     │
└──────────┬──────────────────────────────────────┬───────────────────┘
           ▼                                      ▼
┌────────────────────────────────┐  ┌─────────────────────────────────┐
│  INTELLIGENCE  src/noack/ml/   │  │  SCREENING  src/noack/          │
│  features.py  frozen vector    │  │  conjunction/screening.py       │
│  dataset.py   residual pairs   │  │    shell filter → node filter   │
│  splits.py    grouped/temporal │  │    → cKDTree spatio-temporal    │
│  models.py    GB / RF / QR     │  │  conjunction/tca.py             │
│  calibration.py split conformal│  │    bracket → golden section     │
│  evaluation.py metrics, perm.  │  │  threat/ranking.py              │
│  explain.py   PD, local attrib │  │  FORBIDDEN: collision           │
│  anomaly.py   isolation forest │  │  probability. No covariance     │
│  FORBIDDEN: importing sgp4 in  │  │  exists in a public element set.│
│  models/evaluation/splits.     │  └───────────────┬─────────────────┘
└────────────────┬───────────────┘                  ▼
                 │                  ┌─────────────────────────────────┐
                 │                  │  MITIGATION  src/noack/         │
                 │                  │  mitigation/dynamics.py  CW+RK4 │
                 │                  │  mitigation/maneuver.py  Δv,fuel│
                 │                  │  mitigation/evaluate.py         │
                 │                  │    baseline · evaluate ·        │
                 │                  │    refined_miss                 │
                 │                  │    SECONDARY SCREENING IS A     │
                 │                  │    HARD CONSTRAINT              │
                 │                  │  mitigation/optimize.py  Pareto │
                 │                  │  mitigation/adr.py       deorbit│
                 │                  │  mitigation/montecarlo.py       │
                 │                  └───────────────┬─────────────────┘
                 └──────────────┬───────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│  SCENARIO / EXPORT   src/noack/export/                              │
│  scenario.py  state sampling, records, ScenarioBundle.write         │
│  launch.py    kinematic ascent (NOT a trajectory model)             │
│  failure.py   solved velocity error · fragment cloud · re-screening │
│  simulation/scenarios.py  fragmentation, assumptions labelled       │
│  Emits: manifest.json objects.json trajectories.json events.json    │
│         mitigation.json timeline.json states.f32 fragments.f32      │
└───────────────────────────────┬─────────────────────────────────────┘
                                ▼  HTTP (local bundle, or a live prefix)
┌─────────────────────────────────────────────────────────────────────┐
│  PRESENTATION        web/src/                                       │
│  data/loader.ts    adapter · validation · fallback                  │
│  data/types.ts     the schema, mirroring the Python exporter        │
│  sim/interpolate.ts DISPLAY INTERPOLATION ONLY                      │
│  scene/Earth.tsx   NASA imagery, GMST-oriented globe                │
│  scene/Objects.tsx one THREE.Points, instanced                      │
│  scene/Trajectories.tsx paths, markers, fragment cloud              │
│  scene/Scene.tsx   composition, camera, FPS governor                │
│  ui/Panels.tsx     HUD                                              │
│  FORBIDDEN: propagating an orbit, converting a frame, inventing a   │
│  coordinate.                                                        │
└─────────────────────────────────────────────────────────────────────┘
```

## 2. The four rules the architecture exists to enforce

**One engine.** SGP4 is the only propagator for catalogued objects, and any
before/after comparison must run both sides through it. The single exception is
the fragment cloud, which has no element set for SGP4 to consume; it uses
two-body + J2, is never applied to a catalogue object, and the manifest names
the propagator it used.

**Nothing is fabricated.** Every displayed number traces to a computation or a
source field. Where an input is a choice rather than a measurement it is carried
as a labelled `SCENARIO_ASSUMPTION` with a rationale, and shown as one in the
HUD.

**No collision probability.** Pc requires covariance; public element sets carry
none. The system reports miss distance, relative speed, and a calibrated
propagation-consistency interval, and states in the manifest that these are not
a covariance. A test greps the shipped manifest for the concept.

**Simulated is always labelled.** One object in the catalogue is synthetic. It
carries `simulated: true` through the schema, the object panel, and the tests;
the threat it approaches is real catalogue data and is labelled as such.

## 3. Data contract

`manifest.json` is the schema root. Beyond the Phase 6 fields it now carries:

| Field | Meaning |
|---|---|
| `gmstRad`, `earthRotationRateRadS` | Globe orientation against TEME |
| `launch` | Ascent metadata; `kinematic: true` and a note refusing the word *model* |
| `intelligence` | Calibrated interval for both objects, margin, global + local attribution, caveat |
| `failure` | The SOLVED RSW error, its epoch, the miss it produces, the contact threshold, the evaluation count |
| `cascadeResult` | Fragment count, cloud spread series, screened approaches, propagator name, buffer layout |
| `cascade` | Fragmentation inputs and their assumption labels (Phase 5) |

Binary sidecars: `states.f32` is `[object][epoch][xyz]` float32 TEME km;
`fragments.f32` is `[fragment][epoch][xyz]` in the same units. Both shapes are
declared in the manifest and validated by the loader before anything renders —
a truncated buffer would otherwise draw objects at the origin, inside the Earth,
which looks like a physics bug rather than a transport failure.

## 4. Configuration

No secret is read anywhere in this system, and none is needed: every data source
is public and unauthenticated.

`web/.env.example` documents the two optional frontend variables. Both are
`VITE_*`, which means they are compiled into the browser bundle and readable by
anyone who loads the page — so neither may ever hold a credential. If a
deployment needs an authenticated upstream, the credential belongs in a server
placed in front of this app, and `VITE_NOACK_API` points at that server.

## 5. Failure behaviour

| Failure | Behaviour |
|---|---|
| Live API unset | Local bundle loads. HUD reads `LOCAL BUNDLE`. |
| Live API unreachable, slow, or 5xx | Aborts at the configured timeout, local bundle loads, HUD shows the reason. |
| Live API returns malformed data | Validation throws before render, local bundle loads, HUD shows the reason. |
| Local bundle missing | Boot screen with the command to rebuild it. This is the only unrecoverable case, and it is a build error, not a runtime one. |
| CelesTrak unreachable at build time | Provider serves from `outputs/catalog_cache`, provenance records `from_cache`. |
| Frame rate below 30 | Render scale steps down; measured rate is reported, never asserted. |

## 6. Where the boundaries are tested

| Boundary | Test |
|---|---|
| Frontend never propagates | `web/src/__tests__` reads the real bundle; positions come only from it |
| ML layer never imports a propagator | `tests/test_ml.py` physics-boundary test on `models`/`evaluation`/`splits` |
| One engine before and after a manoeuvre | `test_the_null_manoeuvre_reproduces_the_baseline_exactly` |
| Solver and ranking measure the same thing | `test_refined_miss_matches_what_evaluate_reports` |
| Ascent hands off to the canonical state | Python and vitest, both sides |
| No Pc in the shipped artefact | `test_no_collision_probability_is_published_anywhere` |
| Published numbers are self-consistent | `test_the_margin_agrees_with_the_numbers_it_is_derived_from` |
| Buffers match their declared shape | Loader validation + tests in both languages |
