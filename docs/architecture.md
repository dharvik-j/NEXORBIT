# Architecture

Two architectures are documented here: the reference implementation's, as found,
and NOACK's Phase 1 foundation.

---

## Part 1 — SDARC's actual execution pipeline

Not the README's diagram — the real call graph, traced by execution.

### 1.1 CLI path (`python -m src.main`)

```
INPUT            stdin (3 blocking input() prompts)
  │              inputs/tle_raw.txt        8.46 MB, 59,557 records
  │              data/rocket_parameters.csv 48 rows
  ▼
PREPROCESS       tle_preprocessor.preprocess_and_save_tle()
  │              length + prefix check only; no checksum, no dedup
  │              → data/tle_data.txt (59,557 pairs, unchanged)
  ▼
TIMESTAMP        TimestampSelector.run()          [interactive]
  │              default = EARLIEST catalogue epoch
  ▼
ORBIT            OrbitSelector.run()              [interactive]
  │              → (altitude_km, orbit_type)
  ▼
ROCKET           RocketSelector.run()             [interactive]
  │              → {rocket_type, launch_site, coordinates}
  │                NB "coordinates" are (lat, lon, 0)
  ▼
TRAJECTORY       TrajectoryCalculator.calculate()
  │              → equations: dict[str, callable]  EARTH-FIXED, metres
  │              → t_climb via scipy.optimize.fsolve
  ▼
SCREENING        CollisionDetector.detect_collisions()
  │              re-parses the whole catalogue EVERY call
  │              10 s steps; SGP4 → TEME, km→m
  │              distance = |ECEF − TEME|          ← frame defect
  │              → [] on the default configuration
  ▼
OPTIMIZE         DDQLOptimizer.optimize()          [only if collisions]
  │              raises RuntimeError — TensorFlow absent
  ▼
VISUALIZE        TrajectoryVisualizer.plot()  → plotly, calls fig.show()
  ▼
REPORT           MissionReport.generate()     → outputs/mission_reports/*.txt
```

### 1.2 Web path (`gunicorn src.interface.app:app`)

Same core, different entry. Routes:

| Route | Method | Calls |
|---|---|---|
| `/` `/input_page` `/dummy_tle_testing` | GET | templates |
| `/upload` | POST | `preprocess_and_save_tle` → **fixed global path** |
| `/get_timestamps` | GET | `TimestampSelector._get_tle_epoch_start` |
| `/get_rockets` | POST | `RocketSelector.filter_rockets` |
| `/process_trajectory` | POST | full pipeline → **HTTP 500 if any collision** |
| `/process_dummy_trajectory` | POST | dummy generator → same pipeline |
| `/report` | GET | renders report text |

### 1.3 Stage contract table

| Stage | File | In | Out | Units | Frame | Failure mode |
|---|---|---|---|---|---|---|
| Preprocess | `utils/tle_preprocessor.py` | raw text | line pairs | — | — | desyncs permanently after one bad line (`i += 2`) |
| Timestamp | `core/timestamp_selector.py` | TLE file | naive datetime | — | — | `"20"+yy` breaks pre-2000 |
| Orbit | `core/orbit_selector.py` | stdin | (km, type) | km | — | blocks on stdin |
| Rocket | `core/rocket_selector.py` | CSV | dict | deg | geodetic | `Mass_kg` is payload-scale |
| Trajectory | `core/trajectory_calculator.py` | rocket, alt, lat/lon | callables | **m** | **ECEF** | constant-a; z-axis target; straight-line "orbit" |
| Screening | `core/collision_detector.py` | callables, t | `[(t, pos)]` | m | **TEME** | **frame mismatch**; 10 s aliasing; no dedup |
| Optimize | `core/ddql_optimizer.py` | callables | callables | — | — | 4 independent blockers |
| Visualize | `core/trajectory_visualizer.py` | callables | plotly fig | km | mixed | `show()` server-side |
| Report | `core/mission_report.py` | all | text | mixed | — | hardcoded success rate |

**The defining structural observation:** the frame changes between the
trajectory stage (ECEF) and the screening stage (TEME), and nothing in the
pipeline records or reconciles it. There is no type, no annotation, and no
runtime check that could catch it.

---

## Part 2 — NOACK Phase 1 foundation

### 2.1 Layers

The master brief's layering (§23), with Phase 1 status:

| Layer | Phase 1 status | Module |
|---|---|---|
| **Data** | ✅ built | `noack.data.tle` |
| **Orbital** | ✅ built (states + frames; screening deferred) | `noack.orbital.*` |
| Intelligence | ⬜ Phase 2 | — |
| Threat | ⬜ Phase 4 | — |
| Optimization | ⬜ Phase 5 | — |
| Simulation | ⬜ Phase 5 | — |
| Presentation | ⬜ Phase 6 (SDARC's Flask UI is the interim placeholder) | — |

No empty packages were created for layers not yet built.

### 2.2 Module map

```
noack/
├── provenance.py          Provenance — source, epoch, frame, time system,
│                          method, model/data version, notes.
│                          Rejects naive datetimes. Immutable.
├── data/
│   └── tle.py             TleRecord, IngestReport
│                          tle_checksum() · parse_pair() · iter_pairs()
│                          load() · select_epoch() · filter_by_age()
│                          propagation_ages_days()
└── orbital/
    ├── timescales.py      julian_date() — (jd, fr) split, sub-second safe
    │                      gmst() — IAU-82 / Vallado Alg. 15
    │                      parse_tle_epoch() — correct century handling
    ├── frames.py          Frame enum · StateVector · FrameMismatchError
    │                      teme_to_ecef() / ecef_to_teme() (with transport term)
    │                      convert() · geodetic_to_ecef() (WGS-84)
    └── propagation.py     Sgp4Propagator — Satrec built ONCE, vectorised
                           PropagationResult — validity beyond error code
                           ranges_to() — vectorised, frame-guarded
```

### 2.3 Design decisions, and the evidence behind each

| Decision | Driven by |
|---|---|
| `StateVector` carries its `Frame`; `range_to()` raises across frames | O-1 — median 7,319 km error; the guard makes the defect inexpressible |
| Units fixed at km / km s⁻¹ at the type boundary | SDARC converts m↔km twice in three lines |
| `(jd, fr)` kept split, never summed | summing costs ~17 µs of precision (pinned by test) |
| `Provenance` on every state; warns past ±7 days | D-3 — 100% of records propagated 52 days out of validity |
| One record per object, nearest epoch | D-2 — 60.1% of records are phantom duplicates |
| Validity checked beyond SGP4's error code | O-3 — 4 objects return code 0 with impossible radii |
| Batch propagation, `Satrec` built once | P-1/P-3 — 0.33 s re-parse per call; 8.3× from vectorising |
| `Frame.GCRF` declared but conversion **raises** | returning an unlabelled approximation is the original mistake |
| Screening deliberately **not** built | correctness first; geometry is Phase 4 |

### 2.4 Data flow

```
tle.load()                    → [TleRecord]  + IngestReport
        │  strict parse, checksum, resync on error
        ▼
tle.select_epoch(target)      → one record per NORAD ID, nearest epoch
        │  60.1% phantom records removed
        ▼
tle.filter_by_age(target, 7d) → (usable, stale)   BOTH returned, never silent
        ▼
Sgp4Propagator(records)       → Satrec built once
        │
        ▼
.propagate(when)              → PropagationResult   [TEME, km, validity mask]
        │
        ├── frames.convert(..., Frame.ECEF, gmst)   explicit, provenance-stamped
        │
        └── ranges_to(result, ref, ref_frame)       vectorised + FRAME GUARD
                                                     ↑ raises on mismatch
```

### 2.5 Validation

42 tests, all passing:

| Group | Pins |
|---|---|
| Timescales | J2000 JD; naive-datetime rejection; sub-second precision; GMST daily advance (360.9856°/day); range; TLE century convention |
| Frames | TEME↔ECEF round-trip; radius preservation; identity at GMST=0; **cross-frame range raises**; provenance/frame agreement; GCRF refuses; WGS-84 equator and pole; frame-error magnitude regression pin |
| SGP4 reference | **Vallado verification case, object 00005** — reproduced through NOACK's own epoch parsing and JD conversion to 1e-3 km / 1e-6 km s⁻¹ |
| TLE data | checksums; malformed-line rejection incl. SDARC's own dummy generator output; **resync after stray line**; dedup selects nearest epoch; age split; load reporting |

---

## Part 3 — Boundaries carried forward

**Simulation only.** NOACK plans and simulates. It does not emit, format, or
imply spacecraft telecommands. No module in `noack/` has a command-uplink shape,
and none should acquire one.

**No unearned vocabulary.** "Probability of collision" requires a covariance
model that does not exist. "Optimal" requires a proven objective. Until then:
*screening-grade candidate conjunctions*, and *candidate manoeuvres*.

**Provenance is structural, not documentary.** `Provenance` is a required
constructor argument on `StateVector`, not an optional annotation.
