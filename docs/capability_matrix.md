# Capability Matrix

Every capability in the reference repository (SDARC @ `43f8115`), classified.

**Legend**
`KEEP` adopt as-is · `MODIFY` keep the idea, fix the implementation ·
`REPLACE` rebuild from first principles · `REMOVE` delete ·
`FUTURE` defer to a named phase · `STUDY ONLY` read, do not import

**Quality** is an assessment of the implementation as found, not of the idea.

---

## Core scientific pipeline

| Capability | Exists | Verified | Quality | Decision | Rationale |
|---|---|---|---|---|---|
| **TLE ingestion** | Yes | Yes — runs | Poor | **MODIFY** | Reads and pairs lines, but no checksum validation, no Alpha-5 support, and `i += 2` desynchronises permanently after one bad line. Concept sound. Reimplemented in `noack.data.tle`. |
| **TLE preprocessing** | Yes | Yes — 59,557 pairs written | Poor | **MODIFY** | Validates length and prefix only. No de-duplication (60.1% of records are phantom duplicates), no epoch selection, no provenance. |
| **TLE epoch parsing** | Yes | Yes | Broken | **REPLACE** | `timestamp_selector.py:28` hardcodes `"20" + yy`, placing every pre-2000 object in the wrong century. Replaced in `noack.orbital.timescales.parse_tle_epoch`. |
| **Orbital propagation (SGP4)** | Yes | Yes | Adequate | **KEEP (library)** | Uses `sgp4` 2.24+ — the validated Vallado C++ port. The library is the right choice; SDARC's *use* of it is not. Pinned against Vallado's published verification vector in `tests/test_orbital.py`. |
| **Coordinate frames** | No | — | Absent | **REPLACE** | No frame handling exists. Earth-fixed positions are subtracted from TEME positions. Median 7,319 km error against a 1 km threshold. Root cause of C-1. Built in `noack.orbital.frames`. |
| **Time systems** | Partial | Yes | Poor | **REPLACE** | Naive datetimes throughout; sub-second precision discarded; UTC/UT1 never distinguished. Built in `noack.orbital.timescales`. |
| **Collision detection** | Yes | Yes — runs | Broken | **REPLACE** | Logic is correct (E1 passes); inputs are not. Three independent fatal defects: frame mismatch, 10 s sampling against a 1 km threshold (97.4% miss rate), 52-day-stale TLEs. Screening geometry is Phase 4. |
| **Conjunction geometry (TCA, miss distance, rel. velocity)** | No | — | Absent | **FUTURE (Phase 4)** | SDARC computes point-sample range only. No TCA search, no relative velocity, no encounter geometry. |
| **Collision probability / uncertainty** | No | — | Absent | **FUTURE (Phase 4+)** | No covariance anywhere. TLEs carry none. Must never be called "probability" until a covariance model exists. |
| **Trajectory calculation** | Yes | Yes — runs | Broken | **REPLACE** | Constant-acceleration kinematics; the variable-mass rocket equation is defined but never used; gravity applied only along the ECEF z-axis; target constraint applied to z rather than radius, so a requested 500 km orbit terminates at 5,611 km. |
| **DDQL trajectory optimization** | Yes | Yes — fails | Broken | **REPLACE** | Cannot execute in any configuration (4 independent blockers). Not Double DQN. Reward has no fuel term. Degenerate action space. See `optimization_audit.md`. |
| **Rocket / orbit / timestamp selection** | Yes | Yes | Fair | **MODIFY** | Mission-parameter handling is a legitimate requirement. Blocking `input()` calls prevent headless execution; the CSV values behind it are wrong (see below). |
| **Mission report generation** | Yes | Yes (after 1-line fix) | Poor | **MODIFY** | Structure is useful. Contains a fabricated "Mission Success Rate" literal and duplicated output lines; crashed on any non-UTF-8 locale until fixed. |

## Data assets

| Asset | Exists | Verified | Quality | Decision | Rationale |
|---|---|---|---|---|---|
| **`inputs/tle_raw.txt`** (8.46 MB) | Yes | Yes | Fair | **KEEP (as raw input)** | 59,557 real records, 24,907 distinct objects. Usable after de-duplication and epoch selection. Provenance unknown — no source, date, or license recorded. |
| **`data/rocket_parameters.csv`** | Yes | Yes | Broken | **REPLACE (keep schema)** | Column names are usable; values are not. `Mass_kg` holds payload-scale figures (Electron 225 kg vs ~13,000 kg actual, median 22× understatement), producing a median implied thrust-to-weight of 31 against a real 1.2–1.8. `x0/y0/z0` are mislabelled latitude/longitude. `z0` is uniformly zero. `Initial_Velocity_v0_m_per_s` and `Total_Fuel_Capacity_kg` are never read. 11 rows are spacecraft, not launch vehicles, in an orbit class the selector cannot reach. Duplicate fabricated rows. |
| **Trained DDQL weights** | No | — | Absent | **REMOVE (from docs)** | Documented in README §3E; excluded by `.gitignore`; never committed. |

## Application layer

| Capability | Exists | Verified | Quality | Decision | Rationale |
|---|---|---|---|---|---|
| **Flask web interface** | Yes | Yes — routes render | Fair | **KEEP (interim)** | Serves as a placeholder until Phase 6. Defects: hardcoded `secret_key='supersecretkey'`; `/upload` writes to one shared global path for all users with `secure_filename` imported but never called and no size limit; Flask's per-request `g` used for cross-request state, so the intended caching never works (and is doubly broken under `--workers 2`). |
| **3D trajectory visualization** | Yes | Yes | Fair | **MODIFY** | Working Plotly output. `fig.show()` fires server-side; "target altitude" ring drawn at `r_target·√2`. |
| **Dummy TLE testing mode** | Yes | Yes — fails | Broken | **REMOVE** | Emits 75- and 71-character lines against a 69-character spec, with a malformed epoch field containing two decimal points (`25016.0.889549`). Assigns position colatitude to `inc` and position longitude to `raan`, which are not those elements. Its 10 "guaranteed collisions" produce **0 detections**. It also overwrites the shared real catalogue at `data/tle_data.txt`. |
| **Mission reports (dead copy)** | Yes | — | — | **REMOVE** | `src/mission_report.py` is never imported; only `src/core/mission_report.py` is used. |
| **`dummy_tle_trajectory.py`** | Yes | Yes | Broken | **REMOVE** | Verbatim copy of `trajectory_calculator.py`; the entire 59-line diff is comments and the class name. |

## Engineering practice

| Capability | Exists | Verified | Quality | Decision | Rationale |
|---|---|---|---|---|---|
| **Automated tests** | No | — | Absent | **REPLACE** | All five files under `tests/` are 0 bytes. NOACK now has 42 passing tests. |
| **Input validation** | No | — | Absent | **REPLACE** | `src/utils/validation.py` is 0 bytes. |
| **Orbital utilities** | No | — | Absent | **REPLACE** | `src/utils/orbit_utils.py` is 0 bytes. |
| **Provenance** | No | — | Absent | **REPLACE** | No value in the system records its source, epoch, frame, or method. Built in `noack.provenance`. |
| **Reproducible environment** | Partial | Yes | Fair | **MODIFY** | `requirements.txt` uses open lower bounds (`numpy>=1.23.0`) and comments out its own ML dependency. `render.yaml` pins Python 3.11.0. |
| **CI** | Yes | Not run | Poor | **MODIFY** | `.github/workflows/deploy-pages.yml` deploys a static page. No test, lint, or build gate. |

## External references — all STUDY ONLY

| Repository | License | Decision | What to extract |
|---|---|---|---|
| `thkruz/keeptrack.space` | **AGPL-3.0** | **STUDY ONLY** | Worker partitioning, typed-array buffer layout, decoupling propagation rate from frame rate, conjunction pre-filtering. Copyleft is network-triggering — adoption would relicense NOACK. |
| `spaceth/orbit` | **None** | **STUDY ONLY** | R3F scene structure, camera and interaction idioms. |
| `ahmad-moussawi/track-space-debris` | **None** | **STUDY ONLY** | Compact satellite.js ingest→propagate→draw loop. |
| `thrishankkuntimaddi/…` (SDARC) | **None** | **STUDY ONLY** | Product shape and requirements. See `licensing.md`. |

---

## Totals

| Decision | Count |
|---|---|
| KEEP | 3 |
| MODIFY | 8 |
| REPLACE | 10 |
| REMOVE | 4 |
| FUTURE | 2 |
| STUDY ONLY | 4 (external) |

**Reading of the matrix.** Everything classified KEEP or MODIFY lies in the
data, application, or presentation layers. Every component of the scientific
core — frames, time, collision detection, trajectory physics, optimization —
is REPLACE. That distribution is the central Phase 1 finding, and it is why
SDARC is best treated as a requirements artefact rather than a codebase to
extend incrementally.
