# PHASE 1 — FOUNDATION REPORT

**Project:** NOACK — space-object intelligence, collision-risk analysis, and
mitigation decision support
**Phase:** 1 — Reference reproduction, forensics, baseline, foundation
**Reference:** `thrishankkuntimaddi/Enhanced-Space-Debris-Avoidance-and-Trajectory-Optimization-System` (SDARC) @ `43f8115`
**Date:** 2026-08-29

Marked throughout: **FACT** (measured or read from source) · **OBSERVATION**
(inference from evidence) · **ASSUMPTION** · **LIMITATION**.

---

## 1. Executive summary

The reference implementation was cloned, mapped, reproduced end-to-end,
audited, benchmarked, and profiled. A tested foundation for the orbital and
data layers was built from first principles.

**The central finding:** SDARC runs to completion and reports *0 collisions*,
and it appears to work **because** its collision detector almost never fires.
Three independent, individually fatal defects sit in the screening path:

| # | Defect | Measured magnitude | Against |
|---|---|---|---|
| 1 | Earth-fixed rocket position differenced against TEME debris positions, with no frame conversion | **median 7,319 km** position error; minimum 64 km; 100% of objects affected | a **1 km** threshold |
| 2 | 10 s sampling step against a 1 km detection sphere | **97.4%** of LEO conjunctions missed (98.7% head-on) | needs ~0.13 s |
| 3 | Every TLE propagated far outside validity | **median −52.0 days**, 100% beyond ±7 days | ±3 d nominal |

The sharpest demonstration is a set-overlap test. Screening the same catalogue
from the same launch site, correct frame handling and SDARC's frame handling
each return **72 objects within 1,000 km — with zero objects in common**
(Jaccard 0.000). SDARC produces a plausible *count* containing entirely the
wrong *objects*. Nothing crashes; the output looks reasonable; it is
uncorrelated with reality.

**No quantitative claim made by the repository survived verification.** The
DDQL optimizer — its headline feature — cannot execute in any configuration
(four independent blockers), is not actually Double DQN, and has no fuel term in
its reward despite a claimed 10–30% fuel saving. All four test files are 0 bytes.
There is no LICENSE file despite a README claiming MIT.

**Recommendation:** treat SDARC as a **requirements and reference artefact**,
not a codebase to extend. Every component of the scientific core classifies as
REPLACE; everything classified KEEP or MODIFY is in the data, application, or
presentation layers. This is a proposed amendment to the standing decision that
SDARC is "the seed from which NOACK evolves", and it is the user's call.

**Phase 1 readiness: 9/10 — ready to close.** See §32.

---

## 2. Repository architecture

**FACT.** 72 files; 29 Python; ~60 KB of core logic; 21 MB total (dominated by
an 8.46 MB TLE corpus and a 1.6 MB PNG).

```
sdarc/
├── run.py                     Flask entry (debug=True)
├── Procfile / render.yaml     gunicorn; PYTHON_VERSION 3.11.0
├── requirements.txt           TensorFlow COMMENTED OUT for all platforms
├── data/rocket_parameters.csv 48 rows
├── inputs/tle_raw.txt         8.46 MB, 59,557 records
├── src/
│   ├── config/settings.py     centralised paths
│   ├── core/                  9 modules — the scientific core
│   ├── interface/             Flask app, 5 templates, 3 JS
│   ├── utils/                 tle_preprocessor.py + 2 EMPTY files
│   ├── main.py                CLI entry
│   └── mission_report.py      DEAD — never imported
└── tests/                     5 files, ALL 0 BYTES
```

**FACT — absent despite being documented in README §Directory Structure:**
`models/`, `outputs/`, `sounds/`, `uploads/`, `src/tf_env/`,
`data/tle_data.csv`, `static/audio/background_music.py`.

**FACT — 0-byte files:** all five under `tests/`, plus `utils/orbit_utils.py`
and `utils/validation.py` (both documented as functional in README §3B).

**FACT — duplication:** `core/dummy_tle_trajectory.py` is a verbatim copy of
`core/trajectory_calculator.py`; the entire 59-line diff is comments and the
class name.

Full stage-by-stage contract table: `architecture.md` §1.3.

---

## 3. Actual execution pipeline

Traced by execution, not from the README:

```
stdin + tle_raw.txt + rocket_parameters.csv
  ▼ tle_preprocessor      length/prefix only — no checksum, no dedup
  ▼ TimestampSelector     [blocking input()] default = EARLIEST epoch
  ▼ OrbitSelector         [blocking input()]
  ▼ RocketSelector        [blocking input()] "coordinates" are (lat, lon, 0)
  ▼ TrajectoryCalculator  → dict of lambdas   EARTH-FIXED, metres
  ▼ CollisionDetector     re-parses catalogue EVERY call; SGP4 → TEME
  │                       distance = |ECEF − TEME|      ← the defect
  ▼ DDQLOptimizer         [only if collisions] → RuntimeError
  ▼ TrajectoryVisualizer  plotly; calls fig.show() even server-side
  ▼ MissionReport         → outputs/mission_reports/*.txt
```

**FACT.** The frame changes between the trajectory stage (ECEF) and the
screening stage (TEME). Nothing records or reconciles it — no type, no
annotation, no runtime check.

**FACT.** Web path (`/process_trajectory`) is identical, and calls the optimizer
whenever collisions exist. Since `optimize()` always raises, **any detected
collision yields HTTP 500**.

---

## 4. Existing capabilities

| Works | Runs but wrong | Does not run | Does not exist |
|---|---|---|---|
| Flask routes | TLE preprocessing (no dedup/checksum) | DDQL optimizer | coordinate frames |
| Plotly 3D output | collision detection (frame/sampling/staleness) | dummy TLE demo mode | conjunction geometry (TCA, rel. velocity) |
| Mission report structure | trajectory physics | | uncertainty / covariance |
| Rocket/orbit/timestamp selection | epoch parsing (century bug) | | tests, validation, orbit utils |
| SGP4 library integration | mission success rate (hardcoded) | | provenance |

---

## 5. Capability matrix

Full matrix with rationale: **`capability_matrix.md`**.

| Decision | Count | Where |
|---|---|---|
| KEEP | 3 | SGP4 library, TLE corpus, Flask UI (interim) |
| MODIFY | 8 | ingestion, preprocessing, selection, reports, visualization, environment, CI |
| **REPLACE** | **10** | **frames, time systems, epoch parsing, collision detection, trajectory physics, DDQL, rocket CSV values, tests, validation, provenance** |
| REMOVE | 4 | dummy TLE mode, dead `mission_report.py`, duplicated trajectory module, phantom README dirs |
| FUTURE | 2 | conjunction geometry (P4), Pc/uncertainty (P4+) |
| STUDY ONLY | 4 | all external repositories |

**OBSERVATION — the load-bearing pattern.** Everything KEEP/MODIFY is in the
data, application, or presentation layers. **Every element of the scientific
core is REPLACE.** That distribution is why incremental evolution is the wrong
strategy here: there is no working scientific behaviour to preserve.

---

## 6. Environment

| Component | Version |
|---|---|
| Windows 11 Home 10.0.26200 | |
| Python | **3.11.9** (matches `render.yaml`) |
| numpy / scipy / pandas | 2.4.6 / 1.17.1 / 3.0.5 |
| plotly / kaleido | 7.0.0 / latest |
| **sgp4** | **2.27** (Vallado C++ core) |
| flask / flask-cors / gunicorn | 3.1.3 / 6.0.5 / 26.2.0 |
| pytest | 8.x (added; SDARC has none) |
| **TensorFlow** | **absent — deliberate**, matching `requirements.txt` |

**FACT.** Python was not installed at Phase 1 start (only the Microsoft Store
alias stub). Installed via `winget install --id Python.Python.3.11`.

**LIMITATION.** matplotlib is unusable on this machine — `kiwisolver`'s `_cext`
DLL is blocked by a Windows Application Control policy. All figures use
**plotly + kaleido**. numpy, scipy, pandas, plotly, sgp4, PIL are unaffected.

---

## 7. Reproduction results

**FACT.** Three failures, classified and minimally fixed:

| # | Failure | Class | Fix | Code changed |
|---|---|---|---|---|
| F-1 | `ModuleNotFoundError: No module named 'src'` — README's `python src/main.py` | packaging | run `python -m src.main` | **No** |
| F-2 | `charmap` codec fails on `Māhia` (U+0101) to stdout | environment | `PYTHONIOENCODING=utf-8` | **No** |
| F-3 | `charmap` codec fails on `≤` (U+2264) writing the report | **code** | added `encoding='utf-8'` | **Yes — 1 line** |

F-3 affects **every configuration**, not just non-ASCII launch sites: the
trajectory `formulas` strings themselves contain `≤`. Without the fix the
pipeline cannot complete and no baseline exists.

### Canonical baseline — Electron → LEO 500 km, default timestamp

| quantity | value |
|---|---|
| TLE records preprocessed | 59,557 |
| default launch timestamp | 2025-01-16 21:19:17 (earliest epoch) |
| `t_climb` | **90.96 s** (physical: ~500 s) |
| `burn_time` | 80.00 s |
| final true altitude | **5,611 km** (500 km requested) |
| reported distance travelled | 16,957 km ⇒ **186 km/s** mean speed |
| screening time steps | **10** |
| records screened per step | 59,557 |
| **collisions detected** | **0** |
| Mission Success Rate | **80.0%** — hardcoded literal |
| end-to-end runtime | **2.65 s** |

Second configuration (Nuri → 800 km): `t_climb` **58.01 s** < `burn_time`
**145.00 s** — target reached 87 s before the engine stops.

---

## 8. Dataset audit

Full detail: **`data_audit.md`**.

**`inputs/tle_raw.txt`** — **FACT:** 59,557 records, **24,907 distinct objects**
(mean 2.39 each; **60.1% phantom**). Epochs span **55.2 days**
(2025-01-16 → 2025-03-13). All 119,114 lines are exactly 69 chars; **0 checksum
failures**. 110 records use **Alpha-5 designators** (`T0006`…). **Source,
license, and retrieval date are recorded nowhere.**

**OBSERVATION.** Per-object epoch spread is only ~0.6 days median, so the file
is a concatenation of **daily catalogue snapshots**, not a 55-day tracking
history.

**`data/rocket_parameters.csv`** — **FACT:** `Mass_kg` holds payload-scale
values (Electron 225 kg vs ~13,000 kg actual; **median 22× understatement**),
giving a **median implied thrust-to-weight of 31** against a real 1.2–1.8.
`x0/y0/z0` are mislabelled latitude/longitude/zero. Two columns are never read.
11 rows are spacecraft, not launch vehicles, in an orbit class the selector
cannot reach. Several rows are duplicated with fabricated parameters.

### Labels

**FACT. There is no label set anywhere in the repository.** No target column, no
annotation file, no ground truth, no train/validation/test split. The brief asks
specifically where labels come from; the answer is that they do not exist.

---

## 9. ML audit

Full detail: **`ml_audit.md`**.

**FACT.** One ML component exists (`DDQLOptimizer`). There is no supervised
model, no feature engineering, no split, no metric, and no trained artefact
(`models/` is absent and `.gitignore`d).

Classical leakage checks are largely vacuous — but one applies to the data
layer: **60.1% duplicate records** would leak between any future train/test
split built on this corpus without de-duplication.

**Reward hacking is structurally possible:** reward depends only on
`len(new_collisions)` from a detector that under-reports by ~97%.

### The circularity question (brief §3)

**OBSERVATION.** If a future model's features are physics-derived (miss
distance, relative velocity, geometry) and its label is a threshold on those
same quantities, the model re-derives a formula it was handed. Accuracy looks
excellent and means nothing; Phase 3 explainability would expose the tautology
rather than conceal it.

**FACT.** There are not enough real on-orbit collisions to train a supervised
collision predictor.

Non-circular candidates recorded as **hypotheses for Phase 2, not decisions**:
TLE error/covariance modelling (highest value; needs precise ephemerides **not
present**), manoeuvre/anomaly detection (**this corpus already supports it** —
19,788 objects have >1 record), learned screening pre-filter, object
classification, drag/B\* correction.

---

## 10. DDQL audit

**FACT.** `optimize()` cannot execute. Four independent blockers, each fatal:

1. **TensorFlow absent by the repository's own configuration** — commented out
   of `requirements.txt`. Raises `RuntimeError`. *Verified experimentally (E4).*
2. **`_get_state()` calls methods that do not exist** —
   `detector._rocket_position()` and `detector._debris_positions()`.
   `CollisionDetector` has exactly two methods.
3. **Type mismatch** — `_apply_action()` calls the string method `.replace()` on
   values both production callers pass as **lambdas**. Conversely, passing
   strings makes `detect_collisions` call a string as a function. The two paths
   are mutually incompatible.
4. **Degenerate action space** — `.replace('5649.37', …)` targets literals
   present only in the module's own `__main__` block. On real input **all five
   actions are no-ops**.

**FACT — it is not Double DQN.** Line 165 takes `max` over the target network.
Double DQN requires `Q_target(s', argmax_a Q_online(s',a))`. What is implemented
is vanilla DQN with a target network.

**FACT — the reward has no fuel term.** Only `−100 × collision_count`, `+10` if
clear. The claimed 10–30% fuel saving has no mechanism.

**FACT — exploration cannot converge.** ε decays 0.995 per episode over 50
episodes: ε ends at ~0.78. The agent is still 78% random when training stops.

**FACT — cost.** 50 episodes × 100 steps = 5,000 screening calls ≈ **1 hour**,
inside a request handler with a 120 s gunicorn timeout.

---

## 11. Orbital mechanics audit

Full detail: **`orbital_audit.md`**.

**O-1 (critical) — frames.** SGP4 returns **TEME**;
`trajectory_calculator.py:31-33` builds an **Earth-fixed** position;
`collision_detector.py:58` subtracts them. GMST is never computed anywhere.

| statistic | \|r_TEME − r_ECEF\|, n=24,640 |
|---|---|
| minimum | 64 km |
| **median** | **7,319 km** |
| p95 | 51,781 km |
| maximum | 104,442 km |

**Set-overlap test** — distance from launch site to every object, correct vs
SDARC:

| threshold | correct | SDARC | **in common** |
|---|---|---|---|
| 1,000 km | 72 | 72 | **0** |
| 2,000 km | 454 | 424 | **0** |
| 5,000 km | 2,710 | 2,935 | 702 (J=0.14) |

**O-2 — time.** Naive datetimes throughout; sub-second precision discarded;
UTC/UT1 never distinguished. `timestamp_selector.py:28` hardcodes `"20"+yy`,
placing every pre-2000 object a century late.

**O-3 — error handling.** `e != 0` is the only check. **17 objects return code 0
with impossible radii**, worst 6.1 × 10¹³ km. Also surfaced: 128 eccentricity
violations, 118 decayed objects, 3 negative semi-latus rectum.

**O-4 — Earth model.** Sphere R=6,371 km against SGP4's WGS-72 6,378.135 km.

**O-5 — trajectory physics.** The variable-mass rocket equation is defined and
never used (`position()` evaluates `accel(0, R)` only); gravity acts only along
the ECEF polar axis; the altitude constraint is applied to **z**, not radius;
after `t_climb` the "orbit" is a straight line.

---

## 12. Conjunction / collision audit

Full detail: **`conjunction_audit.md`**.

**FACT.** SDARC computes a **deterministic threshold test** — not a probability,
and it correctly does not use the word in code.

| Quantity | Computed? |
|---|---|
| screening threshold (1 km) | Yes |
| miss distance | **No** — point-sample range on a coarse grid |
| TCA | **No** — no minimisation of any kind |
| relative velocity | **No** — SGP4's `v` is unpacked and never used |
| encounter geometry | **No** |
| covariance / uncertainty | **No** |
| collision probability | **No** |

**X-1 — sampling.** 10 s step, 1 km threshold:

| regime | v_rel | travel/step | duty cycle | **miss rate** |
|---|---|---|---|---|
| LEO orbital | 7.6 km/s | 76 km | 2.63% | **97.4%** |
| LEO head-on | 15.2 km/s | 152 km | 1.32% | **98.7%** |
| GEO | 3.1 km/s | 31 km | 6.45% | 93.6% |

**X-4 — the demo cannot demonstrate.** SDARC's own "guaranteed collision"
generator produces **0 detections from 10 placed objects**. Its lines are **75
and 71 characters** against a 69-char spec; the epoch field contains **two
decimal points** (`25016.0.889549`); `inc` is assigned position colatitude and
`raan` position longitude — neither is that element. It also **overwrites the
shared real catalogue**.

---

## 13. Optimization audit

Full detail: **`optimization_audit.md`**.

| Element | Status |
|---|---|
| Objective | collision count only |
| Constraints | **none** — no ΔV budget, fuel limit, altitude bound, or feasibility check |
| ΔV model | **none exists** |
| Fuel model | **none exists** |
| Optimal? | **No.** Not mathematical, not heuristic, not RL-derived, not locally optimized — it does not run. |

**Permitted description:** *"a Deep-Q-Learning trajectory-adjustment agent
present in source but non-functional; no optimization result has been produced
or verified."*

---

## 14. Existing visualization audit

**FACT.** `trajectory_visualizer.py` produces a working Plotly 3D figure with
Earth surface, burn/coast split, collision markers, and animation frames.

Two defects: `fig.show()` is called unconditionally at line 106 — including on
the Flask path, where the adjacent comment claims "For Flask, no show()"; and
the "target altitude" ring is drawn at radius `r_target` *and* height
`r_target`, placing it at `r_target·√2` from the origin rather than on the
target shell.

---

## 15. Baseline metrics

### ML
**None computable.** No labels, no split, no metric, no model that executes.
Accuracy / precision / recall / F1 / ROC-AUC / PR-AUC / confusion matrix /
calibration: **not applicable** — recorded as absent rather than fabricated.

### Orbital engine
| metric | value |
|---|---|
| SGP4 scalar throughput | **990,525 prop/s** |
| SGP4 vectorised | **2,744,461 prop/s** (2.8×) |
| reference-vector error (Vallado obj. 00005) | < 1e-3 km, < 1e-6 km/s |
| catalogue parse | 0.33 s / 59,557 records |
| memory | 1,032 bytes/object; 61.5 MB total |
| reproducibility | deterministic |

### Collision analysis
| metric | value |
|---|---|
| objects screened | 59,557 records (24,907 real) |
| time steps | 10 |
| SGP4 evaluations per run | 595,570 |
| **candidate encounters** | **0** |
| screening runtime | 2.65 s |
| miss-distance distribution | **not computed by SDARC** |
| TCA distribution | **not computed by SDARC** |

### Optimization
| metric | value |
|---|---|
| runtime, convergence, ΔV, fuel, objective, constraint violations | **not measurable — does not execute** |
| success rate | 0 / 1 attempted runs |

---

## 16. Claims verification

Full detail: **`claims_verification.md`**.

| Claim | Status |
|---|---|
| 95%+ collision-detection accuracy | **FALSE / INCONSISTENT** |
| 10–30% fuel savings | **FALSE / INCONSISTENT** |
| ~2 h GPU training | **UNVERIFIED** (no artefact) |
| ~5 s response time | PARTIALLY VERIFIED (2.65 s — but never optimizes) |
| TLE-based collision detection | PARTIALLY VERIFIED (logic works; inputs wrong) |
| 3D visualization / web UI | VERIFIED (with defects) |
| validation + automated tests | **FALSE / INCONSISTENT** (0 bytes) |
| MIT license | **UNVERIFIED** (no LICENSE file) |
| documented directory structure | **FALSE / INCONSISTENT** |
| "Mission Success Rate" | **FALSE / INCONSISTENT** (hardcoded 80.0) |

**No quantitative performance claim survived verification.**

**Worth recording (E1):** the detector *logic* is correct — given a debris object
placed on the path **in the same frame**, it fires. The defect is in the inputs,
not the comparison code.

---

## 17. Performance profile

Full detail: **`performance.md`**.

| stage | measured |
|---|---|
| file read (8.46 MB) | 55 ms — 152.9 MB/s |
| TLE parse (59,557) | 0.33 s — **re-done on every screening call** |
| SGP4 scalar | 990,525 prop/s |
| SGP4 vectorised | 2,744,461 prop/s |
| end-to-end | 2.65 s |
| memory | 61.5 MB |

**Inner-loop decomposition (the headline):**

| variant | time | share |
|---|---|---|
| SGP4 only | 0.041 s | 19% |
| SGP4 + per-object `np.linalg.norm` | 0.216 s | 100% |
| **distance overhead** | **0.174 s** | **81%** |
| fully vectorised | 0.026 s | **8.3× faster** |

**FACT — the physics is not the bottleneck.** Per-object numpy dispatch costs
four times more than SGP4 itself.

**Measurement correction recorded:** an earlier run reported 62,108 prop/s and a
42.5× speed-up. `tracemalloc` was active during timing and inflated the scalar
loop ~16×. Corrected above. Recorded because it changed a conclusion.

---

## 18. C++ acceleration candidates

**Recommendation: C++ is NOT justified by Phase 1 evidence.**

| # | Candidate | Gain | Verdict |
|---|---|---|---|
| 1 | **Pair pre-filtering** (apogee/perigee, orbit-path, time) | orders of magnitude | **Do first — algorithmic, Phase 4** |
| 2 | **Vectorise distance + SGP4** | **8.3× measured** | **Free, in Python** |
| 3 | Cache the parsed catalogue | −0.33 s per call | **Free** |
| 4 | TCA refinement at ~0.13 s resolution | correctness-driven | first genuine native candidate |
| 5 | Monte-Carlo covariance | parallel | native/GPU, Phase 4+ |

**FACT — Phase 4 scale.** 24,907 objects ⇒ **310,166,871 unique pairs**. Yet
propagating the whole catalogue for a day at 10 s costs 78 s vectorised. **The
pair enumeration is the constraint, not the propagation.** No amount of C++
rescues an O(N²) enumeration that should not be performed.

Porting SGP4 would attack the component measured at **19%** of the inner loop,
already running at ~1 M prop/s.

**Revisit only when:** (1) pre-filtering is implemented and candidate counts are
known; (2) the loop is fully vectorised; (3) a stated latency target is still
missed.

---

## 19. Future TypeScript / WebGL architecture

Documentation only — **not built** (Phase 6).

```
ORBITAL COMPUTATION   (Python/native, 1–10 Hz)
      │ typed-array state buffer — 24,907 × 6 float32 ≈ 598 KB/epoch
      ▼
 WEB WORKERS          (propagation off the main thread)
      │ interpolation between buffered epochs
      ▼
 WEBGL / GPU INSTANCING   (60 FPS)
```

**The load-bearing principle: simulation frequency ≠ rendering frequency.**
30,000 objects × 60 Hz would be 1.8 M propagations/second on the main thread —
infeasible. Propagate at 1–10 Hz, interpolate for display.

**Implication for Phase 4 (actionable now):** emit state as contiguous typed
arrays, not per-object Python objects, so the buffer is directly transferable.
`PropagationResult` already stores `(n,3)` arrays for this reason.

---

## 20. Licensing findings

Full detail: **`licensing.md`**. Checked 2026-08-29 via the GitHub Licenses API.

| Repository | License | Status |
|---|---|---|
| SDARC | README says MIT; **no LICENSE file**; API `license: null` | **UNLICENSED** |
| `spaceth/orbit` | none | **UNLICENSED** |
| `ahmad-moussawi/track-space-debris` | none | **UNLICENSED** |
| `thkruz/keeptrack.space` | **AGPL-3.0** (confirmed) | **STRONG COPYLEFT** |

**FACT.** Absent an explicit grant, works are **all rights reserved**. A README
sentence is not a license grant.

**CONSEQUENCE: NOACK may not copy code from any of the four references.** This
is the legal position, and it happens to coincide exactly with the architectural
principle the brief already mandates: read → understand → reimplement.

**AGPL note.** KeepTrack's network clause means adoption would relicense NOACK
as AGPL-3.0. Not taken. **STUDY ONLY.**

**Open decision (Phase 2 blocker):** NOACK's own license. Recommendation —
**Apache-2.0**, with all four references study-only.

**Phase 1 compliance:** no code copied from any reference; `noack/` written from
first principles; SDARC kept in a separate directory, never vendored.

---

## 21. Components to KEEP

| Component | Why |
|---|---|
| `sgp4` library (Vallado C++ port) | Correct, validated, MIT, ~1 M prop/s. Pinned against the published verification vector. |
| `inputs/tle_raw.txt` as raw input | 24,907 real objects. Usable after dedup + epoch selection. Provenance must be established before redistribution. |
| Flask UI (interim) | Placeholder until Phase 6. |
| SDARC's **product shape** | input → trajectory → screen → report → visualize is a sound spine and a real requirements artefact. |

## 22. Components to MODIFY

TLE ingestion · preprocessing · mission-parameter selection (remove blocking
`input()`) · mission report (remove the fabricated metric) · 3D visualization
(remove server-side `show()`, fix the target ring) · `requirements.txt` (pin
exact versions) · CI (add a test gate).

## 23. Components to REPLACE

Coordinate frames · time systems · TLE epoch parsing · collision detection ·
trajectory physics · DDQL optimizer · `rocket_parameters.csv` values (keep the
schema) · tests · validation · provenance.

## 24. Components to REMOVE

Dummy TLE testing mode (malformed output; overwrites the real catalogue) ·
`src/mission_report.py` (dead) · `dummy_tle_trajectory.py` (verbatim duplicate) ·
README's phantom directory documentation.

## 25. Components to study from external repositories

| Repo | Study | Do not |
|---|---|---|
| **KeepTrack** (AGPL) | Worker partitioning; typed-array buffer layout; decoupling propagation from frame rate; conjunction pre-filtering | copy any source |
| **spaceth/orbit** (unlicensed) | R3F scene structure, camera/interaction idioms | copy |
| **track-space-debris** (unlicensed) | compact satellite.js ingest→propagate→draw loop | copy |
| **SDARC** (unlicensed) | product shape, requirements, failure modes | extend as a codebase |

---

## 26. Scientific limitations

1. **Public TLEs carry no covariance.** NOACK can produce **screening-grade
   candidate conjunctions**, never operational Pc, until a covariance model
   exists. This limit must be stated, never claimed away.
2. **SGP4 accuracy ceiling** — ~1 km at epoch, growing 1–3 km/day for LEO.
   A 1 km threshold is below the propagator's own error.
3. **This corpus is unfit for conjunction work as-is** — 100% of records fall
   outside ±7 days of the system's own default epoch.
4. **No ground truth exists** for collision detection; no accuracy figure is
   computable from anything in the repository.
5. **Data provenance unknown** — source, date, and license unrecorded.
6. **UT1−UTC not modelled** (assumed 0; up to ~0.4 km of Earth rotation).
7. **Polar motion neglected** in TEME↔ECEF (sub-metre; recorded as an assumption).
8. **TEME↔GCRF not implemented** — deliberately raises rather than approximating.

## 27. Engineering limitations

**Inherited from SDARC:** zero test coverage; blocking `input()` prevents
headless runs; catalogue re-parsed every call; hardcoded
`secret_key='supersecretkey'`; `/upload` writes to one shared global path with
`secure_filename` imported but never called and no size limit; Flask's
per-request `g` used for cross-request state (never works; worse under
`--workers 2`); `debug=True` in both entry points; no CI test gate.

**NOACK's own, as of Phase 1 — technical debt:**

| # | Item | Impact |
|---|---|---|
| TD-1 | **Alpha-5 designators unsupported** — 110 records rejected as "unparsable NORAD id" | 0.2% of the corpus dropped |
| TD-2 | Conjunction screening not built | intentional — Phase 4 |
| TD-3 | No covariance/uncertainty model | intentional — Phase 4+ |
| TD-4 | DUT1 hardcoded to 0.0 | ~0.4 km worst case |
| TD-5 | `Sgp4Propagator.state_of()` re-propagates the full catalogue for one object | inefficient on the inspection path |
| TD-6 | No CI pipeline for the 42 tests | manual invocation only |
| TD-7 | matplotlib unavailable (OS policy) — plotly-only | figure tooling constrained |

---

## 28. Recommended Phase 2

**Not authorized. Recommendation only — the brief reserves the ML decision for
Phase 2, and Phase 1's job was to gather evidence.**

**Blockers to resolve first:**

1. **Decide NOACK's license** (§20) — gates what may ever be adopted.
2. **Establish TLE data provenance** — source, date, terms.
3. **Decide whether SDARC remains "the foundation"** given §5's REPLACE
   distribution. This is a proposed amendment to a standing decision.

**Evidence-backed ML direction.** The corpus in hand supports **manoeuvre /
anomaly detection** immediately (19,788 objects with >1 record, 55-day span) and
**learned screening pre-filtering** with modest work. **TLE error / covariance
modelling** is the highest-value target — it supplies exactly what deterministic
Pc is missing — but requires precise ephemerides not present in this repository.

**Strongly cautioned against:** a supervised "collision risk" classifier over
physics-derived features. §9 sets out the circularity; Phase 3 explainability
would expose it rather than conceal it.

---

## 29. Exact files changed

### Modified in `sdarc/` — one line, total

```diff
--- a/src/core/mission_report.py
+++ b/src/core/mission_report.py
@@ -131 +131 @@
-        with open(filepath, 'w') as f:
+        with open(filepath, 'w', encoding='utf-8') as f:
```

`git diff --stat`: `1 file changed, 1 insertion(+), 1 deletion(-)`.
**No algorithmic behaviour altered. No other SDARC file touched.**

### Created — `noack/` (new, 18 Python files, 12 docs, 7 figures)

```
noack/
├── pyproject.toml
├── src/noack/
│   ├── provenance.py
│   ├── data/tle.py
│   └── orbital/{timescales,frames,propagation}.py
├── tests/{test_orbital,test_data}.py          42 tests, all passing
├── experiments/phase1_audit/
│   ├── audit_frames.py
│   ├── audit_sampling_and_data.py
│   ├── verify_claims.py
│   ├── profile_baseline.py
│   ├── make_figures.py
│   └── foundation_demo.py
├── outputs/figures/                            7 figures
└── docs/                                       12 documents
```

### Generated (not source)
`sdarc/data/tle_data.txt` · `sdarc/outputs/mission_reports/*.txt` ·
`sdarc/.venv/` · `gdg/baseline_runs/*.log`

---

## 30. Exact commands to reproduce

```bash
git clone https://github.com/thrishankkuntimaddi/Enhanced-Space-Debris-Avoidance-and-Trajectory-Optimization-System.git sdarc
```

```bash
cd sdarc && C:/Users/Saimaithreya/AppData/Local/Programs/Python/Python311/python.exe -m venv .venv && ./.venv/Scripts/python.exe -m pip install -r requirements.txt && ./.venv/Scripts/python.exe -m pip install -e ../noack pytest
```

Baseline run:

```bash
printf '\n1\n500\n1\n' | PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m src.main
```

Audits, claims, profile, figures, foundation check:

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/audit_frames.py
```

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/verify_claims.py
```

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/profile_baseline.py
```

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/foundation_demo.py
```

Tests (from `gdg/noack/`) — expect **42 passed**:

```bash
../sdarc/.venv/Scripts/python.exe -m pytest tests -q
```

---

## 31. Git commit / hash

| Repository | Reference |
|---|---|
| SDARC (reference, upstream) | `43f81153dd37df2d9340729847c6d01ba70041b5` |
| SDARC working tree | +1 line (`mission_report.py:131`), uncommitted, documented §29 |
| **NOACK HEAD** | **`c969438797273a101e94fa38d54ff6bd5903ef81`** |

NOACK Phase 1 history — 7 commits, clean tree:

```
c969438  phase1: audit documentation and Phase 1 report
442f086  phase1: scientific validation figures
9c32ae5  phase1: repository forensics and audit scripts
583771c  phase1: baseline tests including Vallado SGP4 verification vector
c8ff662  phase1: data layer - TLE ingestion, checksums, de-duplication, epoch selection
e21998e  phase1: orbital layer - time systems, frames, batch propagation
97cc8ca  phase1: scaffold NOACK package and provenance record
```

---

## 32. Phase 1 readiness score

### Definition of done

| Criterion | Status |
|---|---|
| Repository fully inspected | ✅ |
| Architecture mapped | ✅ `architecture.md` |
| Capability matrix created | ✅ 31 entries |
| Environment reproduced | ✅ Python 3.11.9 |
| Reference pipeline runs | ✅ end-to-end |
| Existing functionality reproduced | ✅ 2 configurations |
| Dataset audited | ✅ both datasets |
| Labels understood | ✅ **none exist** — established as fact |
| ML pipeline audited | ✅ |
| DDQL behaviour understood | ✅ 4 blockers identified |
| Orbital calculations audited | ✅ |
| Frames documented | ✅ TEME/ECEF/GCRF |
| Time systems documented | ✅ UTC/UT1/TT |
| Collision methodology audited | ✅ |
| Optimization methodology audited | ✅ |
| Existing tests executed | ✅ all 0 bytes — nothing to run |
| Baseline tests added | ✅ **42 passing** |
| Baseline metrics measured | ✅ |
| Claims independently investigated | ✅ 10 claims |
| Scientific visualizations produced | ✅ 7 figures |
| Performance bottlenecks profiled | ✅ |
| Python/C++ candidates identified | ✅ **C++ not justified** |
| TypeScript/WebGL architecture documented | ✅ |
| Licensing reviewed | ✅ **3 of 4 unlicensed** |
| KEEP/MODIFY/REPLACE/REMOVE matrix | ✅ |
| Limitations documented | ✅ §26–27 |
| Reproduction instructions | ✅ `baseline.md` |
| Git history clean | ✅ |
| Phase 1 report | ✅ this document |

**29 / 29 complete.**

### Score: **9 / 10**

**What earns it:** every claim tested against evidence rather than repeated;
every defect quantified rather than asserted; a working, tested foundation
validated against a published reference vector; a profiling error found and
corrected rather than shipped; C++ correctly declined on measurement.

**What holds back the tenth point:** three decisions remain open and are the
user's — NOACK's license, TLE data provenance, and whether SDARC remains "the
foundation" given that every scientific component classified REPLACE. Plus
TD-1 (Alpha-5), a real if small gap in NOACK's own ingestion.

### Recommendation

**Phase 1 is ready to close.**

Phase 2 should not begin until the three open decisions in §28 are made — in
particular the third, because it determines whether Phase 2 improves SDARC's
model or builds NOACK's first one.

**STOP. Awaiting explicit authorization for Phase 2.**
