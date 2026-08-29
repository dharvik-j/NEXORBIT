# Conjunction / Collision Audit

How SDARC @ `43f8115` defines and computes collision risk, and what is missing.

---

## What SDARC actually computes

All of it is `CollisionDetector.detect_collisions()`, 39 lines
(`src/core/collision_detector.py:26-64`):

```python
step_size = 10.0
t_steps = np.arange(0, t_climb, step_size)
for t in t_steps:
    rocket_pos = [eq['x'](t), eq['y'](t), eq['z'](t)]      # Earth-fixed, metres
    for sat in satellites:                                  # 59,557 records
        e, r, v = sat.sgp4(jd, fr)
        if e != 0: continue
        debris_pos = np.array(r) * 1000                     # TEME, metres
        distance = np.linalg.norm(rocket_pos - debris_pos) / 1000
        if distance < self.threshold_km:                    # 1.0 km
            collisions.append((t, tuple(debris_pos)))
```

**The definition in force is:** *a "collision" is any moment in a 10-second
sampling grid at which the Euclidean distance between a point on the rocket path
and a propagated catalogue object is below 1 km.*

---

## Terminology audit

| Term | Does SDARC compute it? | Notes |
|---|---|---|
| Screening threshold | **Yes** — 1.0 km, hardcoded default | `collision_detector.py:7` |
| Distance metric | **Yes** — Euclidean, but across mismatched frames | see `orbital_audit.md` O-1 |
| Miss distance | **No** | Only point-sample range on a coarse grid. True miss distance requires minimising range over continuous time. |
| Time of closest approach (TCA) | **No** | No minimisation of any kind. The reported `t` is whichever grid point happened to be sampled. |
| Relative velocity | **No** | SGP4 returns `v`; it is unpacked at line 54 and **never used**. |
| Encounter geometry | **No** | No B-plane, no approach angle, no crossing geometry. |
| Uncertainty / covariance | **No** | Nothing anywhere. TLEs carry no covariance. |
| Collision probability | **No** | Nor is the word used in the detector — correctly. |
| Risk score | **No** | The word "risk" does not appear in the core pipeline. |

**FACT.** SDARC computes a **deterministic threshold test**, not a probability.
The repository does not itself claim otherwise in code; the README's "95%+
accuracy" claim (see `claims_verification.md` C-1) is what oversteps.

**This distinction must be preserved in NOACK.** A thresholded range is a
*screening candidate*, never a "probability of collision". Pc requires a
combined covariance and an accepted method (Foster / Alfano / Chan). With
public TLEs — which ship no covariance — NOACK can honestly produce
**screening-grade candidate conjunctions** and nothing stronger.

---

## X-1 — Temporal sampling cannot resolve the threshold *(critical)*

**FACT.** Step size 10 s; threshold 1 km.

**FACT (measured).** A conjunction is detected only if a sample instant lands
inside the 1 km sphere. The time spent inside is `2·threshold / v_rel`:

| regime | v_rel (km/s) | travel per step | window (s) | duty cycle | **miss rate** |
|---|---|---|---|---|---|
| GEO orbital | 3.1 | 31 km | 0.645 | 6.45% | 93.6% |
| MEO orbital | 4.8 | 48 km | 0.417 | 4.17% | 95.8% |
| LEO orbital | 7.6 | 76 km | 0.263 | 2.63% | **97.4%** |
| LEO crossing | 10.7 | 107 km | 0.187 | 1.87% | 98.1% |
| LEO head-on | 15.2 | 152 km | 0.132 | 1.32% | **98.7%** |

**OBSERVATION.** Roughly 97–99% of genuine LEO close approaches are invisible to
this detector. Reliable detection needs a step of ~0.13 s — **76× finer** — or,
better, an analytic TCA search rather than a fixed grid.

**FACT.** On the default configuration `t_climb = 90.96 s`, giving **10 time
steps** for the entire ascent.

---

## X-2 — The screened population is 60% phantom

**FACT.** `load_tle_data()` (lines 16-24) constructs one `Satrec` per line pair
with no de-duplication.

**FACT (measured).** 59,557 records describe **24,907 distinct objects** — mean
2.39 records each. 35,727 of the screened "hazards" (60.1%) are duplicate copies
of objects already in the set, at slightly different epochs.

**OBSERVATION.** Any detection count is inflated, and the same physical object
can be reported as several independent threats.

---

## X-3 — Every TLE is propagated far outside its validity

**FACT.** `TimestampSelector` sets the default launch time to the **earliest**
epoch in the catalogue, then claims a 7-day validity window
(`timestamp_selector.py:10`).

**FACT (measured).** Catalogue epochs span 55.2 days (2025-01-16 → 2025-03-13).
At the default launch time:

- median propagation age: **−52.0 days** (i.e. SGP4 run *backwards*)
- within ±3 days: **0.00%**
- beyond ±7 days: **100.00%**

**OBSERVATION.** SGP4 along-track error grows roughly 1–3 km/day for LEO
objects. At 52 days that is ~52–157 km of position error against a 1 km
threshold — an independent order-of-magnitude failure, on top of O-1 and X-1.

---

## X-4 — The repository's own demonstration mode cannot demonstrate

**FACT.** `dummy_tle_generator.generate_dummy_tle()` claims to place debris
directly on the trajectory — guaranteed collisions by construction.

**FACT (measured, E3).** It produces **0 detections** out of 10 placed objects.

Why, in order of severity:

1. Emitted lines are **75 and 71 characters** against a 69-character spec, so
   every field after the first is misaligned.
2. The epoch field is malformed — `25016.0.889549` contains **two decimal
   points**. `sgp4` parses the record anyway.
3. `inc = degrees(arccos(z/r))` is the position vector's colatitude, not orbital
   inclination. `raan = degrees(arctan2(y, x))` is the position's longitude, not
   right ascension of the ascending node. An orbit with those elements does not
   pass through the intended point.
4. No checksum digit is computed.

**FACT.** It writes to `data/tle_data.txt` — the shared real catalogue — so
running the demo destroys the production input for every user, with a race
under `gunicorn --workers 2`.

---

## X-5 — Cost model

**FACT (measured).** Per screening call on the default configuration:
10 steps × 59,557 records = 595,570 SGP4 evaluations, **2.65 s** end-to-end,
of which **0.40 s** is re-parsing the entire catalogue — done on *every* call
(`collision_detector.py:28`).

**Inner-loop decomposition** (uninstrumented, 59,557 objects):

| variant | time |
|---|---|
| SGP4 only, scalar loop | 0.041 s |
| SGP4 + per-object `np.linalg.norm` | 0.216 s |
| **distance overhead** | **0.174 s — 81% of the loop** |
| fully vectorised equivalent | 0.026 s (**8.3×** faster) |

**OBSERVATION.** The physics is not the bottleneck. Per-object numpy calls in a
Python loop cost four times more than SGP4 itself.

---

## X-6 — Phase 4 scale is an algorithmic problem, not a language problem

**FACT (measured).** 24,907 distinct objects ⇒ **310,166,871 unique pairs** per
screening epoch. Propagation is cheap: all objects for a full day at 10 s
resolution is 215 M propagations ≈ 78 s vectorised. The **pair enumeration** is
the binding constraint.

**Phase 4 must therefore implement**, before any language change:

- apogee/perigee filtering (reject pairs whose radial shells never overlap)
- orbit-path filtering (Hoots-style geometric pre-screen)
- time filtering
- then TCA refinement only on surviving candidates

---

## Definitions NOACK will adopt (Phase 4)

| Quantity | Definition |
|---|---|
| Candidate conjunction | A pair whose minimum range over an interval falls below a stated screening volume, both states in a **declared common frame**. |
| TCA | The time minimising relative range, found by refinement — not by grid sampling. |
| Miss distance | Range at TCA. |
| Relative velocity | \|v₁ − v₂\| at TCA, in the same frame. |
| Screening-grade | Derived from public TLEs with no covariance. **Not** a probability. |
| Pc | Reserved. Not to be produced until a covariance model exists and its provenance is recorded. |

---

## Phase 1 status

**Not built.** Conjunction screening is deliberately out of Phase 1 scope.
Phase 1 delivers what screening depends on: correct states, in declared frames,
with honest epoch-validity reporting and a `FrameMismatchError` that makes the
central defect above impossible to express.
