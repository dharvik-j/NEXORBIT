# PHASE 4 — REAL ORBITAL INTELLIGENCE REPORT

**Phase:** 4 · **Foundation:** Phase 3 @ `f881f5f` · **Date:** 2026-08-29
**Tests:** 201 passing (42 + 48 + 35 + 76)

---

## 1. Live data source

**CelesTrak**, free, no API key, no paid service (brief §21).

| Source | Format | Supplies |
|---|---|---|
| CelesTrak GP | OMM/JSON | orbital elements, 14 groups |
| CelesTrak SATCAT | CSV, 70,472 rows | object type, ops status, owner, RCS |

OMM carries elements but **not object type**; SATCAT is joined on NORAD id to
supply it. Everything is cached to disk on fetch, and the cache is a first-class
provider — the system runs fully offline, and no test needs network access.

**Measured ingestion:** 31,845 raw records → **19,141 distinct objects** after
de-duplication (12,704 duplicates dropped), 14/14 groups, 68.8 s including SATCAT.

## 2. Data schema and provenance

`SpaceObject` normalises every source. Provenance is a required field, never
optional:

```
source · source_url · source_timestamp · ingestion_timestamp
data_format · from_cache · notes
```

**Nothing is fabricated.** Where SATCAT has no row the type is `UNKNOWN` and the
count is reported. Rejections are counted by reason, never silently dropped.

**OMM → TLE conversion.** Records are rendered as canonical 69-character TLEs
rather than adding a second element path, so exactly **one** propagation route
exists through the Phase 1 engine. Verified by propagation: the ISS round-trips
to 420.4 km altitude at 7.660 km/s, SGP4 error 0, and both checksums validate.

### Freshness thresholds — derived, not chosen

| Band | Age | Basis |
|---|---|---|
| FRESH | ≤ 3 d | nominal SGP4 validity; Phase 1 measured 1–3 km/day along-track growth |
| AGING | ≤ 7 d | still used operationally; error ~10–30 km |
| STALE | ≤ 30 d | beyond useful validity |
| INVALID | > 30 d, or unpropagatable | |

**Measured on the live catalogue:** FRESH 30,993 · AGING 610 · STALE 242.

A 1 km conjunction threshold sits *below* the FRESH-band error, which is why
every screening distance is reported with its data age attached.

## 3. Propagation architecture

Unchanged canonical engine: **SGP4 (sgp4 2.27, Vallado reference port)**, validated
in Phase 1 against the published verification vector. Frames and time systems are
enforced by the Phase 1 `StateVector`/`Frame` types; nothing in Phase 4 mixes frames.

All conjunction geometry is computed in **TEME**, the frame SGP4 natively returns,
so no conversion is applied and none can be omitted. `frame` is a required field
on every event.

**Phase 1 finding O-3 recurred on live data.** SGP4 returns non-finite positions
with error code 0. The pipeline therefore validates the *state* — finite, radius
in (6,400, 100,000) km — not the error code, and reports the count.

## 4. Orbital regime classification

From elements, never from names (brief §6). Thresholds documented in
`noack/orbital/regimes.py`.

| Regime | n | | Sub-class | n |
|---|---|---|---|---|
| LEO | 17,898 | | POLAR | 6,676 |
| GEO | 552 | | SUN_SYNCHRONOUS_LIKE | 5,391 |
| HEO | 469 | | DECAYING | 527 |
| MEO | 210 | | HIGHLY_ECCENTRIC | 480 |
| OTHER | 12 | | | |

GEO requires period within 1% of a sidereal day **and** low inclination **and**
low eccentricity — the period test alone would misclassify every GTO, which a
test pins. Sun-synchronous is named "-like" because matching the inclination band
is necessary but not sufficient; it is a candidate flag, not a claim.

**Major-object verification** (identity metadata is separate; position is always
derived from current elements, never stored):

| NORAD | Name | Regime | Altitude | Inclination |
|---|---|---|---|---|
| 25544 | ISS (ZARYA) | LEO | 416.4–423.3 km | 51.6° |
| 20580 | HST | LEO | 470.2–472.5 km | 28.5° |
| 48274 | CSS (TIANHE) | LEO | 388.2–390.7 km | 41.5° |
| 43013 | NOAA 20 (JPSS-1) | LEO | 825.6–828.4 km | 98.8° |

All match published values.

## 5. Conjunction methodology

### Screening algorithm — three approaches measured, best kept

On the real 19,141-object catalogue (**183,179,370** possible pairs):

| Method | Rejected | Candidates |
|---|---|---|
| shell overlap (apogee/perigee) | 62.0% | 69,554,168 |
| + orbit-path (mutual node) | 74.0% | 47,791,969 |
| **spatio-temporal index** | **98.7%** | **469,802** |

**The geometric filters are correct but weak, for a physical reason:** LEO is
crowded, so most shell-sharing orbit paths genuinely do pass within tens of km
somewhere. What eliminates pairs is **time** — both objects must be at the
crossing point together. Indexing position per coarse epoch (cKDTree) tests space
and time at once, and wins by two orders of magnitude.

The geometric filters are retained as documented, cheaper alternatives.

**The screening radius is derived, not chosen.** At up to 15.6 km/s closing speed
(head-on LEO), a pair inside the threshold at some instant is never further than
`v·dt/2 + threshold` at the nearest coarse sample. Querying that radius cannot
miss an encounter — this is what stops Phase 1's aliasing failure returning.

### TCA refinement

Phase 1 measured what coarse sampling costs: 10 s steps against a 1 km threshold
detect **2.6%** of LEO conjunctions.

**The obvious fix was implemented, measured, and rejected.** Sizing the step so an
object cannot cross the threshold between samples gives 0.16 s, which over a
24-hour window is 540,000 samples per pair — about **8 billion propagations** for
a realistic candidate set. Infeasible, and unnecessary.

The coarse pass does not need to resolve the crossing; it needs to **bracket the
minimum**, and minima are separated by the synodic period, not the crossing time.
Coarse scan locates local minima; golden-section search refines to sub-second TCA
in ~25 evaluations.

**Validated against analytic scenarios:** a straight-line crossing recovers its
known TCA to 0.5 s and miss distance to 1 metre; constant separation returns
exactly the separation; refinement always beats the coarse sampled minimum.

### Event schema

`ConjunctionEvent`, version `conjunction-event-v1`. Every field has a defined
meaning: identities with type/status/regime/age/freshness/source, TCA, miss
distance, relative velocity, encounter angle, both state vectors, frame, ML
uncertainty with its calibrated interval, screening risk with its factors, and
the screening and propagation methods used.

## 6. Performance benchmarks

Measured on one laptop, 1-hour window, 10 s coarse step, 5 km threshold:

| objects | pairs | candidates | reduction | refined | events | prop | index | refine | total | peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 4,950 | 10 | 495× | 10 | 0 | 0.0 | 0.1 | 0.0 | 0.1 s | 1 |
| 1,000 | 499,500 | 942 | 530× | 942 | 4 | 0.1 | 0.3 | 1.0 | 1.5 s | 13 |
| 5,000 | 12,497,500 | 21,724 | 575× | 21,724 | 135 | 0.6 | 4.4 | 25.3 | 30.3 s | 69 |
| 10,000 | 49,995,000 | 87,239 | 573× | 87,239 | 498 | 1.1 | 16.1 | 99.4 | 116.7 s | 146 |

**Scaling exponent 1.60** (quadratic would be 2.0). **Peak 146 MB at 10,000
objects** — a 16–32 GB laptop is nowhere near memory-bound.

**TCA refinement dominates** (85.2% of runtime at 10,000 objects). The spatial
index is 13.8%; propagation is **0.9%**. Refinement is the first genuine
acceleration target, and it is currently a Python
loop over pairs — vectorising it is free before any language change is considered.

### Full-catalogue run — 19,141 objects, 2-hour window, 5 km threshold

| stage | value |
|---|---|
| coarse grid | 720 epochs @ 10 s, screening radius 83.0 km |
| pairs | 183,179,370 → **469,473 candidates** (99.744% rejected, **390×**) |
| **events found** | **2,620** |
| propagate / index / refine / ML | 3.9 s / 106.6 s / 8,297.5 s / 393.1 s |
| total | 8,801 s (2.4 h), peak **362 MB** |
| invalid states filtered | 321,120 |

**Refinement is 94% of that run.** It is an unvectorised Python loop over 469,473
pairs — the single acceleration target, and an algorithmic one.

Event statistics: miss distance p5 1.019 / p50 3.643 / p95 4.896 km; relative
velocity p5 0.877 / p50 10.452 / p95 14.750 km/s; ML uncertainty p5 0.051 /
p50 0.891 / p95 3.157 km.

**Highest-ranked event:**

```
LEMUR-2-GREENBERG  /  STARLINK-32002      2026-08-29 14:43:07
miss 1.317 km | v_rel 14.750 km/s | encounter angle 150.3 deg
predicted uncertainty 9.18 km | screening_risk 0.7703
  = consequence 1.00 x freshness 0.98 x proximity 0.95
    x energy 0.95 x uncertainty 0.87
TCA refined in 16 evaluations from a 10 s coarse step
```

Two real, named, operational LEO payloads in a near-head-on crossing. **Its
predicted propagation uncertainty (9.18 km) is seven times its miss distance
(1.317 km)** — the clearest possible statement of why this output is a screening
indicator and not a probability.

## 7. ML integration

Phase 3's model is connected exactly as the brief specifies:

```
orbital engine -> derived features -> Phase 3 model -> calibrated interval -> event
```

Gradient boosting + normalised split conformal, trained on 13,029 pairs and
calibrated on 6,819 held-out pairs. For each event, each object's propagation
uncertainty is predicted at the actual TCA horizon; the two are combined in
quadrature as independent errors.

**The dependency never reverses.** `noack.ml` imports neither `noack.orbital` nor
`noack.conjunction`; those layers never import `noack.ml`. Only the pipeline —
orchestration — imports both. Tests enforce both directions.

## 8. Threat ranking methodology

`screening_risk` is the **product** of five bounded, individually interpretable
factors, not a hand-weighted sum:

| Factor | Meaning |
|---|---|
| proximity | `exp(−miss / 25 km)` |
| energy | closing speed relative to head-on LEO |
| uncertainty | `unc / (unc + miss)` — how much predicted error blurs the miss |
| freshness | element age; the worse of the two governs |
| consequence | object class and ops status |

A product is the honest combiner: these are closer to independent gates than
additive contributions. A huge miss distance is not dangerous however fresh the
data, and a sum would let one strong factor mask that.

**Every factor is returned alongside the composite**, so a user can always see
why one event outranks another. `explain()` renders it.

## 9. Why this is NOT collision probability

Public element sets carry **no covariance**. The system therefore does not compute
operational collision probability, and **nothing is named as if it did** — a test
asserts no event field is called `probability`, `pc`, or similar.

What is produced:

```
physical miss distance + relative velocity + ML-estimated propagation
uncertainty + data freshness  =  screening risk indicator
```

This limitation is permanent until covariance data or precise ephemerides exist.

## 10. Debris handling

Explicitly supported and differentiated: PAYLOAD / ROCKET_BODY / DEBRIS /
UNKNOWN, with ops status distinguishing active from inactive spacecraft. The
consequence factor weights them differently, with a floor well above zero for
debris-on-debris — those events still generate fragments.

**Live catalogue composition:** PAYLOAD 29,175 · DEBRIS 2,650 · ROCKET_BODY 12 ·
UNKNOWN 8 (before de-duplication). The debris share is low because the fetched GP
groups are operationally focused; broader debris groups exist and the provider
abstraction accepts them without code change.

## 11. Scenario infrastructure

Perturbations are applied in the **RSW frame** (radial / along-track /
cross-track), where manoeuvres and orbital errors are physically meaningful, then
rotated into the inertial frame. Supported: ΔV on any axis, position error on any
axis.

Every parameter is labelled **PHYSICAL_INPUT** or **SCENARIO_ASSUMPTION**, so a
downstream report can state which inputs were real and which were chosen.

**Cascade foundation.** `FragmentationModel` generates a fragment cloud so the
conjunction machinery can be exercised at scale. It is **explicitly not the NASA
standard breakup model** and says so in its docstring; any claim about real
fragment yield or size distribution would need that model.

**Launch/insertion foundation.** `InsertionState` is a state contract only —
epoch, position, velocity, frame, plus specific energy and a bound/unbound test.
Phase 6 will animate *from* it using the same orbital engine, never a second fake
physics path.

## 12. Limitations

1. **No covariance, therefore no collision probability.** Permanent until precise
   ephemerides or operator CDMs exist. (§9)
2. **The ML uncertainty is a TLE-to-TLE consistency proxy**, not true position
   error and not a covariance matrix — Phase 2 L-1/L-2 carried forward unchanged.
   It has no directional structure, while real TLE error is strongly along-track.
3. **Screening is two-body geometry over a short window.** Perturbation drift over
   the window is absorbed by a pad, not modelled.
4. **The fetched catalogue is operationally focused**, so debris is
   under-represented relative to the full ~35,800-object debris population.
5. **TCA refinement is the bottleneck** (85% of runtime) and is not yet vectorised.
6. **Conditional coverage of the ML interval is uneven** (Phase 3 P3-1), and the
   1–7 day horizon under-covers at 86.2% — relevant because screening horizons
   fall in that band.
7. **Data provenance of the Phase 2/3 training corpus is still unrecorded**
   (Phase 1 L-7). Live Phase 4 data now *has* full provenance; the training data
   does not.

## 13. Scientific confidence

**MEDIUM–HIGH for the orbital pipeline, MEDIUM for the risk output.**

*Higher than Phase 3 for the physics:* the propagation, frames, regimes, and TCA
refinement are validated against analytic scenarios and published object
parameters; the screening reduction is measured, not asserted; two real bugs were
found by tests and fixed.

*Still MEDIUM for risk:* the uncertainty input remains a proxy, there is no
covariance, and the composite indicator — while transparent and decomposable —
has not been validated against any external conjunction dataset, because none is
available here.

## 14. Phase 5 prerequisites

1. **NOACK's license** — open since Phase 1. Still the user's decision.
2. **Training-data provenance** — Phase 4 data has it; Phase 2/3 data does not.
3. **Covariance or precise ephemerides** — the only route to real Pc, and the
   ceiling on everything above.
4. **Vectorised TCA refinement** — 85% of runtime; free in Python before any C++.
5. **Broader debris catalogue** — the current groups under-represent debris,
   which matters for ADR target selection.
6. **A validated breakup model** if cascade work is to make physical claims.
7. **Secondary-risk screening** — Phase 5 must re-screen post-manoeuvre states;
   the pipeline supports it but nothing calls it yet.

**C++ still not justified.** Propagation is 0.9% of runtime at ~4M states/s
vectorised. The bottleneck is an unvectorised Python loop — an algorithmic fix,
exactly as Phases 1–3 concluded.
