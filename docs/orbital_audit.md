# Orbital Mechanics Audit

Audit of every orbital calculation in SDARC @ `43f8115`.

Each finding is marked **FACT** (measured or read directly from source),
**OBSERVATION** (inference from evidence), **ASSUMPTION**, or **LIMITATION**.

---

## Summary of the propagation stack as found

| Property | Value | Source |
|---|---|---|
| Propagator | SGP4 via `sgp4` 2.24+ (Vallado C++ port) | `collision_detector.py:4` |
| Orbital representation | TLE mean elements | `inputs/tle_raw.txt` |
| Debris output frame | **TEME** (undocumented in code) | `Satrec.sgp4()` contract |
| Rocket position frame | **Earth-fixed** (undocumented) | `trajectory_calculator.py:31-33` |
| Time system | naive `datetime`, treated as UTC | `timestamp_selector.py`, `collision_detector.py:36` |
| Position units | metres (rocket), km→m converted (debris) | `collision_detector.py:57` |
| Velocity | **never used** | — |
| Perturbations | SGP4 internal only; none in the rocket model | — |
| Earth model | sphere, R = 6,371 km | `trajectory_calculator.py:9` |

---

## O-1 — Reference frames are mixed without conversion *(critical)*

**FACT.** SGP4 returns position in **TEME** (True Equator, Mean Equinox), a
quasi-inertial frame that does not rotate with the Earth.

**FACT.** `trajectory_calculator.py:31-33` builds the rocket's initial position
directly from geodetic latitude and longitude:

```python
x0 = self.R * np.cos(np.radians(lat0)) * np.cos(np.radians(lon0))
y0 = self.R * np.cos(np.radians(lat0)) * np.sin(np.radians(lon0))
z0 = self.R * np.sin(np.radians(lat0))
```

This is an **Earth-fixed** position: it rotates with the planet.

**FACT.** `collision_detector.py:58` subtracts them directly:

```python
debris_pos = np.array(r) * 1000          # TEME
distance = np.linalg.norm(rocket_pos - debris_pos) / 1000   # ECEF − TEME
```

The rotation between the two frames — Greenwich Mean Sidereal Time — is never
computed anywhere in the repository.

**Measured consequence** (`audit_frames.py`, n = 24,640 objects, epoch
2025-01-16 21:19:17 UTC, GMST = 76.3808°):

| statistic | \|r_TEME − r_ECEF\| |
|---|---|
| minimum | 64 km |
| median | **7,319 km** |
| p95 | 51,781 km |
| maximum | 104,442 km |

Against a **1.0 km** detection threshold. **100% of catalogue objects exceed the
threshold from frame mismatch alone.**

**The sharper measurement.** Comparing screening *outputs* rather than positions
(`foundation_demo.py`): distance from the launch site to every catalogue object,
computed correctly (TEME↔TEME) versus SDARC's way (ECEF vs TEME):

| threshold | correct | SDARC | objects in common |
|---|---|---|---|
| 1,000 km | 72 | 72 | **0** |
| 2,000 km | 454 | 424 | **0** |
| 5,000 km | 2,710 | 2,935 | 702 (Jaccard 0.14) |

**OBSERVATION.** SDARC returns a plausible *count* containing entirely the wrong
*objects*. This is the most dangerous class of failure: nothing crashes, the
output looks reasonable, and it is uncorrelated with reality.

---

## O-2 — Time systems are undocumented and lossy

**FACT.** All datetimes in SDARC are timezone-naive. `collision_detector.py:36`
passes them to `sgp4.api.jday` as if UTC, without ever recording that assumption.

**FACT.** Sub-second precision is discarded — `timestamp.second` is passed as an
integer, and the TLE epoch parser reconstructs a `datetime` from a day fraction
without microseconds.

**FACT.** `timestamp_selector.py:28` derives the year as:

```python
year = int(f"20{str(int(epoch_float))[:2]}")
```

This hardcodes the 21st century. The TLE format specifies 57–99 → 1957–1999.
Every pre-2000 object is placed 100 years late.

**LIMITATION (accepted for Phase 1).** UT1−UTC (|DUT1| < 0.9 s) is not modelled.
At the equator that is up to ~0.4 km of Earth rotation — small against SGP4's own
error, but not against a 1 km threshold. `noack.orbital.timescales` keeps UTC and
UT1 distinct so a future phase can supply real IERS values without reworking
call sites.

---

## O-3 — SGP4 error handling is insufficient

**FACT.** `collision_detector.py:55` treats `e != 0` as the only failure mode.

**FACT (measured).** Error code 0 is necessary but not sufficient. Of 24,657
successfully propagated objects, **17 return code 0 with a physically impossible
radius**; the worst is 6.1 × 10¹³ km — roughly 6.5 light-years. SDARC accepts all
of them as valid debris positions.

**Additional measured rejections** the stricter NOACK propagator surfaces
(23,720 objects at the same epoch):

| reason | count |
|---|---|
| mean eccentricity outside [0, 1) | 128 |
| `mrt < 1.0` (object has decayed) | 118 |
| semi-latus rectum < 0 | 3 |
| error code 0 but radius implausible | 4 |

---

## O-4 — Earth model is inconsistent with the propagator

**FACT.** SDARC uses a sphere of radius 6,371 km (`trajectory_calculator.py:9`).
SGP4's internal model is WGS-72, equatorial radius 6,378.135 km.

**OBSERVATION.** Using a mean spherical radius to place a ground site, then
comparing against states built on an equatorial ellipsoid radius, introduces up
to ~21 km of error at the poles before any frame error is considered. Minor
relative to O-1, but it compounds.

`noack.orbital.frames.geodetic_to_ecef` uses the WGS-84 ellipsoid.

---

## O-5 — The rocket trajectory model is not physically valid

Detailed in `optimization_audit.md`; summarised here because it is orbital
mechanics. **FACT**, from source and from execution:

1. `accel()` and `mass()` implement a variable-mass rocket, but `position()`
   only ever evaluates `accel(0, R)` — **constant acceleration**. The rocket
   equation is decorative.
2. Post-burn gravity is `{'x': 0, 'y': 0, 'z': -GM/r²}` — gravity acts **only
   along the ECEF polar axis**, which is not "down" anywhere except the poles.
3. Gravity direction uses the **initial** `x0/y0/z0`, frozen at the launch site.
4. `z_target()` solves for the **z-coordinate** equal to `R + altitude`, not the
   orbital radius. Measured: a requested 500 km orbit terminates at a true
   altitude of **5,611 km**.
5. After `t_climb` the "orbit" is `z = const` with `x, y` advancing linearly —
   a straight line, not an orbit.
6. `position()` uses `eval(f"{axis}0 + 0.5 * a0 * t**2")` where a dict lookup
   would do.

**Measured output** (Electron → requested 500 km LEO):

| quantity | SDARC | physical reality |
|---|---|---|
| time to orbit | 90.96 s | ~500 s |
| reported path length | 16,957 km | — |
| ⇒ mean speed | **186 km/s** | 7.6 km/s |
| peak radial speed | 320 km/s | — |
| final true altitude | 5,611 km | 500 km requested |

A second configuration (Nuri → 800 km) yields `t_climb = 58 s` against
`burn_time = 145 s` — the vehicle reaches its target before the engine stops.

**Root cause of the accelerations:** `rocket_parameters.csv` `Mass_kg` holds
payload-scale values. Electron: 934,000 N ÷ 225 kg = 4,151 m/s² ≈ **423 g**.

---

## What Phase 1 built in response

`noack.orbital` — a minimal, tested core:

| module | responsibility |
|---|---|
| `timescales.py` | UTC-aware Julian dates preserving sub-second precision; GMST (IAU-82 / Vallado Alg. 15); correct two-digit-year TLE epochs |
| `frames.py` | `Frame` enum; `StateVector` that carries its frame; TEME↔ECEF with the velocity transport term; WGS-84 geodetic→ECEF; `FrameMismatchError` on any cross-frame operation |
| `propagation.py` | Batch SGP4 with Satrec built once; validity checks beyond the error code; provenance on every state |

**Validation.** 42 tests pass, including SDARC's missing baseline: the Vallado
published verification vector for object 00005, reproduced through NOACK's own
epoch parsing and Julian-date conversion to within 1e-3 km / 1e-6 km s⁻¹.

**Scope note.** Phase 1 stops at *correct states in declared frames*.
Conjunction geometry, TCA refinement and covariance are Phase 4.
