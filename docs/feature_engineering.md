# Feature Engineering — Phase 2

## Principle

The brief (§20) forbids feeding raw TLE strings to a model. Every feature below
is a physical quantity derived through `sgp4`'s parser and converted into
meaningful units.

## The structural guarantee

`build_features()` takes **exactly three arguments**: one element set, one
scalar interval, and a checksum flag.

```python
def build_features(elements: ElementSet, dt_days: float, checksum_ok: bool) -> np.ndarray
```

It is *structurally incapable* of seeing the later element set, which is the
target. This is deliberate. Phase 1 found SDARC's frame defect survived because
nothing in the type system prevented it; the same lesson is applied here.
A test (`test_feature_builder_cannot_see_the_target`) pins the signature.

## Feature catalogue — 18 features, version `fv1`

### Temporal
| Feature | Rationale |
|---|---|
| `log10_dt_days` | Propagation interval. Expected dominant driver; **measured as such** (+0.166 dex permutation importance). |
| `dt_days` | Linear form, for tree splits at natural boundaries. |

### Orbital geometry
| Feature | Rationale |
|---|---|
| `sma_km` | Semi-major axis from Kozai mean motion via Kepler's third law, using the **WGS-72** μ that SGP4 is defined against. |
| `perigee_alt_km` | The physically correct drag driver — drag acts near perigee, not at mean altitude. |
| `apogee_alt_km` | Distinguishes circular from transfer orbits. |
| `mean_alt_km` | Retained as a coarse regime proxy. |
| `eccentricity` | Eccentric orbits sample very different atmospheric density per revolution. |
| `inclination_deg` | Regime and population proxy. Measured 2nd most important (+0.102). |
| `mean_motion_rev_day`, `period_min` | Alternative parameterisations of orbital energy. |
| `raan_deg`, `argp_deg` | Weak individually; retained because tree models can exploit orientation-dependent structure. |

### Drag and data quality
| Feature | Rationale |
|---|---|
| `bstar` | Signed SGP4 drag term. |
| `log10_abs_bstar` | Magnitude spans many decades; the log form is what matters. |
| `ndot` | First derivative of mean motion — direct decay-rate evidence. |
| `rev_number` | Revolutions elapsed; mission-age proxy. |
| `element_set_number` | Update-cadence / data-quality proxy. |
| `checksum_ok` | Data-integrity flag from ingestion. |

## Measured importance (permutation, MAE degradation in dex)

| Rank | Feature | Δ MAE |
|---|---|---|
| 1 | `log10_dt_days` | +0.1655 |
| 2 | `inclination_deg` | +0.1022 |
| 3 | `apogee_alt_km` | +0.0884 |
| 4 | `eccentricity` | +0.0746 |
| 5 | `ndot` | +0.0616 |
| 6 | `sma_km` | +0.0605 |
| 7 | `perigee_alt_km` | +0.0584 |
| 8 | `log10_abs_bstar` | +0.0367 |

**OBSERVATION.** The ordering is physically coherent: propagation interval first,
then orbital geometry, then explicit drag terms. This is evidence the model has
learned error-growth structure rather than an artefact.

**OBSERVATION.** Inclination ranking second is notable. It is almost certainly
acting as a population proxy — large sun-synchronous and Starlink-shell
populations share inclinations and share element-set quality. This is a real
signal but it is *not* a causal physical driver, and Phase 3 explainability
should test whether the model is relying on population identity.

## Versioning

`FEATURE_VERSION = "fv1"`. Feature order is frozen; stored model artifacts depend
on column order, so any change is a version bump recorded in the experiment
registry.
