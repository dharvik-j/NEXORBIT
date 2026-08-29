# ML Architecture — Phase 2

## The non-negotiable separation (brief §3)

```
ORBITAL PHYSICS → CANONICAL STATE → DERIVED FEATURES → ML MODEL → INTELLIGENCE OUTPUT
  noack.orbital                      noack.ml.features   noack.ml.models
                                     noack.ml.dataset    noack.ml.anomaly (detector)
                                     noack.ml.anomaly (deltas)
```

The boundary is **not** "no ML file may touch physics" — the derived-features
stage necessarily does. The rule that must hold is:

> The **learning layer** never reaches back to the orbital engine, and sees
> nothing but plain arrays.

| Layer | Modules | Physics-aware? |
|---|---|---|
| construction | `dataset.py`, `features.py`, `anomaly.build_deltas` | **Yes, by design** — consumes element sets |
| learning | `models.py`, `evaluation.py`, `splits.py` | **No — enforced by test** |

`TestPhysicsBoundary::test_learning_layer_is_physics_free` asserts that
`models`, `evaluation`, and `splits` contain no reference to `sgp4`,
`Sgp4Propagator`, or `noack.orbital`. A future change that pulls propagation
into a model fails the suite.

## Module map

```
noack/ml/
├── features.py     ElementSet, build_features()  — 18 features, version fv1
├── dataset.py      ResidualDataset, build()      — Track A target construction
├── splits.py       grouped / temporal, check_leakage()
├── models.py       baseline ladder + QuantileEnsemble
├── evaluation.py   metrics in log AND physical units, interval calibration
├── anomaly.py      Track B — element deltas, physics rule, IsolationDetector
├── maneuver.py     Track D — classical impulsive ΔV baselines
└── registry.py     ExperimentRecord — reproducibility
```

## Output interface (brief §22)

`QuantileEnsemble.predict_interval()` returns `(lower, median, upper)` rather
than a bare point estimate, because a predicted error magnitude without a range
is not a usable uncertainty output.

```python
lower, median, upper = model.predict_interval(X)   # log10(km)
```

Deliberately **not** coupled to any UI. Phase 3 will wrap this into the fuller
structure the brief sketches (prediction / uncertainty / confidence / anomaly
score / threat score / explanation metadata / model version); the registry
already records model and data versions so that wrapper has something truthful
to report.

## What Phase 2 preserved for Phase 3 (brief §14)

Full XAI is Phase 3. Phase 2 keeps what Phase 3 needs:

| Requirement | Where it lives |
|---|---|
| model version | `ExperimentRecord.experiment_id` + `git_commit` |
| data version | `dataset_version` (`ds1`) |
| feature version | `feature_version` (`fv1`), frozen column order |
| object identity | `ResidualDataset.norad_ids` |
| epoch / time window | `ResidualDataset.epoch_t1` |
| input features | `ResidualDataset.X`, names in `FEATURE_NAMES` |
| output | metrics dataclasses, serialised in full |
| feature attribution | `evaluation.permutation_importance()` — model-agnostic, so SHAP can be added alongside rather than replacing it |

No large XAI interface was built, per the brief's instruction not to spend
Phase 2 on it.
