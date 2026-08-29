# Experiment Tracking — Phase 2

## Rule

No mystery models. No `final_model_v7_really_final.pkl`. Every run writes a JSON
record to `outputs/experiments/` keyed by a deterministic id.

## Record schema

`noack.ml.registry.ExperimentRecord` captures:

| Field | Purpose |
|---|---|
| `experiment_id` | `{task}__{model}__{split}__seed{n}` — deterministic; a rerun overwrites rather than accumulating near-duplicates |
| `task`, `model_type` | what was solved, with what |
| `dataset_version`, `feature_version` | `ds1` / `fv1` — bumped on any change to construction or feature order |
| `split_kind`, `seed` | reproducibility of the partition |
| `hyperparameters` | full `get_params()` for sklearn estimators |
| `metrics` | the complete metric dataclass, not a selected headline |
| `n_train`, `n_test` | fold sizes |
| `train_seconds`, `inference_seconds` | measured, not estimated |
| `git_commit` | resolved at write time |
| `libraries` | python, numpy, scikit-learn, sgp4 versions |
| `platform` | OS and CPU string |
| `created_utc` | timestamp |

## Reproducibility

Fixed seed `20260829` throughout.

**Measured caveat, worth recording:** `RandomForestRegressor` with `n_jobs=-1` is
**not bit-exact** across repeated `predict()` calls — thread-parallel tree
aggregation varies the float summation order. Measured max difference: **3.33e-16**
(one ULP). With `n_jobs=1` the result is bit-identical.

Consequence: benchmarks are reproducible to ~1e-12, not to the bit. The test
suite asserts `allclose(atol=1e-12)` for the ensembles and bit-exactness for the
single-threaded case, so the guarantee is encoded rather than assumed.

## Environment

| Component | Version |
|---|---|
| Python | 3.11.9 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| pandas | 3.0.5 |
| scikit-learn | **1.9.0** (added in Phase 2) |
| sgp4 | 2.27 |
| plotly / kaleido | 7.0.0 / latest |

No GPU was used. All models are CPU tree ensembles; the largest fit takes 2.5 s.
GPU acceleration would not help this workload (brief §18) — there is no neural
model and no batch large enough to amortise transfer cost.
