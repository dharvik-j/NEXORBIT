# Visualization — Phase 2

Per brief §19, visualization expanded in Phase 2 **for model analysis only**.
These are diagnostics used to find problems, not decoration, and they are not
the future command centre.

## Tooling constraint

matplotlib remains unusable on this machine — a Windows Application Control
policy blocks `kiwisolver`'s `_cext` DLL (established in Phase 1). All figures
use **plotly + kaleido**, exported to PNG at 2× scale.

## Figures produced

| File | Panels | What it is for |
|---|---|---|
| `phase2_01_dataset.png` | target distribution · Δt distribution · regime counts | Dataset shape before modelling |
| `phase2_02_model_ladder.png` | MAE and factor error, both splits | The §11 question: does complexity pay? |
| `phase2_03_predictions.png` | predicted vs actual · residual vs actual · error distribution | Point-estimate quality and bias |
| `phase2_04_calibration.png` | coverage by magnitude · interval width · position within interval | Uncertainty honesty (§13) |
| `phase2_05_error_structure.png` | error by regime · residual vs Δt · permutation importance | Where the model fails and what it relies on |
| `phase2_06_anomaly.png` | Δa asymmetry · anomaly score · precision@k | Track B: physics rule vs learned detector |
| `phase2_07_maneuver.png` | Hohmann vs bi-elliptic · plane-change cost · avoidance ΔV vs lead time | Track D classical baselines |

## What the figures actually revealed

Three findings came out of plotting rather than out of the metrics table:

**1. The physics baseline is nearly worthless here** (`02`). Seeing the constant
and power-law bars at almost the same height made the point immediately: Δt
alone explains close to nothing, because Δt is narrowly distributed in this
corpus. The variance is between *objects*, not between *intervals*.

**2. There is a noise floor at small residuals** (`03`). The predicted-vs-actual
scatter fans out sharply at the low end. That is element-set fit noise, not
model failure — and it explains why MAE is *worst* in the shortest Δt band.

**3. Under-coverage is symmetric** (`04`). 6.8% below and 7.8% above the interval
is a global width problem, not a skew — which points at conformal recalibration
rather than an asymmetric fix. That diagnosis came from the "position within
interval" panel, not from the coverage number alone.

## Convention

- Colour-blind-safe palette; red reserved for reference lines and thresholds.
- Every subtitle states `n` and the split used.
- Log axes are binned in log space explicitly (a Phase 1 lesson — plotly bins
  linearly and silently produces an empty histogram on a log axis).
- Small-`n` groups always carry their count in the label.

## Not built

Per brief §26: no 3D globe, no WebGL, no React, no live data view. Training-curve
plots were not produced because the selected models are tree ensembles fitted in
one call — there is no per-epoch curve to draw, and inventing one would be
decoration.
