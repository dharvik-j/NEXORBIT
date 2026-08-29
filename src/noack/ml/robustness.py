"""Robustness stress testing — measure degradation, do not assert it works.

Each stressor perturbs the TEST features only. The model and its calibration are
never refitted, because that is the deployed condition: a model in service meets
degraded input without warning.

Reported as degradation relative to the clean baseline, since an absolute MAE
under stress says nothing without the reference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

import numpy as np


class PointPredictor(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class StressResult:
    condition: str
    baseline_mae: float
    stressed_mae: float
    n: int
    coverage: Optional[float] = None

    @property
    def degradation(self) -> float:
        return (self.stressed_mae - self.baseline_mae) / self.baseline_mae

    def line(self) -> str:
        cov = f"{self.coverage:>9.1%}" if self.coverage is not None else f"{'—':>9}"
        return (f"{self.condition:<34} {self.baseline_mae:>9.4f} "
                f"{self.stressed_mae:>9.4f} {self.degradation:>+11.1%} {cov}")


# --------------------------------------------------------------------------
# Stressors. Each returns a perturbed copy of X.
# --------------------------------------------------------------------------

def gaussian_noise(X: np.ndarray, cols: Sequence[int], rel_sigma: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Multiplicative noise proportional to each column's own scale."""
    Xp = X.copy()
    for j in cols:
        scale = np.std(X[:, j])
        if scale > 0:
            Xp[:, j] = X[:, j] + rng.normal(0.0, rel_sigma * scale, X.shape[0])
    return Xp


def drop_feature(X: np.ndarray, col: int, fill: float) -> np.ndarray:
    """Simulate a missing feature by replacing it with a constant.

    Tree ensembles in scikit-learn cannot consume NaN (HistGradientBoosting can,
    RandomForest cannot), so 'missing' is represented the way a real pipeline
    would have to handle it: imputed with the training median.
    """
    Xp = X.copy()
    Xp[:, col] = fill
    return Xp


def scale_feature(X: np.ndarray, col: int, factor: float) -> np.ndarray:
    Xp = X.copy()
    Xp[:, col] = X[:, col] * factor
    return Xp


def run_matrix(model: PointPredictor, X: np.ndarray, y: np.ndarray,
               feature_names: Sequence[str], *,
               train_medians: np.ndarray,
               seed: int = 20260829,
               conformal=None) -> list[StressResult]:
    """Standard stress battery. Returns one row per condition."""
    rng = np.random.default_rng(seed)
    idx = {n: i for i, n in enumerate(feature_names)}

    def mae(Xp: np.ndarray) -> float:
        return float(np.abs(model.predict(Xp) - y).mean())

    def cov(Xp: np.ndarray) -> Optional[float]:
        if conformal is None:
            return None
        lo, _, hi = conformal.interval(Xp, model, nominal=0.90)
        return float(((y >= lo) & (y <= hi)).mean())

    base = mae(X)
    results = [StressResult("clean baseline", base, base, len(y), cov(X))]

    numeric = [i for i, n in enumerate(feature_names) if n != "checksum_ok"]
    for sigma in (0.01, 0.05, 0.10, 0.25):
        Xp = gaussian_noise(X, numeric, sigma, rng)
        results.append(StressResult(f"noise, all features {sigma:.0%}",
                                    base, mae(Xp), len(y), cov(Xp)))

    for name in ("log10_dt_days", "bstar", "perigee_alt_km", "inclination_deg"):
        if name in idx:
            Xp = gaussian_noise(X, [idx[name]], 0.10, rng)
            results.append(StressResult(f"noise 10% on {name}",
                                        base, mae(Xp), len(y), cov(Xp)))

    for name in ("bstar", "inclination_deg", "perigee_alt_km", "log10_abs_bstar",
                 "element_set_number"):
        if name in idx:
            j = idx[name]
            Xp = drop_feature(X, j, float(train_medians[j]))
            results.append(StressResult(f"missing: {name}",
                                        base, mae(Xp), len(y), cov(Xp)))

    for name, factor, label in (("bstar", 10.0, "B* x10 (extreme drag)"),
                                ("bstar", 0.1, "B* x0.1 (near-zero drag)"),
                                ("eccentricity", 3.0, "eccentricity x3")):
        if name in idx:
            Xp = scale_feature(X, idx[name], factor)
            results.append(StressResult(label, base, mae(Xp), len(y), cov(Xp)))

    return results


def horizon_extrapolation(model: PointPredictor, X: np.ndarray, y: np.ndarray,
                          feature_names: Sequence[str],
                          edges: Sequence[float] = (0, 0.25, 0.5, 1.0, 2.0, 7.0),
                          min_count: int = 20) -> list[tuple[str, int, float]]:
    """MAE by propagation horizon — where does extrapolation start to hurt?"""
    j = list(feature_names).index("dt_days")
    dt = X[:, j]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dt >= lo) & (dt < hi)
        if int(m.sum()) >= min_count:
            out.append((f"{lo:g}-{hi:g} d", int(m.sum()),
                        float(np.abs(model.predict(X[m]) - y[m]).mean())))
    return out
