"""Explainability for the residual model — model-agnostic, no new dependencies.

WHY NOT SHAP  (brief §6)
    SHAP was considered and not adopted. For a random forest on 18 low-dimensional
    tabular features, permutation importance plus partial dependence answers the
    same questions — what does the model rely on, and in which direction — without
    adding a dependency, and both are model-agnostic so the whole Phase 2 ladder
    stays comparable on one scale. SHAP's advantage is per-prediction additive
    attribution; `local_contributions` below supplies a defensible version of that
    by direct perturbation. If Phase 4 introduces a model where interactions
    genuinely matter, revisit.

BOUNDARY
    This module never imports the orbital layer. It sees arrays and feature names.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

import numpy as np


class PointPredictor(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class PartialDependence:
    feature: str
    grid: np.ndarray
    mean_prediction: np.ndarray

    @property
    def swing(self) -> float:
        """Total effect size in dex across the observed range."""
        return float(self.mean_prediction.max() - self.mean_prediction.min())

    @property
    def direction(self) -> str:
        d = self.mean_prediction[-1] - self.mean_prediction[0]
        if abs(d) < 0.02:
            return "flat"
        return "increasing" if d > 0 else "decreasing"


def partial_dependence(model: PointPredictor, X: np.ndarray, feature_index: int,
                       feature_name: str, *, n_grid: int = 20,
                       n_sample: int = 2000, seed: int = 20260829
                       ) -> PartialDependence:
    """1-D partial dependence: average prediction as one feature is swept.

    Subsamples rows because the cost is O(n_grid x n_sample) model calls.
    """
    rng = np.random.default_rng(seed)
    if X.shape[0] > n_sample:
        X = X[rng.choice(X.shape[0], n_sample, replace=False)]
    col = X[:, feature_index]
    grid = np.quantile(col, np.linspace(0.02, 0.98, n_grid))
    grid = np.unique(grid)
    means = np.empty(len(grid))
    for i, v in enumerate(grid):
        Xp = X.copy()
        Xp[:, feature_index] = v
        means[i] = float(model.predict(Xp).mean())
    return PartialDependence(feature_name, grid, means)


def local_contributions(model: PointPredictor, x: np.ndarray, X_background: np.ndarray,
                        feature_names: Sequence[str], *, n_background: int = 200,
                        seed: int = 20260829) -> list[tuple[str, float]]:
    """Per-prediction attribution by single-feature perturbation.

    For each feature, replace its value with draws from the background
    distribution and measure how far the prediction moves. A large negative
    contribution means "this feature's actual value pushes the prediction below
    what a typical object would get".

    Honest about its limits: this is a marginal effect, so it does not decompose
    interactions and the contributions are not guaranteed to sum to the
    prediction. It is a ranking of what mattered here, not an exact additive
    decomposition.
    """
    rng = np.random.default_rng(seed)
    bg = X_background
    if bg.shape[0] > n_background:
        bg = bg[rng.choice(bg.shape[0], n_background, replace=False)]

    base = float(model.predict(x.reshape(1, -1))[0])
    out: list[tuple[str, float]] = []
    for j, name in enumerate(feature_names):
        Xp = np.repeat(x.reshape(1, -1), bg.shape[0], axis=0)
        Xp[:, j] = bg[:, j]
        out.append((name, base - float(model.predict(Xp).mean())))
    out.sort(key=lambda t: abs(t[1]), reverse=True)
    return out


def summarise(importances: Sequence[tuple[str, float, float]],
              dependences: Sequence[PartialDependence],
              top_n: int = 3) -> str:
    """Plain-language summary of what drives high predicted uncertainty.

    Built strictly from measured importance and measured direction — the brief
    requires that only statements supported by the actual model are made, so the
    phrasing is generated from the numbers rather than written by hand.
    """
    by_name = {d.feature: d for d in dependences}
    parts: list[str] = []
    seen: set[str] = set()
    # Several features describe the same physical driver (dt_days and
    # log10_dt_days; bstar and log10_abs_bstar). Deduplicate on the PHRASE, not
    # the feature name, or the summary repeats itself.
    for name, delta, _sd in importances:
        if len(parts) >= top_n:
            break
        pd = by_name.get(name)
        if pd is None or pd.direction == "flat":
            continue
        phrase = {"log10_dt_days": "longer propagation horizon",
                  "dt_days": "longer propagation horizon",
                  "bstar": "higher drag sensitivity",
                  "log10_abs_bstar": "higher drag sensitivity",
                  "perigee_alt_km": "lower perigee altitude",
                  "apogee_alt_km": "apogee altitude",
                  "mean_alt_km": "lower altitude",
                  "eccentricity": "higher eccentricity",
                  "inclination_deg": "orbital inclination",
                  "ndot": "faster mean-motion drift"}.get(name, name)
        if phrase in seen:
            continue
        seen.add(phrase)
        # "Higher X" only reads correctly when the dependence rises with X.
        # Where it falls, say so explicitly rather than emitting a bare
        # "(inverse)" the reader has to decode.
        if pd.direction == "increasing":
            parts.append(phrase)
        else:
            parts.append(phrase.replace("higher", "lower")
                         .replace("longer", "shorter")
                         .replace("faster", "slower")
                         if any(w in phrase for w in ("higher", "longer", "faster"))
                         else f"lower {phrase}")
    if not parts:
        return "No feature showed a measurable effect."
    return ("High predicted uncertainty is primarily associated with "
            + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "")
            + parts[-1] + ".")
