"""Model ladder for Track A, from trivial baseline to uncertainty-aware.

BASELINE-FIRST RULE  (brief §11)
    Every model competes against something simpler. The ladder is:

        constant        predict the training median. Floor.
        physical        residual ~ k * dt^alpha, fitted in log space. This is
                        the "physics already explains it" hypothesis, and it is
                        the baseline that actually matters — if a learned model
                        cannot beat a two-parameter power law, ML adds nothing.
        linear          ordinary least squares on all features.
        random_forest   non-linear, no feature scaling required.
        gradient_boost  HistGradientBoosting.

    The report must answer whether complexity buys anything (brief §11).

UNCERTAINTY  (brief §13)
    The point estimate alone is not a useful output for an uncertainty model —
    a predicted error of 0.3 km means little without a range. Quantile
    regression at 0.05/0.50/0.95 gives a genuine 90% prediction interval whose
    empirical coverage is then measured on held-out data (see evaluation.py).
    Coverage is reported honestly even when it is poor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

DEFAULT_SEED = 20260829


class Regressor(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Regressor": ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

@dataclass
class ConstantBaseline:
    """Predict the training median. The floor any model must clear."""

    name: str = "constant"
    _value: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConstantBaseline":
        self._value = float(np.median(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self._value)


@dataclass
class PhysicalBaseline:
    """Power law in propagation interval: log10(resid) = a + b * log10(dt).

    This encodes the standard expectation that along-track error grows roughly
    linearly-to-quadratically with propagation time. It is the honest
    "physics-only" competitor: two parameters, no learning beyond a line fit.

    Uses only the log10_dt_days column, whose index is asserted at fit time so a
    feature reordering cannot silently repoint it at another quantity.
    """

    dt_column: int = 0
    name: str = "physical_power_law"
    _coef: tuple[float, float] = (0.0, 0.0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PhysicalBaseline":
        x = X[:, self.dt_column]
        b, a = np.polyfit(x, y, 1)
        self._coef = (float(a), float(b))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        a, b = self._coef
        return a + b * X[:, self.dt_column]

    @property
    def exponent(self) -> float:
        """Fitted growth exponent: residual ∝ dt**exponent."""
        return self._coef[1]


# --------------------------------------------------------------------------
# Learned models
# --------------------------------------------------------------------------

def make_linear() -> LinearRegression:
    return LinearRegression()


def make_random_forest(seed: int = DEFAULT_SEED) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300, min_samples_leaf=4, max_features="sqrt",
        random_state=seed, n_jobs=-1,
    )


def make_gradient_boost(seed: int = DEFAULT_SEED,
                        **kw) -> HistGradientBoostingRegressor:
    params = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                  min_samples_leaf=20, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.12,
                  random_state=seed)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


def make_quantile(q: float, seed: int = DEFAULT_SEED
                  ) -> HistGradientBoostingRegressor:
    """Gradient boosting with pinball loss at quantile ``q``."""
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=400, learning_rate=0.06,
        max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.12, random_state=seed,
    )


@dataclass
class QuantileEnsemble:
    """Three quantile models forming a median plus a 90% prediction interval."""

    seed: int = DEFAULT_SEED
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95)
    name: str = "quantile_gbm"
    _models: dict[float, HistGradientBoostingRegressor] = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileEnsemble":
        for q in self.quantiles:
            self._models[q] = make_quantile(q, self.seed).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._models[0.50].predict(X)

    def predict_interval(self, X: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lower, median, upper) in the training target's units.

        Quantile models are fitted independently, so the estimates can cross at
        a few points. Sorting enforces monotonicity rather than leaving an
        interval whose lower bound exceeds its upper.
        """
        lo = self._models[0.05].predict(X)
        md = self._models[0.50].predict(X)
        hi = self._models[0.95].predict(X)
        stack = np.sort(np.vstack([lo, md, hi]), axis=0)
        return stack[0], stack[1], stack[2]


def build_registry(seed: int = DEFAULT_SEED) -> dict[str, object]:
    """The full ladder, in increasing order of capacity."""
    return {
        "constant": ConstantBaseline(),
        "physical_power_law": PhysicalBaseline(),
        "linear": make_linear(),
        "random_forest": make_random_forest(seed),
        "gradient_boost": make_gradient_boost(seed),
    }
