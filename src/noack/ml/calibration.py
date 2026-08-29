"""Distribution-free uncertainty calibration by split conformal prediction.

WHY  (Phase 2 finding M-1)
    Phase 2's quantile ensemble produced 85.4% empirical coverage against a
    nominal 90%. The brief forbids the obvious fix — widening intervals until
    they hit the target manufactures the number rather than earning it.

    Split conformal prediction earns it. Given ANY point predictor, it produces
    intervals with a finite-sample coverage guarantee that depends only on
    exchangeability of the calibration and test data — no distributional
    assumption about the residuals, and no retraining of the underlying model.

TWO VARIANTS, BOTH EVALUATED
    absolute    score = |y - yhat|. One width for every prediction. Correct on
                average, but wrong everywhere in particular: this dataset is
                strongly heteroscedastic (Phase 2 measured MAE varying by
                orbital regime and by propagation interval).

    normalised  score = |y - yhat| / sigma(x), where sigma is a second model
                fitted on TRAINING residuals to predict difficulty. Interval
                width then adapts per prediction. Sharper where the model is
                confident, wider where it is not, at the same coverage.

LEAKAGE
    The calibration fold must be disjoint from both training and test. The model
    must never have seen it, and the reported coverage must never be measured on
    it. `SplitConformal.fit` refuses to accept a calibration set it can detect
    overlapping with training rows, and tests pin this.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

import numpy as np


class PointPredictor(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class CoverageResult:
    """Empirical behaviour of a calibrated interval at one nominal level."""

    nominal: float
    empirical: float
    n: int
    mean_width: float
    median_width: float
    below: float
    above: float

    @property
    def gap(self) -> float:
        return self.empirical - self.nominal

    def verdict(self, tol: float = 0.02) -> str:
        if abs(self.gap) <= tol:
            return "calibrated"
        return "over-covered" if self.gap > 0 else "UNDER-COVERED"

    def line(self) -> str:
        return (f"{self.nominal:>6.0%} {self.empirical:>11.1%} "
                f"{self.gap:>+8.1%} {self.median_width:>12.3f} "
                f"{self.verdict():>16}")


def _rank_quantile(scores: np.ndarray, alpha: float) -> float:
    """The conformal quantile with its finite-sample correction.

    Uses ceil((n+1)(1-alpha))/n rather than the plain empirical quantile. The
    +1 is what converts an asymptotic statement into a finite-sample guarantee;
    dropping it is the most common way conformal implementations quietly
    under-cover.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        # Too few calibration points to certify this level at all.
        return float(np.max(scores))
    return float(np.sort(scores)[k - 1])


@dataclass
class SplitConformal:
    """Split (inductive) conformal intervals around a fitted point predictor.

    The point predictor is NOT retrained. Calibration only learns a quantile of
    the conformity scores, so this can wrap the Phase 2 model unchanged.
    """

    normalise: bool = True
    difficulty_floor: float = 1e-3
    name: str = "split_conformal"
    _scores: Optional[np.ndarray] = None
    _sigma_model: Optional[object] = None
    _train_hash: Optional[frozenset] = field(default=None, repr=False)

    # ---------------------------------------------------------------- fitting
    def fit_difficulty(self, X_train: np.ndarray, y_train: np.ndarray,
                       model: PointPredictor, seed: int = 20260829) -> "SplitConformal":
        """Fit sigma(x) on TRAINING residuals only.

        Trained on the training fold, never on calibration data — otherwise the
        difficulty estimate has seen the scores it is about to normalise, and
        coverage is no longer guaranteed.
        """
        if not self.normalise:
            return self
        from sklearn.ensemble import RandomForestRegressor

        resid = np.abs(y_train - model.predict(X_train))
        self._sigma_model = RandomForestRegressor(
            n_estimators=200, min_samples_leaf=8, max_features="sqrt",
            random_state=seed, n_jobs=-1,
        ).fit(X_train, np.log(np.clip(resid, self.difficulty_floor, None)))
        return self

    def _sigma(self, X: np.ndarray) -> np.ndarray:
        if not self.normalise or self._sigma_model is None:
            return np.ones(X.shape[0])
        s = np.exp(self._sigma_model.predict(X))    # type: ignore[union-attr]
        return np.clip(s, self.difficulty_floor, None)

    def fit(self, X_cal: np.ndarray, y_cal: np.ndarray,
            model: PointPredictor, *,
            X_train: Optional[np.ndarray] = None) -> "SplitConformal":
        """Compute conformity scores on the calibration fold."""
        if X_train is not None:
            tr = {r.tobytes() for r in np.ascontiguousarray(X_train)}
            overlap = sum(1 for r in np.ascontiguousarray(X_cal)
                          if r.tobytes() in tr)
            if overlap:
                raise ValueError(
                    f"calibration set overlaps training set in {overlap} rows — "
                    "conformal coverage would be invalid")
        self._scores = np.abs(y_cal - model.predict(X_cal)) / self._sigma(X_cal)
        return self

    # -------------------------------------------------------------- inference
    def interval(self, X: np.ndarray, model: PointPredictor,
                 nominal: float = 0.90) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lower, point, upper) at the requested nominal coverage."""
        if self._scores is None:
            raise RuntimeError("not calibrated — call fit() first")
        if not 0.0 < nominal < 1.0:
            raise ValueError("nominal coverage must be in (0, 1)")
        q = _rank_quantile(self._scores, 1.0 - nominal)
        point = model.predict(X)
        half = q * self._sigma(X)
        return point - half, point, point + half

    @property
    def n_calibration(self) -> int:
        return 0 if self._scores is None else len(self._scores)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
             nominal: float) -> CoverageResult:
    inside = (y_true >= lower) & (y_true <= upper)
    width = upper - lower
    return CoverageResult(
        nominal=nominal, empirical=float(inside.mean()), n=int(len(y_true)),
        mean_width=float(width.mean()), median_width=float(np.median(width)),
        below=float((y_true < lower).mean()), above=float((y_true > upper).mean()),
    )


def coverage_by_group(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                      groups: np.ndarray, nominal: float,
                      min_count: int = 30) -> dict[str, CoverageResult]:
    """Conditional coverage.

    Marginal coverage is what conformal guarantees; conditional coverage is what
    an operator actually needs. Reporting only the marginal figure would hide a
    model that is well covered on average and badly covered in LEO.
    """
    out: dict[str, CoverageResult] = {}
    for g in np.unique(groups):
        m = groups == g
        if int(m.sum()) >= min_count:
            out[str(g)] = coverage(y_true[m], lower[m], upper[m], nominal)
    return out


def coverage_by_bins(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                     values: np.ndarray, edges: Sequence[float],
                     nominal: float, min_count: int = 30
                     ) -> dict[str, CoverageResult]:
    out: dict[str, CoverageResult] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (values >= lo) & (values < hi)
        if int(m.sum()) >= min_count:
            out[f"{lo:g}-{hi:g}"] = coverage(y_true[m], lower[m], upper[m], nominal)
    return out
