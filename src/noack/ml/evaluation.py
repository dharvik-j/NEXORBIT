"""Metrics for Track A, in both log and physical units.

WHY BOTH UNIT SYSTEMS  (brief §12)
    Training happens in log10(km) because the target spans five decades. But a
    log-space MAE is not an operationally meaningful number — nobody screens
    conjunctions in dex. Every result is therefore reported twice:

        log space       MAE/RMSE in dex, and the median factor error 10**MAE,
                        read as "typically wrong by a factor of N".
        physical space  MAE/median absolute error in km, computed after
                        inverting the transform.

    The factor error is the honest headline for an uncertainty model: it says
    how far off the predicted error magnitude is, at any scale.

CALIBRATION  (brief §12, §13)
    A prediction interval is only useful if it covers what it claims. Empirical
    coverage of the nominal 90% band is measured on held-out data and reported
    as-is — over-coverage and under-coverage are both findings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """Point-estimate quality for one model on one fold."""

    n: int
    mae_log: float
    rmse_log: float
    median_abs_log: float
    r2_log: float
    factor_error_median: float      # 10 ** median|error| — "wrong by Nx"
    factor_error_p90: float
    mae_km: float
    median_abs_km: float
    spearman: float

    def as_dict(self) -> dict:
        return asdict(self)

    def headline(self) -> str:
        return (f"MAE {self.mae_log:.4f} dex  "
                f"(median {self.factor_error_median:.2f}x)  "
                f"R2 {self.r2_log:+.3f}  rho {self.spearman:+.3f}")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without pulling in scipy.stats for one number."""
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    if np.std(ra) < 1e-12 or np.std(rb) < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> RegressionMetrics:
    """Score a set of log-space predictions against log-space truth."""
    err = y_pred_log - y_true_log
    abs_err = np.abs(err)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true_log - y_true_log.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    true_km = 10.0 ** y_true_log
    pred_km = 10.0 ** y_pred_log

    return RegressionMetrics(
        n=int(len(y_true_log)),
        mae_log=float(abs_err.mean()),
        rmse_log=float(np.sqrt((err ** 2).mean())),
        median_abs_log=float(np.median(abs_err)),
        r2_log=float(r2),
        factor_error_median=float(10.0 ** np.median(abs_err)),
        factor_error_p90=float(10.0 ** np.percentile(abs_err, 90)),
        mae_km=float(np.abs(pred_km - true_km).mean()),
        median_abs_km=float(np.median(np.abs(pred_km - true_km))),
        spearman=_spearman(y_true_log, y_pred_log),
    )


@dataclass(frozen=True, slots=True)
class IntervalMetrics:
    """Calibration and sharpness of a prediction interval."""

    nominal: float
    empirical_coverage: float
    mean_width_dex: float
    median_width_dex: float
    below: float                    # fraction falling under the lower bound
    above: float                    # fraction falling over the upper bound

    def as_dict(self) -> dict:
        return asdict(self)

    def headline(self) -> str:
        gap = self.empirical_coverage - self.nominal
        verdict = ("well calibrated" if abs(gap) <= 0.03
                   else "over-covered (intervals too wide)" if gap > 0
                   else "under-covered (intervals too narrow)")
        return (f"coverage {self.empirical_coverage:.1%} vs nominal "
                f"{self.nominal:.0%} — {verdict}; "
                f"median width {self.median_width_dex:.2f} dex")


def evaluate_interval(y_true_log: np.ndarray, lower: np.ndarray,
                      upper: np.ndarray, nominal: float = 0.90) -> IntervalMetrics:
    inside = (y_true_log >= lower) & (y_true_log <= upper)
    width = upper - lower
    return IntervalMetrics(
        nominal=nominal,
        empirical_coverage=float(inside.mean()),
        mean_width_dex=float(width.mean()),
        median_width_dex=float(np.median(width)),
        below=float((y_true_log < lower).mean()),
        above=float((y_true_log > upper).mean()),
    )


def error_by_group(y_true_log: np.ndarray, y_pred_log: np.ndarray,
                   groups: np.ndarray, min_count: int = 30
                   ) -> dict[str, RegressionMetrics]:
    """Stratified metrics — where does the model work, and where does it fail?"""
    out: dict[str, RegressionMetrics] = {}
    for g in np.unique(groups):
        m = groups == g
        if int(m.sum()) >= min_count:
            out[str(g)] = evaluate(y_true_log[m], y_pred_log[m])
    return out


def permutation_importance(model, X: np.ndarray, y_log: np.ndarray,
                           feature_names: tuple[str, ...], *,
                           n_repeats: int = 5,
                           seed: int = 20260829) -> list[tuple[str, float, float]]:
    """Permutation importance in MAE-degradation terms.

    Model-agnostic, so the whole ladder is comparable on one scale, and it
    measures what the fitted model actually relies on rather than an internal
    split count. Phase 3 will add SHAP on top of this.
    """
    rng = np.random.default_rng(seed)
    base = float(np.abs(model.predict(X) - y_log).mean())
    results = []
    for j, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            deltas.append(float(np.abs(model.predict(Xp) - y_log).mean()) - base)
        results.append((name, float(np.mean(deltas)), float(np.std(deltas))))
    results.sort(key=lambda t: t[1], reverse=True)
    return results
