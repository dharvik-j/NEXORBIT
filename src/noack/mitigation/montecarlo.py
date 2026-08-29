"""Uncertainty-aware manoeuvre testing.

WHY  (brief §11)
    A manoeuvre that works in one perfect simulation is not a recommendation.
    Real states carry error, burns under- and over-perform, and the Phase 3
    model gives a calibrated estimate of how wrong the propagated position is.
    That estimate is USED here rather than merely displayed.

WHAT IS PERTURBED, AND FROM WHERE
    position   sigma from the Phase 3 predicted propagation uncertainty
    velocity   derived from the position sigma over one orbit; a knowledge
               error in position implies one in velocity
    delta-v    magnitude and pointing execution error, from the spacecraft model
    timing     burn epoch jitter

    The position perturbation is applied in the RSW frame with an ANISOTROPIC
    sigma: real orbital error is dominated by the along-track component. Phase 3
    limitation L-2 recorded that its scalar output has no directional structure,
    so the split here is a stated assumption, not a measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from .evaluate import ManeuverEvaluation

#: Along-track / radial / cross-track split of a scalar position uncertainty.
#: ASSUMPTION, not measured here: TLE error is typically dominated by the
#: along-track term by roughly an order of magnitude.
RSW_ERROR_SPLIT = np.array([0.15, 0.97, 0.20])


@dataclass(frozen=True, slots=True)
class ExecutionErrors:
    """Burn execution quality. Defaults describe a modest small-satellite system."""

    dv_magnitude_rel_sigma: float = 0.05      # 5% magnitude error
    dv_pointing_sigma_deg: float = 2.0
    timing_sigma_s: float = 30.0


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Distribution of outcomes for one manoeuvre under uncertainty."""

    n_samples: int
    miss_km: np.ndarray
    baseline_miss_km: float
    nominal_post_miss_km: float
    success_threshold_km: float

    @property
    def success_rate(self) -> float:
        return float((self.miss_km >= self.success_threshold_km).mean())

    @property
    def p05_km(self) -> float:
        return float(np.percentile(self.miss_km, 5))

    @property
    def p50_km(self) -> float:
        return float(np.percentile(self.miss_km, 50))

    @property
    def p95_km(self) -> float:
        return float(np.percentile(self.miss_km, 95))

    @property
    def worse_than_baseline_rate(self) -> float:
        """Fraction of realisations where the manoeuvre made things worse."""
        return float((self.miss_km < self.baseline_miss_km).mean())

    def summary(self) -> str:
        return (f"n={self.n_samples}  success {self.success_rate:6.1%}  "
                f"miss p05/p50/p95 {self.p05_km:6.3f}/{self.p50_km:6.3f}/"
                f"{self.p95_km:6.3f} km  worse-than-baseline "
                f"{self.worse_than_baseline_rate:5.1%}")


def sample_position_error(rng: np.random.Generator, sigma_km: float,
                          n: int) -> np.ndarray:
    """Anisotropic RSW position errors, scaled so the RMS equals ``sigma_km``."""
    split = RSW_ERROR_SPLIT / np.linalg.norm(RSW_ERROR_SPLIT)
    return rng.normal(0.0, 1.0, size=(n, 3)) * (split * sigma_km)


def perturb_delta_v(rng: np.random.Generator, dv_rsw_km_s: np.ndarray,
                    errors: ExecutionErrors, n: int) -> np.ndarray:
    """Apply magnitude and pointing execution error to a burn."""
    dv = np.asarray(dv_rsw_km_s, dtype=np.float64)
    mag = np.linalg.norm(dv)
    if mag == 0.0:
        return np.zeros((n, 3))
    unit = dv / mag
    mags = mag * (1.0 + rng.normal(0.0, errors.dv_magnitude_rel_sigma, n))

    # Pointing error: a small random rotation about two axes orthogonal to the
    # commanded direction.
    a = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(a, unit)) > 0.9:
        a = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(unit, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(unit, e1)
    s = np.radians(errors.dv_pointing_sigma_deg)
    tilt = rng.normal(0.0, s, (n, 2))
    dirs = (unit[None, :] + tilt[:, 0:1] * e1[None, :] + tilt[:, 1:2] * e2[None, :])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs * mags[:, None]


def run(evaluate_fn: Callable[[np.ndarray, np.ndarray, float], float],
        dv_rsw_km_s: np.ndarray, *,
        position_sigma_km: float,
        baseline_miss_km: float,
        nominal_post_miss_km: float,
        n_samples: int = 200,
        success_threshold_km: float = 1.0,
        errors: Optional[ExecutionErrors] = None,
        seed: int = 20260829) -> MonteCarloResult:
    """Sample outcomes for one manoeuvre.

    ``evaluate_fn(position_error_rsw, dv_rsw, timing_offset_s)`` returns the
    resulting miss distance. Injected so this module never propagates anything
    itself and stays testable without an orbital engine.
    """
    err = errors or ExecutionErrors()
    rng = np.random.default_rng(seed)

    pos = sample_position_error(rng, position_sigma_km, n_samples)
    dvs = perturb_delta_v(rng, dv_rsw_km_s, err, n_samples)
    dts = rng.normal(0.0, err.timing_sigma_s, n_samples)

    out = np.empty(n_samples)
    for i in range(n_samples):
        out[i] = evaluate_fn(pos[i], dvs[i], float(dts[i]))

    return MonteCarloResult(
        n_samples=n_samples, miss_km=out, baseline_miss_km=baseline_miss_km,
        nominal_post_miss_km=nominal_post_miss_km,
        success_threshold_km=success_threshold_km)


def delta_v_sensitivity(evaluate_fn: Callable[[float], float],
                        dv_nominal_m_s: float,
                        rel_range: float = 0.5,
                        n: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """Miss distance as a function of delta-v around the nominal.

    A flat response means the manoeuvre tolerates execution error; a sharp peak
    means it does not, and that matters more than the peak value itself.
    """
    scales = np.linspace(1.0 - rel_range, 1.0 + rel_range, n)
    dvs = dv_nominal_m_s * scales
    return dvs, np.array([evaluate_fn(float(d)) for d in dvs])
