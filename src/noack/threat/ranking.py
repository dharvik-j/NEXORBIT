"""Threat prioritisation — a transparent indicator, not a probability.

WHAT THIS IS NOT  (brief §14)
    Public element sets carry no covariance, so operational collision
    probability cannot be computed. Nothing here is called a probability, and
    the composite is named `screening_risk` to keep that visible at every call
    site.

WHY NOT A HAND-WEIGHTED SCORE  (brief §15)
    An arbitrary weighted sum would be unjustifiable and unreadable. Instead
    each factor is a bounded, individually meaningful quantity in [0, 1] with a
    stated physical rationale, and the composite is their product.

    A product is the honest combiner here: these factors are closer to
    independent gates than to additive contributions. An event with a huge miss
    distance is not dangerous no matter how fresh the data — a sum would let a
    strong factor mask that, a product cannot.

    Every factor is returned alongside the composite, so a user can always see
    WHY one event ranks above another.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from noack.conjunction.events import ConjunctionEvent

#: Distances beyond this contribute essentially nothing. 25 km is well outside
#: the ~5 km screening volumes operators typically act on, while leaving the
#: indicator continuous rather than cliff-edged.
PROXIMITY_SCALE_KM = 25.0

#: Reference closing speed for normalising encounter energy. Head-on LEO.
REFERENCE_CLOSING_SPEED_KM_S = 15.6

#: Beyond this, the element set is too old for the geometry to be meaningful.
#: Matches the catalogue STALE boundary.
MAX_USEFUL_AGE_DAYS = 30.0


@dataclass(frozen=True, slots=True)
class RiskFactors:
    """The individually interpretable components of the indicator."""

    proximity: float          # how close, relative to the screening scale
    energy: float             # closing speed relative to a head-on LEO encounter
    uncertainty: float        # how much the predicted error blurs the miss
    freshness: float          # how much the element ages are trusted
    consequence: float        # what the objects are (active payload vs debris)

    def as_dict(self) -> dict[str, float]:
        return {"proximity": self.proximity, "energy": self.energy,
                "uncertainty": self.uncertainty, "freshness": self.freshness,
                "consequence": self.consequence}


def proximity_factor(miss_km: float, scale_km: float = PROXIMITY_SCALE_KM) -> float:
    """1 at zero separation, decaying smoothly with distance."""
    if miss_km < 0:
        raise ValueError("miss distance cannot be negative")
    return float(math.exp(-miss_km / scale_km))


def energy_factor(rel_speed_km_s: float) -> float:
    """Closing speed normalised to a head-on LEO encounter.

    Kinetic energy scales with v^2, but a squared term would make the indicator
    almost entirely about speed. Linear normalisation keeps speed influential
    without letting it dominate the geometry.
    """
    return float(min(max(rel_speed_km_s, 0.0) / REFERENCE_CLOSING_SPEED_KM_S, 1.0))


def uncertainty_factor(miss_km: float, predicted_uncertainty_km: Optional[float]
                       ) -> float:
    """How much the predicted propagation error blurs a nominal miss.

    When the predicted uncertainty is comparable to the miss distance, the
    reported separation means little and the event deserves attention it would
    not get on geometry alone. This is where Phase 2/3 enters the threat layer.

    Returns 0.5 when no prediction is available — deliberately neutral, so a
    missing model neither inflates nor suppresses the ranking.
    """
    if predicted_uncertainty_km is None:
        return 0.5
    if predicted_uncertainty_km <= 0:
        return 0.0
    return float(predicted_uncertainty_km / (predicted_uncertainty_km + max(miss_km, 1e-6)))


def freshness_factor(age_a_days: float, age_b_days: float) -> float:
    """Confidence from element-set age; the worse of the two governs."""
    worst = max(abs(age_a_days), abs(age_b_days))
    if worst >= MAX_USEFUL_AGE_DAYS:
        return 0.0
    return float(1.0 - worst / MAX_USEFUL_AGE_DAYS)


def consequence_factor(type_a: str, type_b: str,
                       status_a: str, status_b: str) -> float:
    """What is at stake, from object class and operational status.

    An active payload can manoeuvre and has mission value; debris cannot and
    does not. A debris-on-debris event still matters — it generates fragments —
    so the floor is well above zero.
    """
    def one(t: str, s: str) -> float:
        if s == "OPERATIONAL":
            return 1.0
        if t == "PAYLOAD":
            return 0.7
        if t == "ROCKET_BODY":
            return 0.6      # large, massive, high fragment yield
        if t == "DEBRIS":
            return 0.45
        return 0.5
    return float(max(one(type_a, status_a), one(type_b, status_b)))


def score(event: ConjunctionEvent) -> tuple[float, RiskFactors]:
    """Compute the screening-risk indicator and its factors for one event."""
    f = RiskFactors(
        proximity=proximity_factor(event.miss_distance_km),
        energy=energy_factor(event.relative_velocity_km_s),
        uncertainty=uncertainty_factor(event.miss_distance_km,
                                       event.ml_uncertainty_km),
        freshness=freshness_factor(event.object_a.data_age_days,
                                   event.object_b.data_age_days),
        consequence=consequence_factor(event.object_a.object_type,
                                       event.object_b.object_type,
                                       event.object_a.ops_status,
                                       event.object_b.ops_status),
    )
    value = (f.proximity * f.energy * f.uncertainty * f.freshness * f.consequence)
    return float(value), f


def rank(events: Sequence[ConjunctionEvent]) -> list[ConjunctionEvent]:
    """Return events sorted most-severe first, each carrying its factors.

    Events are rebuilt rather than mutated because ConjunctionEvent is frozen —
    an event that has been ranked is a different value from one that has not.
    """
    import dataclasses
    scored = []
    for e in events:
        v, f = score(e)
        scored.append(dataclasses.replace(e, screening_risk=v,
                                          risk_factors=f.as_dict()))
    scored.sort(key=lambda e: e.screening_risk or 0.0, reverse=True)
    return scored


def explain(event: ConjunctionEvent) -> str:
    """Why this event ranks where it does, in the factors that produced it."""
    if not event.risk_factors:
        v, f = score(event)
        factors = f.as_dict()
    else:
        v, factors = event.screening_risk or 0.0, event.risk_factors
    parts = ", ".join(f"{k} {val:.2f}" for k, val in
                      sorted(factors.items(), key=lambda kv: -kv[1]))
    return f"screening_risk {v:.4f} = {parts}"
