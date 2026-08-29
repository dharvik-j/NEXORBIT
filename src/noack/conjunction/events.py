"""Versioned, serialisable conjunction events.

Every field has a defined meaning and a source. Nothing is present for
appearance (brief §12).

THE NAMING RULE THAT MATTERS  (brief §14)
    Public orbital data carries no covariance. This system therefore does NOT
    compute collision probability, and nothing here is named as if it did. The
    output is a `screening_risk` built from measured geometry plus an
    ML-estimated propagation uncertainty, and the field names say exactly that.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

SCHEMA_VERSION = "conjunction-event-v1"


def _vec(a: np.ndarray) -> list[float]:
    return [float(x) for x in np.asarray(a).ravel()[:3]]


@dataclass(frozen=True, slots=True)
class ObjectRef:
    """Identity and data-quality context for one participant."""

    norad_id: int
    name: Optional[str]
    object_type: str
    ops_status: str
    orbital_regime: str
    data_age_days: float
    freshness: str
    source: str
    source_timestamp: Optional[str]


@dataclass(frozen=True, slots=True)
class ConjunctionEvent:
    """One screened close approach, with full provenance."""

    event_id: str
    object_a: ObjectRef
    object_b: ObjectRef

    tca: datetime
    miss_distance_km: float
    relative_velocity_km_s: float
    encounter_angle_deg: float

    position_a_km: list[float]
    position_b_km: list[float]
    velocity_a_km_s: list[float]
    velocity_b_km_s: list[float]

    frame: str
    screening_epoch: datetime

    #: Phase 3 model output: predicted TLE-to-TLE propagation-inconsistency
    #: magnitude, in km, with its calibrated interval. NOT a covariance.
    ml_uncertainty_km: Optional[float] = None
    ml_interval_km: Optional[tuple[float, float]] = None
    ml_interval_nominal: Optional[float] = None
    ml_model_version: Optional[str] = None

    #: Composite indicator. See noack.threat.ranking for its definition and the
    #: reason it is not called a probability.
    screening_risk: Optional[float] = None
    risk_factors: dict[str, float] = field(default_factory=dict)

    screening_method: str = "apogee-perigee shell overlap + golden-section TCA"
    propagation_method: str = "SGP4 (sgp4 2.27, Vallado reference port)"
    coarse_step_s: Optional[float] = None
    refine_evaluations: Optional[int] = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tca"] = self.tca.isoformat()
        d["screening_epoch"] = self.screening_epoch.isoformat()
        return d

    def summary(self) -> str:
        u = (f" | unc {self.ml_uncertainty_km:.2f} km"
             if self.ml_uncertainty_km is not None else "")
        r = (f" | risk {self.screening_risk:.3f}"
             if self.screening_risk is not None else "")
        return (f"{self.object_a.norad_id}/{self.object_b.norad_id} "
                f"@ {self.tca:%Y-%m-%d %H:%M:%S} | "
                f"miss {self.miss_distance_km:.3f} km | "
                f"v_rel {self.relative_velocity_km_s:.3f} km/s{u}{r}")


def make_event_id(a: int, b: int, tca: datetime) -> str:
    lo, hi = min(a, b), max(a, b)
    return f"CJ-{lo:05d}-{hi:05d}-{tca:%Y%m%dT%H%M%S}"
