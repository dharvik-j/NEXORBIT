"""Orbital regime classification from elements, never from object names.

THRESHOLDS AND WHY (brief §6)
    LEO       apogee < 2,000 km altitude. The conventional upper bound; also
              roughly where residual atmospheric drag stops mattering.
    MEO       between LEO and GEO, near-circular.
    GEO       period within 1% of one sidereal day (86,164 s) AND inclination
              < 25 deg AND eccentricity < 0.01. Period is the defining property;
              the inclination and eccentricity gates exclude GTO objects that
              share the period but not the orbit.
    HEO       eccentricity >= 0.25 with perigee below MEO — transfer and
              Molniya-type orbits.
    OTHER     anything the above do not cover, rather than a forced guess.

SUB-CLASSES (independent of the primary regime)
    POLAR             inclination within 10 deg of 90.
    SUN_SYNCHRONOUS   retrograde, 96-104 deg, LEO altitude. Named "-like"
                      because true sun-synchronicity is a nodal precession
                      condition that depends on altitude and eccentricity
                      together; matching the inclination band is necessary but
                      not sufficient, so this is a candidate flag, not a claim.
    DECAYING          perigee below 300 km, where drag dominates and element
                      sets age fastest.
    HIGHLY_ECCENTRIC  eccentricity >= 0.25.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Final

MU_KM3_S2: Final[float] = 398600.4418
R_EARTH_KM: Final[float] = 6378.137
SIDEREAL_DAY_S: Final[float] = 86164.0905

LEO_MAX_ALT_KM: Final[float] = 2000.0
GEO_PERIOD_TOL: Final[float] = 0.01
GEO_MAX_INC_DEG: Final[float] = 25.0
GEO_MAX_ECC: Final[float] = 0.01
HEO_MIN_ECC: Final[float] = 0.25
DECAY_PERIGEE_KM: Final[float] = 300.0
POLAR_TOL_DEG: Final[float] = 10.0
SSO_INC_RANGE: Final[tuple[float, float]] = (96.0, 104.0)


class Regime(str, Enum):
    LEO = "LEO"
    MEO = "MEO"
    GEO = "GEO"
    HEO = "HEO"
    OTHER = "OTHER"


class SubClass(str, Enum):
    POLAR = "POLAR"
    SUN_SYNCHRONOUS_LIKE = "SUN_SYNCHRONOUS_LIKE"
    HIGHLY_ECCENTRIC = "HIGHLY_ECCENTRIC"
    DECAYING = "DECAYING"


@dataclass(frozen=True, slots=True)
class OrbitShape:
    """Geometry needed for regime classification and broad-phase screening."""

    sma_km: float
    eccentricity: float
    inclination_deg: float
    period_s: float
    perigee_alt_km: float
    apogee_alt_km: float

    @property
    def perigee_radius_km(self) -> float:
        return self.perigee_alt_km + R_EARTH_KM

    @property
    def apogee_radius_km(self) -> float:
        return self.apogee_alt_km + R_EARTH_KM


def shape_from_mean_motion(mean_motion_rev_day: float, eccentricity: float,
                           inclination_deg: float) -> OrbitShape:
    """Derive orbit geometry from the TLE's own elements."""
    if mean_motion_rev_day <= 0:
        raise ValueError("mean motion must be positive")
    period_s = 86400.0 / mean_motion_rev_day
    n_rad_s = 2.0 * math.pi / period_s
    sma = (MU_KM3_S2 / (n_rad_s ** 2)) ** (1.0 / 3.0)
    return OrbitShape(
        sma_km=sma, eccentricity=eccentricity, inclination_deg=inclination_deg,
        period_s=period_s,
        perigee_alt_km=sma * (1.0 - eccentricity) - R_EARTH_KM,
        apogee_alt_km=sma * (1.0 + eccentricity) - R_EARTH_KM,
    )


def classify(shape: OrbitShape) -> Regime:
    """Primary regime. Order matters: GEO and HEO are tested before MEO."""
    if abs(shape.period_s - SIDEREAL_DAY_S) / SIDEREAL_DAY_S <= GEO_PERIOD_TOL \
            and shape.inclination_deg < GEO_MAX_INC_DEG \
            and shape.eccentricity < GEO_MAX_ECC:
        return Regime.GEO
    if shape.apogee_alt_km < LEO_MAX_ALT_KM:
        return Regime.LEO
    if shape.eccentricity >= HEO_MIN_ECC:
        return Regime.HEO
    if LEO_MAX_ALT_KM <= shape.perigee_alt_km and shape.apogee_alt_km < 50_000.0:
        return Regime.MEO
    return Regime.OTHER


def sub_classes(shape: OrbitShape) -> frozenset[SubClass]:
    out: set[SubClass] = set()
    if abs(shape.inclination_deg - 90.0) <= POLAR_TOL_DEG:
        out.add(SubClass.POLAR)
    if (SSO_INC_RANGE[0] <= shape.inclination_deg <= SSO_INC_RANGE[1]
            and shape.apogee_alt_km < LEO_MAX_ALT_KM):
        out.add(SubClass.SUN_SYNCHRONOUS_LIKE)
    if shape.eccentricity >= HEO_MIN_ECC:
        out.add(SubClass.HIGHLY_ECCENTRIC)
    if shape.perigee_alt_km < DECAY_PERIGEE_KM:
        out.add(SubClass.DECAYING)
    return frozenset(out)
