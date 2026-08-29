"""Physically meaningful features derived from a single TLE element set.

DESIGN CONSTRAINT (Phase 2 brief §3, §10)
    Every feature here is computed from the *earlier* element set of a pair plus
    the propagation interval. Nothing from the later element set may appear —
    that is the target, and any leakage of it invalidates the experiment.

    `build_features` therefore accepts exactly one TleRecord plus a scalar dt.
    It is structurally incapable of seeing the label. This is deliberate: the
    Phase 1 audit found SDARC's defects were possible because nothing in the
    type system prevented them.

No raw TLE strings reach the model (brief §20). Elements are unpacked through
sgp4's parser, then converted into quantities with physical meaning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from sgp4.api import Satrec

# WGS-72 — the model SGP4 itself is defined against. Using WGS-84 here would
# introduce a quiet inconsistency of the kind Phase 1 found in SDARC (O-4).
MU_KM3_S2: Final[float] = 398600.8
R_EARTH_KM: Final[float] = 6378.135
MIN_PER_DAY: Final[float] = 1440.0

#: Feature order is frozen. Changing it is a feature-version bump (see
#: FEATURE_VERSION) because stored model artifacts depend on column order.
FEATURE_NAMES: Final[tuple[str, ...]] = (
    "log10_dt_days",        # propagation interval — expected dominant driver
    "dt_days",
    "sma_km",               # semi-major axis from mean motion
    "perigee_alt_km",       # drag exposure: the physically correct driver
    "apogee_alt_km",
    "mean_alt_km",
    "eccentricity",
    "inclination_deg",
    "mean_motion_rev_day",
    "period_min",
    "bstar",                # signed drag term
    "log10_abs_bstar",      # magnitude spans many decades
    "ndot",                 # first derivative of mean motion
    "raan_deg",
    "argp_deg",
    "rev_number",           # revolutions elapsed — mission-age proxy
    "element_set_number",   # data-quality / update-cadence proxy
    "checksum_ok",
)

FEATURE_VERSION: Final[str] = "fv1"


@dataclass(frozen=True, slots=True)
class ElementSet:
    """Orbital elements unpacked from a TLE, in physical units."""

    sma_km: float
    eccentricity: float
    inclination_deg: float
    raan_deg: float
    argp_deg: float
    mean_motion_rev_day: float
    bstar: float
    ndot: float
    rev_number: int
    element_set_number: int

    @property
    def period_min(self) -> float:
        return MIN_PER_DAY / self.mean_motion_rev_day

    @property
    def perigee_alt_km(self) -> float:
        return self.sma_km * (1.0 - self.eccentricity) - R_EARTH_KM

    @property
    def apogee_alt_km(self) -> float:
        return self.sma_km * (1.0 + self.eccentricity) - R_EARTH_KM

    @property
    def mean_alt_km(self) -> float:
        return self.sma_km - R_EARTH_KM


def elements_from_satrec(sat: Satrec) -> ElementSet:
    """Unpack a parsed Satrec into physical elements.

    ``no_kozai`` is the Kozai mean motion in rad/min, which is what SGP4 stores.
    Semi-major axis follows from Kepler's third law using the WGS-72 mu that
    SGP4 is defined against.
    """
    n_rad_min = sat.no_kozai
    n_rad_s = n_rad_min / 60.0
    sma = (MU_KM3_S2 / (n_rad_s ** 2)) ** (1.0 / 3.0)
    return ElementSet(
        sma_km=sma,
        eccentricity=sat.ecco,
        inclination_deg=float(np.degrees(sat.inclo)),
        raan_deg=float(np.degrees(sat.nodeo)),
        argp_deg=float(np.degrees(sat.argpo)),
        mean_motion_rev_day=n_rad_min * MIN_PER_DAY / (2.0 * np.pi),
        bstar=sat.bstar,
        ndot=sat.ndot,
        rev_number=int(sat.revnum),
        element_set_number=int(sat.elnum),
    )


def build_features(elements: ElementSet, dt_days: float,
                   checksum_ok: bool) -> np.ndarray:
    """Assemble the frozen feature vector for one (element set, interval) pair.

    Takes no later-epoch information of any kind.
    """
    if dt_days <= 0.0:
        raise ValueError(f"dt_days must be positive, got {dt_days}")

    return np.array([
        np.log10(dt_days),
        dt_days,
        elements.sma_km,
        elements.perigee_alt_km,
        elements.apogee_alt_km,
        elements.mean_alt_km,
        elements.eccentricity,
        elements.inclination_deg,
        elements.mean_motion_rev_day,
        elements.period_min,
        elements.bstar,
        np.log10(max(abs(elements.bstar), 1e-12)),
        elements.ndot,
        elements.raan_deg,
        elements.argp_deg,
        float(elements.rev_number),
        float(elements.element_set_number),
        float(checksum_ok),
    ], dtype=np.float64)


def orbital_regime(perigee_alt_km: float, apogee_alt_km: float) -> str:
    """Coarse regime label, used for stratified error reporting — not a feature."""
    if apogee_alt_km < 2000.0:
        return "LEO"
    if perigee_alt_km > 34_000.0:
        return "GEO"
    if apogee_alt_km > 35_000.0 and perigee_alt_km < 34_000.0:
        return "GTO/HEO"
    return "MEO"
