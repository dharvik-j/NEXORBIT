"""Track D — classical manoeuvre ΔV baselines.

BASELINE BEFORE RL  (brief §7, §11)
    Phase 1 established that SDARC's DDQL cannot execute and that its reward
    function contains no fuel term at all. The brief is explicit: do not repair
    it, establish classical baselines first, and only then ask whether RL adds
    measurable value.

    This module provides the classical floor. These are closed-form results from
    two-body mechanics — exact, instantaneous, and verifiable against textbook
    values. An RL policy that cannot beat a Hohmann transfer on a two-impulse
    coplanar problem has demonstrated nothing.

SCOPE
    Impulsive two-body manoeuvres only. Deliberately NOT:
      * finite-burn modelling
      * perturbed (J2, drag) transfer optimisation
      * Lambert targeting with time constraints
      * collision-avoidance manoeuvre generation
    Those belong to Phase 5 and require conjunction geometry from Phase 4.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

MU_EARTH_KM3_S2: Final[float] = 398600.4418
R_EARTH_KM: Final[float] = 6378.137
G0_M_S2: Final[float] = 9.80665


@dataclass(frozen=True, slots=True)
class ManeuverResult:
    """A computed manoeuvre with everything needed to compare options."""

    name: str
    delta_v_km_s: float
    transfer_time_s: float
    burns: tuple[float, ...]
    method: str

    @property
    def delta_v_m_s(self) -> float:
        return self.delta_v_km_s * 1000.0

    @property
    def transfer_time_min(self) -> float:
        return self.transfer_time_s / 60.0

    def propellant_fraction(self, isp_s: float) -> float:
        """Fraction of initial wet mass consumed, from the rocket equation.

        This is a *proxy* for fuel cost, not a mission fuel budget: it assumes
        impulsive burns and a single constant-Isp stage.
        """
        if isp_s <= 0:
            raise ValueError("isp_s must be positive")
        ve = isp_s * G0_M_S2
        return 1.0 - math.exp(-self.delta_v_m_s / ve)


def circular_speed(radius_km: float) -> float:
    """Orbital speed on a circular orbit of the given radius."""
    if radius_km <= 0:
        raise ValueError("radius must be positive")
    return math.sqrt(MU_EARTH_KM3_S2 / radius_km)


def orbital_period(sma_km: float) -> float:
    """Keplerian period in seconds."""
    if sma_km <= 0:
        raise ValueError("semi-major axis must be positive")
    return 2.0 * math.pi * math.sqrt(sma_km ** 3 / MU_EARTH_KM3_S2)


def hohmann(r1_km: float, r2_km: float) -> ManeuverResult:
    """Two-impulse minimum-energy coplanar transfer between circular orbits.

    The optimal two-burn solution for a coplanar circular-to-circular transfer
    (below a ratio of ~11.94, where bi-elliptic overtakes it).
    """
    if r1_km <= 0 or r2_km <= 0:
        raise ValueError("radii must be positive")
    a_t = 0.5 * (r1_km + r2_km)
    v1 = circular_speed(r1_km)
    v2 = circular_speed(r2_km)
    vp = math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r1_km - 1.0 / a_t))
    va = math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r2_km - 1.0 / a_t))
    dv1, dv2 = vp - v1, v2 - va
    return ManeuverResult(
        name=f"hohmann_{r1_km:.0f}_{r2_km:.0f}",
        delta_v_km_s=abs(dv1) + abs(dv2),
        transfer_time_s=0.5 * orbital_period(a_t),
        burns=(dv1, dv2), method="two-impulse Hohmann (two-body, impulsive)",
    )


def bielliptic(r1_km: float, r2_km: float, r_int_km: float) -> ManeuverResult:
    """Three-impulse transfer via an intermediate apoapsis."""
    if r_int_km <= max(r1_km, r2_km):
        raise ValueError("intermediate radius must exceed both endpoints")
    a1 = 0.5 * (r1_km + r_int_km)
    a2 = 0.5 * (r_int_km + r2_km)
    v1 = circular_speed(r1_km)
    dv1 = math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r1_km - 1.0 / a1)) - v1
    dv2 = (math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r_int_km - 1.0 / a2))
           - math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r_int_km - 1.0 / a1)))
    dv3 = (circular_speed(r2_km)
           - math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r2_km - 1.0 / a2)))
    return ManeuverResult(
        name=f"bielliptic_{r1_km:.0f}_{r_int_km:.0f}_{r2_km:.0f}",
        delta_v_km_s=abs(dv1) + abs(dv2) + abs(dv3),
        transfer_time_s=0.5 * orbital_period(a1) + 0.5 * orbital_period(a2),
        burns=(dv1, dv2, dv3), method="three-impulse bi-elliptic (two-body)",
    )


def plane_change(radius_km: float, delta_i_deg: float) -> ManeuverResult:
    """Simple inclination change at a node on a circular orbit.

    Included because it shows why plane changes dominate a ΔV budget: the cost
    scales with orbital speed, so a few degrees in LEO costs more than raising
    the orbit by hundreds of kilometres.
    """
    v = circular_speed(radius_km)
    dv = 2.0 * v * math.sin(math.radians(abs(delta_i_deg)) / 2.0)
    return ManeuverResult(
        name=f"plane_change_{delta_i_deg:.1f}deg",
        delta_v_km_s=dv, transfer_time_s=0.0, burns=(dv,),
        method="single-impulse inclination change (two-body)",
    )


def altitude_raise_from_alt(alt1_km: float, alt2_km: float) -> ManeuverResult:
    """Hohmann transfer expressed in altitudes rather than radii."""
    return hohmann(R_EARTH_KM + alt1_km, R_EARTH_KM + alt2_km)


def collision_avoidance_radial(along_track_separation_km: float,
                               orbit_radius_km: float,
                               lead_time_s: float) -> ManeuverResult:
    """ΔV for a simple along-track separation manoeuvre.

    First-order estimate from the linearised relative-motion (Clohessy-Wiltshire)
    result that a small along-track burn produces a drift growing as 3*dv*t.

    LIMITATION — this is a sizing estimate, NOT a validated avoidance manoeuvre.
    A real one requires the conjunction geometry Phase 4 will provide and the
    secondary-risk re-screening Phase 5 will add. It is included here only as the
    classical reference an RL policy would have to beat.
    """
    if lead_time_s <= 0:
        raise ValueError("lead time must be positive")
    n = math.sqrt(MU_EARTH_KM3_S2 / orbit_radius_km ** 3)
    dv = along_track_separation_km / (3.0 * lead_time_s)
    return ManeuverResult(
        name=f"avoid_{along_track_separation_km:.1f}km_{lead_time_s / 3600:.1f}h",
        delta_v_km_s=abs(dv), transfer_time_s=lead_time_s, burns=(dv,),
        method=(f"linearised CW along-track drift (n={n:.3e} rad/s); "
                "sizing estimate only"),
    )
