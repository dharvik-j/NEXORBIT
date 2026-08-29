"""Active Debris Removal — target prioritisation and removal cost.

WHAT THIS IS  (brief §7)
    A decision-support calculation: which debris is worth removing first, and
    what a removal would cost in delta-v and time. It is NOT a mission design,
    and it does not claim to represent a deployable spacecraft.

WHAT IS DELIBERATELY NOT MODELLED
    Rendezvous phasing, capture mechanics, servicer attitude control, docking
    loads, and the servicer's own conjunction exposure during approach. Each
    would change the answer materially. The delta-v figures below are the
    ORBITAL TRANSFER cost only, and that is stated wherever they are reported.

THE DEORBIT CRITERION
    A perigee at or below 250 km gives atmospheric re-entry within roughly
    months to a couple of years for typical LEO debris. That is the
    conventional disposal target and is used here as the removal goal. The exact
    lifetime depends on ballistic coefficient and solar activity, neither of
    which is modelled, so `estimated_lifetime_years` is reported from a coarse
    empirical fit and labelled as an estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from noack.ml.maneuver import MU_EARTH_KM3_S2, R_EARTH_KM, hohmann
from noack.orbital.regimes import OrbitShape

#: Perigee altitude that yields re-entry on a useful timescale.
DEORBIT_PERIGEE_KM = 250.0

#: Altitude band holding the densest LEO debris population, where a removal
#: buys the most reduction in collision opportunity.
CONGESTED_BAND_KM = (700.0, 1000.0)


@dataclass(frozen=True, slots=True)
class RemovalPlan:
    """Orbital transfer cost of moving one debris object to a disposal orbit."""

    norad_id: int
    initial_perigee_km: float
    initial_apogee_km: float
    target_perigee_km: float
    delta_v_m_s: float
    transfer_time_s: float
    method: str
    feasible: bool
    notes: tuple[str, ...] = ()

    @property
    def transfer_time_hours(self) -> float:
        return self.transfer_time_s / 3600.0

    def summary(self) -> str:
        return (f"{self.norad_id:>7}  {self.initial_perigee_km:7.1f}x"
                f"{self.initial_apogee_km:<8.1f} km -> perigee "
                f"{self.target_perigee_km:.0f} km  dv {self.delta_v_m_s:8.1f} m/s  "
                f"transfer {self.transfer_time_hours:6.2f} h")


def deorbit_plan(norad_id: int, shape: OrbitShape,
                 target_perigee_km: float = DEORBIT_PERIGEE_KM) -> RemovalPlan:
    """Single retrograde burn at apogee lowering perigee to the disposal altitude.

    One impulse rather than a Hohmann pair: the goal is atmospheric capture, not
    circularisation, so the second burn is unnecessary and would waste delta-v.
    The burn is placed at apogee because that is where lowering perigee is
    cheapest.
    """
    notes: list[str] = []
    r_apo = shape.apogee_alt_km + R_EARTH_KM
    r_per = shape.perigee_alt_km + R_EARTH_KM
    r_target = target_perigee_km + R_EARTH_KM

    if shape.perigee_alt_km <= target_perigee_km:
        return RemovalPlan(norad_id, shape.perigee_alt_km, shape.apogee_alt_km,
                           target_perigee_km, 0.0, 0.0,
                           "already below disposal perigee", True,
                           ("no removal burn required",))
    # No "target above apogee" branch: that case is unreachable. It could only
    # be reached when perigee > target, which already guarantees target < apogee
    # since apogee >= perigee. A test asserting otherwise found this dead code.
    if not (math.isfinite(r_apo) and math.isfinite(r_per)) or r_apo <= 0.0:
        return RemovalPlan(norad_id, shape.perigee_alt_km, shape.apogee_alt_km,
                           target_perigee_km, float("nan"), float("nan"),
                           "infeasible: non-physical orbit", False,
                           ("orbit geometry is not finite",))

    # Speed at apogee now, and on the transfer ellipse (r_apo x r_target).
    a_now = 0.5 * (r_apo + r_per)
    a_new = 0.5 * (r_apo + r_target)
    v_now = math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r_apo - 1.0 / a_now))
    v_new = math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r_apo - 1.0 / a_new))
    dv = abs(v_now - v_new) * 1000.0
    half_period = math.pi * math.sqrt(a_new ** 3 / MU_EARTH_KM3_S2)

    if shape.eccentricity > 0.1:
        notes.append("eccentric orbit: burn assumed exactly at apogee")
    return RemovalPlan(norad_id, shape.perigee_alt_km, shape.apogee_alt_km,
                       target_perigee_km, dv, half_period,
                       "single retrograde impulse at apogee", True, tuple(notes))


def estimated_lifetime_years(perigee_alt_km: float) -> float:
    """Very coarse orbital-lifetime estimate from perigee altitude.

    Log-linear fit anchored on the conventional bands, which rise by roughly one
    decade per 180 km of perigee:

        400 km ~ 1 yr | 600 km ~ 13 yr | 800 km ~ 170 yr | 1000 km ~ 2100 yr

    Ballistic coefficient and solar activity dominate the true answer and are
    NOT modelled. This is a RANKING AID and must never be quoted as a lifetime.
    """
    p = max(perigee_alt_km, 100.0)
    if p < 200.0:
        return 0.02
    return float(min(10.0 ** ((p - 400.0) / 180.0), 100_000.0))


@dataclass(frozen=True, slots=True)
class PriorityWeights:
    """Configurable weights for the deterministic priority score."""

    altitude_congestion: float = 0.25
    lifetime: float = 0.20
    mass_proxy: float = 0.20
    conjunction_exposure: float = 0.20
    removal_cost: float = 0.15

    def normalised(self) -> dict[str, float]:
        d = {"altitude_congestion": self.altitude_congestion,
             "lifetime": self.lifetime, "mass_proxy": self.mass_proxy,
             "conjunction_exposure": self.conjunction_exposure,
             "removal_cost": self.removal_cost}
        total = sum(d.values())
        if total <= 0:
            raise ValueError("priority weights must sum to a positive value")
        return {k: v / total for k, v in d.items()}


@dataclass(frozen=True, slots=True)
class DebrisPriority:
    """One debris object's removal priority, with every component exposed."""

    norad_id: int
    name: Optional[str]
    score: float
    components: dict[str, float]
    plan: RemovalPlan
    lifetime_years: float
    conjunction_count: int

    def line(self) -> str:
        c = self.components
        return (f"{self.norad_id:>7} {(self.name or '')[:24]:<24} "
                f"{self.score:6.4f}  alt {c['altitude_congestion']:.2f} "
                f"life {c['lifetime']:.2f} mass {c['mass_proxy']:.2f} "
                f"conj {c['conjunction_exposure']:.2f} "
                f"cost {c['removal_cost']:.2f}  "
                f"dv {self.plan.delta_v_m_s:7.1f} m/s")


def congestion_factor(perigee_alt_km: float, apogee_alt_km: float) -> float:
    """How much of the orbit sits in the densest debris band."""
    lo, hi = CONGESTED_BAND_KM
    overlap = max(0.0, min(apogee_alt_km, hi) - max(perigee_alt_km, lo))
    span = max(apogee_alt_km - perigee_alt_km, 1.0)
    return float(np.clip(overlap / min(span, hi - lo), 0.0, 1.0))


def prioritise(candidates: Sequence[tuple[int, Optional[str], OrbitShape,
                                          Optional[float], int]],
               *, weights: Optional[PriorityWeights] = None,
               max_dv_m_s: float = 500.0) -> list[DebrisPriority]:
    """Rank debris for removal.

    ``candidates`` are (norad_id, name, shape, rcs_m2 or None, conjunction_count).

    The score is a transparent weighted sum of bounded components, and each
    component is returned. If a learned prioritiser is ever built it must beat
    this baseline (brief §8), so it is kept deliberately simple and auditable.
    """
    w = (weights or PriorityWeights()).normalised()
    out: list[DebrisPriority] = []

    counts = [c for *_r, c in candidates]
    max_count = max(counts) if counts and max(counts) > 0 else 1

    for norad, name, shape, rcs, n_conj in candidates:
        plan = deorbit_plan(norad, shape)
        life = estimated_lifetime_years(shape.perigee_alt_km)

        comps = {
            "altitude_congestion": congestion_factor(shape.perigee_alt_km,
                                                     shape.apogee_alt_km),
            # A long remaining lifetime means the object keeps generating
            # collision opportunity, so removal is worth more.
            "lifetime": float(np.clip(math.log10(max(life, 0.01) + 1.0) / 3.0,
                                      0.0, 1.0)),
            # Radar cross-section is the only mass proxy public data offers.
            # Absent, a neutral 0.5 is used rather than an invented value.
            "mass_proxy": (0.5 if rcs is None
                           else float(np.clip(math.log10(max(rcs, 1e-3) + 1.0) / 2.0,
                                              0.0, 1.0))),
            "conjunction_exposure": float(np.clip(n_conj / max_count, 0.0, 1.0)),
            # Cheap removals score higher, so this component is inverted.
            "removal_cost": (0.0 if not plan.feasible or
                             not math.isfinite(plan.delta_v_m_s)
                             else float(np.clip(1.0 - plan.delta_v_m_s / max_dv_m_s,
                                                0.0, 1.0))),
        }
        score = sum(w[k] * v for k, v in comps.items())
        out.append(DebrisPriority(norad, name, float(score), comps, plan,
                                  life, n_conj))

    out.sort(key=lambda d: d.score, reverse=True)
    return out
