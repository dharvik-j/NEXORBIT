"""Manoeuvre representation and the delta-v / fuel engine.

SCOPE AND HONESTY
    Impulsive burns only. A real burn has finite duration, finite thrust, and an
    attitude-slew budget; none of that is modelled. `burn_duration_s` is derived
    from a stated thrust and mass so the number means something, but it is an
    ESTIMATE and is labelled as one.

    Fuel is the Tsiolkovsky rocket equation with a single constant-Isp stage.
    That is exact for the impulsive assumption and wrong for anything else.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np

G0_M_S2 = 9.80665


class ManeuverType(str, Enum):
    """Strategies the optimiser can generate and compare.

    Nothing here asserts one is best; Phase 5 measures that.
    """

    ALONG_TRACK_POSIGRADE = "ALONG_TRACK_POSIGRADE"
    ALONG_TRACK_RETROGRADE = "ALONG_TRACK_RETROGRADE"
    RADIAL_OUT = "RADIAL_OUT"
    RADIAL_IN = "RADIAL_IN"
    CROSS_TRACK_POS = "CROSS_TRACK_POS"
    CROSS_TRACK_NEG = "CROSS_TRACK_NEG"
    NO_MANEUVER = "NO_MANEUVER"


#: Unit direction in the RSW frame for each strategy.
DIRECTIONS: dict[ManeuverType, np.ndarray] = {
    ManeuverType.ALONG_TRACK_POSIGRADE: np.array([0.0, 1.0, 0.0]),
    ManeuverType.ALONG_TRACK_RETROGRADE: np.array([0.0, -1.0, 0.0]),
    ManeuverType.RADIAL_OUT: np.array([1.0, 0.0, 0.0]),
    ManeuverType.RADIAL_IN: np.array([-1.0, 0.0, 0.0]),
    ManeuverType.CROSS_TRACK_POS: np.array([0.0, 0.0, 1.0]),
    ManeuverType.CROSS_TRACK_NEG: np.array([0.0, 0.0, -1.0]),
    ManeuverType.NO_MANEUVER: np.zeros(3),
}


@dataclass(frozen=True, slots=True)
class SpacecraftModel:
    """Propulsion properties needed to turn delta-v into fuel and burn time.

    Defaults describe a small LEO satellite with a monopropellant thruster.
    They are DEFAULTS, not measurements of any real spacecraft.
    """

    wet_mass_kg: float = 260.0
    propellant_kg: float = 40.0
    isp_s: float = 220.0
    thrust_n: float = 1.0

    @property
    def exhaust_velocity_m_s(self) -> float:
        return self.isp_s * G0_M_S2

    def propellant_for(self, delta_v_m_s: float) -> float:
        """Tsiolkovsky. Exact under the impulsive, constant-Isp assumption."""
        if delta_v_m_s < 0:
            raise ValueError("delta-v magnitude cannot be negative")
        return self.wet_mass_kg * (1.0 - math.exp(-delta_v_m_s
                                                  / self.exhaust_velocity_m_s))

    def burn_duration_s(self, delta_v_m_s: float) -> float:
        """Estimated burn time at constant thrust. Ignores mass loss during burn."""
        if self.thrust_n <= 0:
            raise ValueError("thrust must be positive")
        return self.wet_mass_kg * delta_v_m_s / self.thrust_n

    def max_delta_v_m_s(self) -> float:
        """Total delta-v the propellant load allows."""
        dry = self.wet_mass_kg - self.propellant_kg
        if dry <= 0:
            raise ValueError("propellant mass exceeds wet mass")
        return self.exhaust_velocity_m_s * math.log(self.wet_mass_kg / dry)


@dataclass(frozen=True, slots=True)
class Maneuver:
    """One candidate burn: direction, magnitude, and when it happens."""

    maneuver_type: ManeuverType
    delta_v_m_s: float
    t_burn_s: float
    direction_rsw: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self):
        if self.delta_v_m_s < 0:
            raise ValueError("delta-v magnitude cannot be negative")
        if self.direction_rsw is None:
            object.__setattr__(self, "direction_rsw",
                               DIRECTIONS[self.maneuver_type].copy())
        d = np.asarray(self.direction_rsw, dtype=np.float64)
        n = np.linalg.norm(d)
        if self.maneuver_type is not ManeuverType.NO_MANEUVER and n == 0.0:
            raise ValueError("manoeuvre direction cannot be the zero vector")
        object.__setattr__(self, "direction_rsw", d / n if n > 0 else d)

    @property
    def dv_rsw_km_s(self) -> np.ndarray:
        """Impulse vector in RSW, in km/s — the units the propagator uses."""
        return self.direction_rsw * (self.delta_v_m_s / 1000.0)

    @property
    def is_null(self) -> bool:
        return self.maneuver_type is ManeuverType.NO_MANEUVER or self.delta_v_m_s == 0.0

    def cost(self, craft: SpacecraftModel) -> tuple[float, float]:
        """(propellant kg, burn duration s) for this burn."""
        return (craft.propellant_for(self.delta_v_m_s),
                craft.burn_duration_s(self.delta_v_m_s))

    def is_feasible(self, craft: SpacecraftModel) -> bool:
        return self.delta_v_m_s <= craft.max_delta_v_m_s()

    def describe(self) -> str:
        return (f"{self.maneuver_type.value} {self.delta_v_m_s:.4f} m/s "
                f"at T{self.t_burn_s / 3600:+.2f} h")


def candidate_grid(t_burn_s: float,
                   delta_v_m_s: Sequence[float] = (0.001, 0.005, 0.01, 0.05,
                                                   0.1, 0.5, 1.0),
                   types: Optional[Sequence[ManeuverType]] = None
                   ) -> list[Maneuver]:
    """Generate the candidate set the optimiser will compare.

    A grid rather than a solve, deliberately: the objective includes secondary
    risk, which is a discontinuous function of the burn (a manoeuvre either does
    or does not create a new close approach). Gradient methods handle that
    badly, and an exhaustive sweep over a small, physically meaningful space is
    both cheaper and fully auditable.
    """
    if types is None:
        types = [t for t in ManeuverType if t is not ManeuverType.NO_MANEUVER]
    out = [Maneuver(ManeuverType.NO_MANEUVER, 0.0, t_burn_s)]
    for mt in types:
        for dv in delta_v_m_s:
            out.append(Maneuver(mt, float(dv), t_burn_s))
    return out
