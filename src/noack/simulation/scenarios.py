"""Controlled perturbation scenarios and cascade foundations.

PURPOSE  (brief §17, §18, §19)
    Phase 4 builds the *numerical* substrate that Phase 5/6 will drive. Nothing
    here animates anything, and nothing exaggerates physics to make a demo
    dramatic. The later visualisation must be driven by these numbers.

EVERY ASSUMPTION IS LABELLED
    PHYSICAL_INPUT      a measured or derived quantity from real orbital data
    SCENARIO_ASSUMPTION a choice made by the operator of the simulation

    `Scenario.assumptions` carries the labelling so a downstream report can
    state which of its inputs were real and which were chosen.

THE FRAME RULE STILL HOLDS
    Perturbations are applied in the RSW (radial / along-track / cross-track)
    frame because that is where manoeuvres and orbital errors are physically
    meaningful, then rotated into the inertial frame the propagator uses. The
    conversion is explicit; nothing is added to a vector in the wrong basis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional, Sequence

import numpy as np


class AssumptionKind(str, Enum):
    PHYSICAL_INPUT = "PHYSICAL_INPUT"
    SCENARIO_ASSUMPTION = "SCENARIO_ASSUMPTION"


@dataclass(frozen=True, slots=True)
class Assumption:
    name: str
    value: float
    unit: str
    kind: AssumptionKind
    rationale: str


class PerturbationAxis(str, Enum):
    """RSW basis. R is radially outward, S along-track, W completes the triad."""

    RADIAL = "RADIAL"
    ALONG_TRACK = "ALONG_TRACK"
    CROSS_TRACK = "CROSS_TRACK"


def rsw_basis(position_km: np.ndarray,
              velocity_km_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal RSW basis vectors at a state, expressed in the inertial frame.

    R = radial unit vector, W = orbit normal, S = W x R (along-track).
    """
    r = np.asarray(position_km, dtype=np.float64)
    v = np.asarray(velocity_km_s, dtype=np.float64)
    rn = np.linalg.norm(r)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    if rn == 0 or hn == 0:
        raise ValueError("degenerate state: cannot form an RSW basis")
    R = r / rn
    W = h / hn
    S = np.cross(W, R)
    return R, S, W


def apply_delta_v(position_km: np.ndarray, velocity_km_s: np.ndarray,
                  dv_km_s: float, axis: PerturbationAxis
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Apply an impulsive velocity change along one RSW axis.

    Position is unchanged: the burn is impulsive by construction, which is the
    same assumption the Phase 2 manoeuvre baselines make and is labelled as such.
    """
    R, S, W = rsw_basis(position_km, velocity_km_s)
    direction = {PerturbationAxis.RADIAL: R,
                 PerturbationAxis.ALONG_TRACK: S,
                 PerturbationAxis.CROSS_TRACK: W}[axis]
    return np.asarray(position_km, dtype=np.float64), \
        np.asarray(velocity_km_s, dtype=np.float64) + dv_km_s * direction


def apply_position_error(position_km: np.ndarray, velocity_km_s: np.ndarray,
                         error_km: float, axis: PerturbationAxis
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Displace a state without changing its velocity — a knowledge error."""
    R, S, W = rsw_basis(position_km, velocity_km_s)
    direction = {PerturbationAxis.RADIAL: R,
                 PerturbationAxis.ALONG_TRACK: S,
                 PerturbationAxis.CROSS_TRACK: W}[axis]
    return np.asarray(position_km, dtype=np.float64) + error_km * direction, \
        np.asarray(velocity_km_s, dtype=np.float64)


@dataclass
class Scenario:
    """A named, parameterised perturbation with its assumptions declared."""

    name: str
    description: str
    assumptions: list[Assumption] = field(default_factory=list)

    def declare(self, name: str, value: float, unit: str,
                kind: AssumptionKind, rationale: str) -> "Scenario":
        self.assumptions.append(Assumption(name, value, unit, kind, rationale))
        return self

    def physical_inputs(self) -> list[Assumption]:
        return [a for a in self.assumptions
                if a.kind == AssumptionKind.PHYSICAL_INPUT]

    def scenario_assumptions(self) -> list[Assumption]:
        return [a for a in self.assumptions
                if a.kind == AssumptionKind.SCENARIO_ASSUMPTION]

    def describe(self) -> str:
        lines = [f"Scenario: {self.name}", f"  {self.description}"]
        for label, items in (("physical inputs", self.physical_inputs()),
                             ("scenario assumptions", self.scenario_assumptions())):
            if items:
                lines.append(f"  {label}:")
                lines += [f"    {a.name} = {a.value:g} {a.unit}  ({a.rationale})"
                          for a in items]
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Cascade / fragmentation foundation.
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class FragmentationModel:
    """Parameters for generating a debris cloud from a collision.

    DELIBERATELY SIMPLE AND LABELLED AS SUCH. This is NOT the NASA standard
    breakup model. It generates a fragment population with an isotropic velocity
    spread so that downstream conjunction machinery can be exercised at scale.
    Any physical claim about fragment counts or size distribution would need the
    standard model and is out of Phase 4 scope.
    """

    fragment_count: int = 100
    velocity_sigma_km_s: float = 0.05
    seed: int = 20260829

    def assumptions(self) -> list[Assumption]:
        return [
            Assumption("fragment_count", float(self.fragment_count), "count",
                       AssumptionKind.SCENARIO_ASSUMPTION,
                       "chosen; a real yield depends on mass and impact energy"),
            Assumption("velocity_sigma", self.velocity_sigma_km_s, "km/s",
                       AssumptionKind.SCENARIO_ASSUMPTION,
                       "isotropic Gaussian spread; not the NASA breakup model"),
        ]


def generate_fragments(position_km: np.ndarray, velocity_km_s: np.ndarray,
                       model: FragmentationModel
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Fragment states from a collision point.

    Returns (positions, velocities), each (n, 3). All fragments start at the
    collision point; the spread is entirely in velocity, which is what makes a
    cloud disperse into distinct orbits over time.
    """
    rng = np.random.default_rng(model.seed)
    n = model.fragment_count
    pos = np.repeat(np.asarray(position_km, dtype=np.float64)[None, :], n, axis=0)
    dv = rng.normal(0.0, model.velocity_sigma_km_s, size=(n, 3))
    vel = np.asarray(velocity_km_s, dtype=np.float64)[None, :] + dv
    return pos, vel


def cascade_scenario(fragment_count: int, velocity_sigma_km_s: float,
                     threshold_km: float, duration_days: float) -> Scenario:
    """Declare a cascade scenario with every parameter labelled."""
    s = Scenario(
        name="cascade",
        description=("Fragment generation from a collision, propagated so the "
                     "conjunction machinery can be exercised at scale. Provides "
                     "the substrate for later cascade study; makes no claim "
                     "about real cascade likelihood."))
    s.declare("fragment_count", float(fragment_count), "count",
              AssumptionKind.SCENARIO_ASSUMPTION,
              "chosen; real yield needs a validated breakup model")
    s.declare("velocity_sigma", velocity_sigma_km_s, "km/s",
              AssumptionKind.SCENARIO_ASSUMPTION,
              "isotropic Gaussian; a real distribution is anisotropic")
    s.declare("collision_threshold", threshold_km, "km",
              AssumptionKind.SCENARIO_ASSUMPTION,
              "screening distance treated as contact; real contact is metres")
    s.declare("duration", duration_days, "days",
              AssumptionKind.SCENARIO_ASSUMPTION, "simulation window")
    return s


# --------------------------------------------------------------------------
# Launch / insertion foundation (brief §18) — state contract only.
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class InsertionState:
    """A vehicle state at orbital insertion, ready for the canonical propagator.

    Phase 4 provides only this contract. Phase 6 will drive an insertion
    animation FROM it, using the same orbital engine — never a second, fake
    physics path for the visuals (brief §18).
    """

    epoch: datetime
    position_km: np.ndarray
    velocity_km_s: np.ndarray
    frame: str
    launch_site_name: Optional[str] = None
    target_altitude_km: Optional[float] = None

    def specific_energy_km2_s2(self, mu: float = 398600.4418) -> float:
        """Orbital specific energy. Negative means bound."""
        r = float(np.linalg.norm(self.position_km))
        v = float(np.linalg.norm(self.velocity_km_s))
        return v * v / 2.0 - mu / r

    @property
    def is_bound(self) -> bool:
        return self.specific_energy_km2_s2() < 0.0
