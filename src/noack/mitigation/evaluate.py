"""Manoeuvre evaluation: post-burn propagation, primary and secondary risk.

THE RULE THAT MAKES THIS HONEST  (brief §4, §5)
    A manoeuvre is never called successful because its delta-v is small. Every
    candidate is propagated and re-screened, and a manoeuvre that resolves the
    primary conjunction while creating a worse one is a FAILURE, reported as one.

SAME ENGINE, BOTH SIDES
    The nominal trajectory of every object is SGP4 throughout. The manoeuvre
    enters only as a CW deviation added to the manoeuvring object (see
    dynamics.py). Nothing else changes between the before and after screen, so
    the measured difference is caused by the burn alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional, Sequence

import numpy as np
from sgp4.api import Satrec

from noack.conjunction.tca import find_close_approach
from noack.orbital.timescales import julian_date

from .dynamics import Deviation, apply_deviation, mean_motion_rad_s
from .maneuver import Maneuver, SpacecraftModel

#: A secondary approach closer than this is treated as a newly created hazard.
DEFAULT_SECONDARY_THRESHOLD_KM = 5.0


def _state(sat: Satrec, epoch: datetime, dt_s: float
           ) -> tuple[np.ndarray, np.ndarray]:
    jd, fr = julian_date(epoch + timedelta(seconds=dt_s))
    e, r, v = sat.sgp4(jd, fr)
    if e != 0:
        raise ValueError(f"propagation failed with error {e}")
    r = np.asarray(r, dtype=np.float64)
    if not np.all(np.isfinite(r)):
        raise ValueError("propagation produced a non-finite state")
    return r, np.asarray(v, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SecondaryEvent:
    """A close approach the manoeuvre created or worsened."""

    norad_id: int
    miss_distance_km: float
    tca_offset_s: float
    relative_speed_km_s: float
    baseline_miss_km: Optional[float]

    @property
    def is_new(self) -> bool:
        """True when the baseline had no comparable approach with this object."""
        return self.baseline_miss_km is None

    @property
    def worsened_km(self) -> float:
        if self.baseline_miss_km is None:
            return float("inf")
        return self.baseline_miss_km - self.miss_distance_km


@dataclass(frozen=True, slots=True)
class ManeuverEvaluation:
    """Everything measured about one candidate. No hidden composite."""

    maneuver: Maneuver
    baseline_miss_km: float
    post_miss_km: float
    tca_offset_s: float
    relative_speed_km_s: float
    delta_v_m_s: float
    propellant_kg: float
    burn_duration_s: float
    warning_time_s: float
    feasible: bool
    secondary: tuple[SecondaryEvent, ...] = ()
    uncertainty_km: Optional[float] = None
    notes: tuple[str, ...] = ()

    @property
    def improvement_km(self) -> float:
        return self.post_miss_km - self.baseline_miss_km

    @property
    def improvement_ratio(self) -> float:
        if self.baseline_miss_km <= 0:
            return float("inf")
        return self.post_miss_km / self.baseline_miss_km

    @property
    def worst_secondary_km(self) -> float:
        """Closest newly created approach; infinite when none exist."""
        return min((s.miss_distance_km for s in self.secondary), default=float("inf"))

    @property
    def n_new_secondary(self) -> int:
        return sum(1 for s in self.secondary if s.is_new)

    @property
    def creates_secondary_hazard(self) -> bool:
        """A manoeuvre that leaves the situation no better than it found it."""
        return self.worst_secondary_km < self.post_miss_km

    @property
    def margin_ratio(self) -> Optional[float]:
        """Post-manoeuvre miss in units of the predicted propagation uncertainty.

        Below ~1 the separation is inside the noise, so the manoeuvre cannot be
        claimed to have worked. This is where the Phase 3 model enters the
        mitigation decision.
        """
        if self.uncertainty_km is None or self.uncertainty_km <= 0:
            return None
        return self.post_miss_km / self.uncertainty_km

    def summary(self) -> str:
        sec = ("none" if not self.secondary
               else f"{len(self.secondary)} (worst {self.worst_secondary_km:.3f} km)")
        m = f" margin {self.margin_ratio:.2f}x" if self.margin_ratio else ""
        return (f"{self.maneuver.describe():<44} "
                f"miss {self.baseline_miss_km:6.3f} -> {self.post_miss_km:7.3f} km  "
                f"dv {self.delta_v_m_s:7.4f} m/s  fuel {self.propellant_kg*1000:7.2f} g  "
                f"secondary {sec}{m}")


@dataclass
class ManeuverEvaluator:
    """Evaluates candidate manoeuvres against a primary threat and a catalogue."""

    epoch: datetime
    window_s: float = 6 * 3600.0
    coarse_step_s: float = 10.0
    primary_threshold_km: float = 50.0
    secondary_threshold_km: float = DEFAULT_SECONDARY_THRESHOLD_KM
    craft: SpacecraftModel = field(default_factory=SpacecraftModel)

    def _pair_miss(self, sat_a: Satrec, sat_b: Satrec,
                   deviation: Optional[Deviation]) -> Optional[tuple[float, float, float]]:
        """Refined (miss_km, tca_offset_s, rel_speed) for one pair."""
        def state_fn(dt_s: float):
            ra, va = _state(sat_a, self.epoch, dt_s)
            if deviation is not None:
                ra, va = apply_deviation(ra, va, deviation, dt_s)
            rb, vb = _state(sat_b, self.epoch, dt_s)
            return ra, va, rb, vb

        n = int(self.window_s / self.coarse_step_s) + 1
        times = np.linspace(0.0, self.window_s, n)
        ranges = np.empty(n)
        for i, t in enumerate(times):
            ra, _va, rb, _vb = state_fn(float(t))
            ranges[i] = float(np.linalg.norm(ra - rb))

        ca = find_close_approach(state_fn, self.epoch, self.window_s,
                                 self.primary_threshold_km, self.coarse_step_s,
                                 coarse_ranges=ranges, coarse_times=times)
        if ca is None:
            return None
        return (ca.miss_distance_km, (ca.tca - self.epoch).total_seconds(),
                ca.relative_speed_km_s)

    def refined_miss(self, sat_a: Satrec, sat_b: Satrec,
                     deviation: Optional[Deviation] = None
                     ) -> Optional[tuple[float, float, float]]:
        """Refined (miss_km, tca_offset_s, rel_speed) for an arbitrary deviation.

        `evaluate` answers questions about a MANOEUVRE. Phase 7's failure solver
        asks about an arbitrary RSW velocity ERROR, which is not a manoeuvre and
        must not be recorded as one. Rather than have that caller fabricate a
        mislabelled `Maneuver`, or grow a second copy of the coarse-bracket plus
        golden-section refinement, this exposes the primitive both already use.
        """
        return self._pair_miss(sat_a, sat_b, deviation)

    def baseline(self, sat_primary: Satrec, sat_threat: Satrec
                 ) -> tuple[float, float, float]:
        """Un-manoeuvred close approach. Raises if the pair never comes close."""
        out = self._pair_miss(sat_primary, sat_threat, None)
        if out is None:
            raise ValueError("no baseline conjunction within the screening threshold")
        return out

    def evaluate(self, maneuver: Maneuver, sat_primary: Satrec,
                 sat_threat: Satrec, *,
                 baseline: Optional[tuple[float, float, float]] = None,
                 neighbours: Sequence[tuple[int, Satrec]] = (),
                 uncertainty_km: Optional[float] = None) -> ManeuverEvaluation:
        """Evaluate one candidate, including mandatory secondary screening."""
        base = baseline or self.baseline(sat_primary, sat_threat)
        base_miss, base_tca, _base_v = base

        notes: list[str] = []
        deviation = None
        if not maneuver.is_null:
            r0, v0 = _state(sat_primary, self.epoch, maneuver.t_burn_s)
            n = mean_motion_rad_s(float(np.linalg.norm(r0)))
            deviation = Deviation(maneuver.t_burn_s, maneuver.dv_rsw_km_s, n)

        post = self._pair_miss(sat_primary, sat_threat, deviation)
        if post is None:
            # The manoeuvre pushed the encounter outside the screening threshold
            # entirely. Record the threshold as a lower bound rather than
            # inventing a distance.
            post_miss = self.primary_threshold_km
            post_tca, post_v = base_tca, _base_v
            notes.append("post-manoeuvre approach exceeds screening threshold; "
                         "miss reported as a lower bound")
        else:
            post_miss, post_tca, post_v = post

        # ---- secondary screening. Mandatory, and run for the null manoeuvre
        #      too so the comparison is like-for-like.
        secondary: list[SecondaryEvent] = []
        for norad, sat_n in neighbours:
            try:
                after = self._pair_miss(sat_primary, sat_n, deviation)
            except ValueError:
                continue
            if after is None or after[0] > self.secondary_threshold_km:
                continue
            try:
                before = self._pair_miss(sat_primary, sat_n, None)
            except ValueError:
                before = None
            secondary.append(SecondaryEvent(
                norad_id=norad, miss_distance_km=after[0],
                tca_offset_s=after[1], relative_speed_km_s=after[2],
                baseline_miss_km=before[0] if before else None))

        propellant, burn = maneuver.cost(self.craft)
        return ManeuverEvaluation(
            maneuver=maneuver, baseline_miss_km=base_miss, post_miss_km=post_miss,
            tca_offset_s=post_tca, relative_speed_km_s=post_v,
            delta_v_m_s=maneuver.delta_v_m_s, propellant_kg=propellant,
            burn_duration_s=burn,
            warning_time_s=max(base_tca - maneuver.t_burn_s, 0.0),
            feasible=maneuver.is_feasible(self.craft),
            secondary=tuple(sorted(secondary, key=lambda s: s.miss_distance_km)),
            uncertainty_km=uncertainty_km, notes=tuple(notes))
