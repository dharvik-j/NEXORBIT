"""Multi-objective comparison of manoeuvre candidates.

NO SINGLE UNEXPLAINED NUMBER  (brief §9)
    Every objective is reported separately. A composite exists, its weights are
    configurable, and it is never the only thing returned. The Pareto front is
    computed first because it is the honest answer to "which options are worth
    considering" — it needs no weights at all.

OBJECTIVES (all minimised)
    residual_risk    1 / post-manoeuvre miss distance
    secondary_risk   1 / closest newly created approach
    delta_v          propellant cost
    burn_time        operational cost
    Warning margin is handled as a CONSTRAINT, not an objective: a manoeuvre
    that cannot be executed in the time available is infeasible, not merely
    expensive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from .evaluate import ManeuverEvaluation

#: Default composite weights. Exposed and overridable; not tuned to flatter any
#: particular option.
DEFAULT_WEIGHTS = {"residual": 0.40, "secondary": 0.35,
                   "delta_v": 0.15, "burn_time": 0.10}


@dataclass(frozen=True, slots=True)
class Objectives:
    """One candidate's objective vector, all in [0, 1], all minimised."""

    residual: float
    secondary: float
    delta_v: float
    burn_time: float

    def as_dict(self) -> dict[str, float]:
        return {"residual": self.residual, "secondary": self.secondary,
                "delta_v": self.delta_v, "burn_time": self.burn_time}

    def vector(self) -> np.ndarray:
        return np.array([self.residual, self.secondary,
                         self.delta_v, self.burn_time])


def objectives_for(ev: ManeuverEvaluation, *,
                   safe_distance_km: float = 25.0,
                   dv_scale_m_s: float = 1.0,
                   burn_scale_s: float = 600.0) -> Objectives:
    """Normalise one evaluation into comparable objectives.

    `safe_distance_km` is the separation beyond which extra distance stops
    buying safety, so residual risk saturates rather than rewarding ever-larger
    burns indefinitely.
    """
    residual = float(np.clip(1.0 - ev.post_miss_km / safe_distance_km, 0.0, 1.0))
    worst = ev.worst_secondary_km
    secondary = (0.0 if not np.isfinite(worst)
                 else float(np.clip(1.0 - worst / safe_distance_km, 0.0, 1.0)))
    return Objectives(
        residual=residual, secondary=secondary,
        delta_v=float(np.clip(ev.delta_v_m_s / dv_scale_m_s, 0.0, 1.0)),
        burn_time=float(np.clip(ev.burn_duration_s / burn_scale_s, 0.0, 1.0)))


def dominates(a: Objectives, b: Objectives) -> bool:
    """True when a is at least as good on every objective and better on one."""
    va, vb = a.vector(), b.vector()
    return bool(np.all(va <= vb) and np.any(va < vb))


@dataclass(frozen=True, slots=True)
class RankedOption:
    """A candidate with its objectives, composite score, and Pareto status."""

    evaluation: ManeuverEvaluation
    objectives: Objectives
    composite: float
    on_pareto_front: bool
    rejected_reason: Optional[str] = None

    @property
    def viable(self) -> bool:
        return self.rejected_reason is None

    def line(self) -> str:
        flag = "PARETO" if self.on_pareto_front else "      "
        rej = f"  REJECTED: {self.rejected_reason}" if self.rejected_reason else ""
        return (f"{flag} {self.composite:6.4f}  {self.evaluation.summary()}{rej}")


def reject_reason(ev: ManeuverEvaluation, *,
                  min_acceptable_miss_km: float,
                  require_improvement: bool,
                  target_miss_km: Optional[float] = None) -> Optional[str]:
    """Hard constraints. These are rejections, not score penalties.

    A manoeuvre that creates a worse hazard than it resolves is not a
    low-scoring option — it is not an option (brief §5).
    """
    if not ev.feasible:
        return "delta-v exceeds propellant budget"
    if ev.warning_time_s <= 0:
        return "burn would occur at or after TCA"
    if not ev.maneuver.is_null:
        if ev.creates_secondary_hazard:
            return (f"creates a closer approach ({ev.worst_secondary_km:.3f} km) "
                    f"than it resolves ({ev.post_miss_km:.3f} km)")
        if ev.worst_secondary_km < min_acceptable_miss_km:
            return (f"secondary approach {ev.worst_secondary_km:.3f} km below "
                    f"the {min_acceptable_miss_km:.1f} km floor")
        if require_improvement and ev.post_miss_km <= ev.baseline_miss_km:
            return "does not increase the miss distance"
        if target_miss_km is not None and ev.post_miss_km < target_miss_km:
            # Mitigation means REACHING a safe separation, not improving by a
            # millimetre. Without this, the cheapest possible burn wins on cost
            # while achieving nothing operationally useful - which is exactly
            # what the first flagship build produced (4.830 -> 4.831 km).
            return (f"reaches only {ev.post_miss_km:.3f} km, below the "
                    f"{target_miss_km:.1f} km mitigation target")
    return None


def rank(evaluations: Sequence[ManeuverEvaluation], *,
         weights: Optional[dict[str, float]] = None,
         safe_distance_km: float = 25.0,
         min_acceptable_miss_km: float = 1.0,
         require_improvement: bool = True,
         target_miss_km: Optional[float] = None) -> list[RankedOption]:
    """Score, constrain, and order candidates. Viable options come first."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    total = sum(w.values())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    w = {k: v / total for k, v in w.items()}

    objs = [objectives_for(e, safe_distance_km=safe_distance_km)
            for e in evaluations]
    reasons = [reject_reason(e, min_acceptable_miss_km=min_acceptable_miss_km,
                             require_improvement=require_improvement,
                             target_miss_km=target_miss_km)
               for e in evaluations]

    viable_idx = [i for i, r in enumerate(reasons) if r is None]
    front = set()
    for i in viable_idx:
        if not any(dominates(objs[j], objs[i]) for j in viable_idx if j != i):
            front.add(i)

    out = []
    for i, (ev, ob, rj) in enumerate(zip(evaluations, objs, reasons)):
        comp = sum(w[k] * v for k, v in ob.as_dict().items())
        out.append(RankedOption(ev, ob, comp, i in front, rj))

    out.sort(key=lambda o: (o.rejected_reason is not None,
                            not o.on_pareto_front, o.composite))
    return out


def pareto_front(ranked: Sequence[RankedOption]) -> list[RankedOption]:
    return [r for r in ranked if r.on_pareto_front and r.viable]


def compare_table(ranked: Sequence[RankedOption], limit: int = 10) -> str:
    """Render the trade-off so a human can see it, not just the winner."""
    lines = [f"{'':6} {'score':>6}  {'manoeuvre':<44} "
             f"{'residual':>9} {'secondary':>10} {'dv':>7} {'burn':>7}"]
    for r in ranked[:limit]:
        o = r.objectives
        flag = "PARETO" if r.on_pareto_front else ""
        name = r.evaluation.maneuver.describe()
        lines.append(f"{flag:6} {r.composite:6.4f}  {name:<44} "
                     f"{o.residual:>9.3f} {o.secondary:>10.3f} "
                     f"{o.delta_v:>7.3f} {o.burn_time:>7.3f}"
                     + (f"   REJECTED: {r.rejected_reason}"
                        if r.rejected_reason else ""))
    return "\n".join(lines)
