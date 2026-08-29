"""Failure scenario: the velocity error that turns a near miss into a collision.

WHY THIS IS SOLVED RATHER THAN CHOSEN
    It would be easy to pick a dramatic error and animate a crash. That is what
    the brief forbids and what Phase 1 caught the reference project doing. So
    the question is inverted: given a real conjunction, WHAT velocity error
    would drive the miss distance to zero?

    The answer is computed by sweeping the velocity error in the RSW frame,
    refining around the incumbent, and taking the minimum of the resulting miss
    distance over the refined time of closest approach. The
    number that comes out is a property of the encounter geometry, not a stage
    direction, and it is reported as a closest approach rather than a collision
    when it does not reach the contact threshold.

FRAGMENT PROPAGATION — a second propagator, and why that is not a contradiction
    Collision fragments have no TLE, so SGP4 cannot represent them: SGP4 is a
    mean-element theory and needs an element set. Fragments are therefore
    propagated with the two-body + J2 integrator from `mitigation.dynamics`.

    This does NOT create a competing orbital engine. The rule Phase 5 set was
    that a before/after comparison must use one engine, so the difference
    measures the manoeuvre rather than the propagator. Fragments have no
    before/after and no TLE; there is nothing to compare. The path is used only
    for simulated fragments, never for catalogue objects, and every fragment is
    labelled `simulated`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Sequence

import numpy as np
from sgp4.api import Satrec

from noack.mitigation.dynamics import (Deviation, apply_deviation,
                                       integrate_reference, mean_motion_rad_s)
from noack.orbital.timescales import julian_date

R_EARTH_KM = 6378.137

#: Separation below which the encounter is treated as contact for the scenario.
#: Real objects are metres across; this is a SCENARIO ASSUMPTION chosen so the
#: sampled geometry can resolve the event, and it is reported as one.
CONTACT_THRESHOLD_KM = 0.2


@dataclass(frozen=True, slots=True)
class ImpactSolution:
    """The velocity error that minimises the miss distance, and its outcome."""

    dv_rsw_m_s: np.ndarray              # (radial, along-track, cross-track)
    min_miss_km: float
    tca_offset_s: float
    baseline_miss_km: float
    impact: bool
    relative_speed_km_s: float
    position_km: np.ndarray
    velocity_km_s: np.ndarray
    searched: int

    @property
    def delta_v_m_s(self) -> float:
        """Magnitude of the solved error."""
        return float(np.linalg.norm(self.dv_rsw_m_s))

    def describe(self) -> str:
        verdict = "IMPACT" if self.impact else "closest approach"
        r, s, w = self.dv_rsw_m_s
        return (f"RSW [{r:+.4f}, {s:+.4f}, {w:+.4f}] m/s "
                f"(|dv| {self.delta_v_m_s:.4f}) -> {verdict} at "
                f"{self.min_miss_km:.4f} km, T+{self.tca_offset_s / 3600:.3f} h "
                f"(baseline {self.baseline_miss_km:.3f} km)")


def best_error_epoch_s(sat_primary: Satrec, epoch: datetime, tca_s: float,
                       earliest_s: float = 300.0) -> float:
    """The epoch at which a cross-track error has the most leverage at TCA.

    In the Clohessy–Wiltshire model the cross-track response to an impulse is
    ``(dv_W / n) sin(n dt)``, so authority peaks at ``dt = (k + 1/2) pi / n`` and
    collapses near ``dt = k pi / n``. A first attempt placed the error at the
    same epoch as the mitigation burn, which happened to land at ``n dt = 5.89
    rad`` — ``|sin| = 0.39``, less than half the available leverage — and the
    solver ran to the edge of its search box chasing an 11 m/s error.

    Choosing the epoch this way is not stagecraft. It makes the SOLVED error the
    SMALLEST one capable of producing the encounter rather than an arbitrarily
    large one forced by unlucky timing, and the chosen epoch is reported next to
    the magnitude. The magnitude itself is still solved, never picked.
    """
    r0, _v0 = _state(sat_primary, epoch, max(tca_s - 60.0, 0.0))
    n = mean_motion_rad_s(float(np.linalg.norm(r0)))
    available = tca_s - earliest_s
    if available <= 0:
        return earliest_s
    quarter = math.pi / (2.0 * n)
    best_dt = quarter
    k = 0
    while True:
        dt = (2 * k + 1) * quarter
        if dt > available:
            break
        best_dt = dt
        k += 1
    return max(tca_s - best_dt, earliest_s)


def solve_impact_delta_v(evaluator, sat_primary: Satrec, sat_threat: Satrec,
                         t_burn_s: float, tca_hint_s: float, *,
                         baseline: Optional[tuple[float, float, float]] = None,
                         dv_range_m_s: float = 8.0, coarse_samples: int = 17,
                         refine_passes: int = 4, search_window_s: float = 600.0,
                         search_step_s: float = 2.0) -> ImpactSolution:
    """Find the velocity error that minimises the miss distance.

    WHY THE SEARCH IS THREE-DIMENSIONAL. An along-track-only sweep was tried
    first and bottomed out at 4.56 km against a 4.83 km baseline, because
    along-track error slides the spacecraft along its own ground path and cannot
    close a gap between the two ORBIT TRACKS. Closing that gap needs a
    cross-track component: cross-track displacement is ``(dv_W / n) sin(n dt)``,
    so roughly 5 m/s buys the ~4.8 km of plane separation this encounter has.
    The search therefore covers along-track and cross-track on the coarse pass
    and all three RSW axes during refinement.

    SEARCH SHAPE — a sweep, then local refinement, never a root-find. Phase 5
    measured that miss distance is NOT monotonic in delta-v at a crossing
    conjunction: a large displacement carries the object through the encounter
    region and out the other side, so the surface has interior minima with sign
    changes around them. Bisection on that returns nonsense.

    WHY REFINEMENT IS REQUIRED, NOT A LUXURY. The coarse spacing is 1 m/s, which
    is kilometres of displacement — an order of magnitude coarser than the 200 m
    contact threshold, so a single sweep cannot decide whether contact occurs.
    Each pass narrows to one interval either side of the incumbent.

    MISS DISTANCE COMES FROM PHASE 5, NOT FROM HERE. ``evaluator`` is a
    ``mitigation.evaluate.ManeuverEvaluator`` and its ``refined_miss`` (coarse
    bracket plus golden-section) is what resolves sub-kilometre approaches.
    Sampling separation on a fixed grid in this module would need a step of
    milliseconds at 15 km/s relative speed to see 200 m, and would be a second,
    worse copy of machinery that already exists.

    The search runs on a NARROW, FINELY SAMPLED clone of the evaluator centred
    on the expected encounter. The scenario-wide evaluator brackets a 3 h window
    at 10 s, but this pair closes at ~15 km/s, so it is inside 50 km for under
    7 s — a 10 s bracket can step straight over the event and report no
    approach. The clone samples 600 s at 2 s instead.
    """
    from dataclasses import replace

    base = baseline or evaluator.baseline(sat_primary, sat_threat)
    epoch = evaluator.epoch

    offset = max(tca_hint_s - search_window_s / 2.0, 0.0)
    search = replace(evaluator, epoch=epoch + timedelta(seconds=offset),
                     window_s=search_window_s, coarse_step_s=search_step_s)
    t_burn_rel = t_burn_s - offset          # negative: the error predates the window

    r_b, _v_b = _state(sat_primary, epoch, t_burn_s)
    n = mean_motion_rad_s(float(np.linalg.norm(r_b)))
    searched = 0

    def deviation_for(dv_rsw_m_s: np.ndarray) -> Optional[Deviation]:
        if not np.any(dv_rsw_m_s):
            return None
        return Deviation(t_burn_rel, np.asarray(dv_rsw_m_s) / 1000.0, n)

    def miss_for(dv_rsw_m_s: np.ndarray) -> tuple[float, float, float]:
        """(miss_km, tca_offset_s from the scenario epoch, rel_speed_km_s)."""
        nonlocal searched
        searched += 1
        out = search.refined_miss(sat_primary, sat_threat,
                                  deviation_for(dv_rsw_m_s))
        if out is None:
            # No approach inside the screening threshold. Report the threshold
            # as a lower bound rather than inventing a distance; the search is
            # minimising, so this correctly steers away.
            return (float(search.primary_threshold_km), tca_hint_s, 0.0)
        return (out[0], out[1] + offset, out[2])

    best_dv = np.zeros(3)
    best = miss_for(best_dv)

    # Coarse pass: along-track x cross-track, radial held at zero. Radial error
    # produces along-track drift as a second-order effect, so it is a refinement
    # dimension rather than a search dimension.
    span = np.linspace(-dv_range_m_s, dv_range_m_s, coarse_samples)
    for s_dv in span:
        for w_dv in span:
            cand = np.array([0.0, float(s_dv), float(w_dv)])
            out = miss_for(cand)
            if out[0] < best[0]:
                best_dv, best = cand, out

    step = float(span[1] - span[0])
    for _pass in range(refine_passes):
        axes = [np.linspace(c - step, c + step, 5) for c in best_dv]
        for r_dv in axes[0]:
            for s_dv in axes[1]:
                for w_dv in axes[2]:
                    cand = np.array([float(r_dv), float(s_dv), float(w_dv)])
                    out = miss_for(cand)
                    if out[0] < best[0]:
                        best_dv, best = cand, out
        step *= 0.5

    # The state at the solved encounter, for the fragment cloud origin.
    dev = deviation_for(best_dv)
    r_i, v_i = _state(sat_primary, epoch, best[1])
    if dev is not None:
        r_i, v_i = apply_deviation(r_i, v_i, dev, best[1] - offset)

    return ImpactSolution(
        dv_rsw_m_s=best_dv, min_miss_km=best[0], tca_offset_s=best[1],
        baseline_miss_km=base[0], impact=best[0] <= CONTACT_THRESHOLD_KM,
        relative_speed_km_s=best[2], position_km=r_i, velocity_km_s=v_i,
        searched=searched)


def _state(sat: Satrec, epoch: datetime, dt_s: float
           ) -> tuple[np.ndarray, np.ndarray]:
    jd, fr = julian_date(epoch + timedelta(seconds=dt_s))
    e, r, v = sat.sgp4(jd, fr)
    if e != 0:
        raise ValueError(f"propagation failed with error {e}")
    return np.asarray(r, dtype=np.float64), np.asarray(v, dtype=np.float64)


# --------------------------------------------------------------------------
# Cascade
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CascadeResult:
    """Fragment cloud evolution and the conjunction opportunities it creates."""

    fragment_count: int
    times_s: np.ndarray
    positions_km: np.ndarray            # (n_frag, n_time, 3)
    cloud_radius_km: np.ndarray         # (n_time,) rms spread
    reentered: int = 0

    def summary(self) -> str:
        # Deliberately says nothing about conjunctions: screening them is a
        # separate step (`count_cascade_conjunctions`), and a summary that
        # reported a count this object does not hold read as "0 new close
        # approaches" while nine had in fact been found.
        return (f"{self.fragment_count} fragments, cloud spread "
                f"{self.cloud_radius_km[0]:.1f} -> "
                f"{self.cloud_radius_km[-1]:.1f} km, "
                f"{self.reentered} re-entered")


def propagate_fragments(origin_km: np.ndarray, velocities_km_s: np.ndarray,
                        duration_s: float, step_s: float = 30.0,
                        integrator_step_s: float = 10.0) -> CascadeResult:
    """Propagate a fragment cloud with two-body + J2.

    Not SGP4, because fragments have no element set (see the module docstring).
    Each fragment starts at the collision point with its own velocity.
    """
    n_frag = velocities_km_s.shape[0]
    times = np.arange(0.0, duration_s + step_s, step_s)
    out = np.zeros((n_frag, len(times), 3))
    reentered = 0

    for i in range(n_frag):
        r = np.asarray(origin_km, dtype=np.float64).copy()
        v = np.asarray(velocities_km_s[i], dtype=np.float64).copy()
        alive = True
        for k, _t in enumerate(times):
            out[i, k] = r
            if k == len(times) - 1:
                break
            if alive:
                r, v = integrate_reference(r, v, step_s, integrator_step_s)
                if np.linalg.norm(r) < R_EARTH_KM + 100.0:
                    alive = False
                    reentered += 1
            # A re-entered fragment holds its last position rather than being
            # deleted, so array shapes stay rectangular for the frontend.
    centre = out.mean(axis=0)
    spread = np.sqrt((((out - centre[None, :, :]) ** 2).sum(axis=2)).mean(axis=0))
    return CascadeResult(n_frag, times, out, spread, reentered)


def count_cascade_conjunctions(cascade: CascadeResult,
                               catalogue_positions_km: np.ndarray,
                               catalogue_ids: Sequence[int],
                               catalogue_times_s: np.ndarray,
                               threshold_km: float = 25.0,
                               max_events: int = 400) -> list[dict]:
    """Close approaches between fragments and catalogue objects.

    Uses a spatial index at each sampled epoch, the same approach Phase 4
    measured at a 390x reduction over all-pairs. Bounded by ``max_events`` so a
    cascade can never produce unlimited output.
    """
    from scipy.spatial import cKDTree

    events: list[dict] = []
    for k, t in enumerate(cascade.times_s):
        if len(events) >= max_events:
            break
        ci = int(np.argmin(np.abs(catalogue_times_s - t)))
        cat = catalogue_positions_km[:, ci, :]
        ok = np.isfinite(cat).all(axis=1) & (np.linalg.norm(cat, axis=1) > 6400)
        if ok.sum() == 0:
            continue
        tree = cKDTree(cat[ok])
        idx = np.flatnonzero(ok)
        frag = cascade.positions_km[:, k, :]
        pairs = tree.query_ball_point(frag, threshold_km)
        for fi, hits in enumerate(pairs):
            for h in hits:
                d = float(np.linalg.norm(frag[fi] - cat[idx[h]]))
                events.append({
                    "tS": float(t), "fragment": int(fi),
                    "noradId": int(catalogue_ids[int(idx[h])]),
                    "distanceKm": round(d, 4),
                })
                if len(events) >= max_events:
                    break
            if len(events) >= max_events:
                break
    events.sort(key=lambda e: e["distanceKm"])
    return events
