"""Close-approach detection: coarse scan then TCA refinement.

WHY NOT `distance < threshold` AT SAMPLED TIMES  (brief §10, §11)
    Phase 1 measured the failure: a 10 s step against a 1 km threshold gives a
    2.6% detection duty cycle in LEO, because objects move 76 km between
    samples. ~97% of real conjunctions are invisible to that method, and the
    ones it does find are luck.

TWO-STAGE METHOD
    COARSE   sample relative range on a grid sized by the RELATIVE MOTION
             timescale, and locate every local minimum. Range between two
             orbiting objects is smooth on that timescale, so a step of a
             fraction of the shorter orbital period brackets every minimum.
    REFINE   golden-section search on |r_rel(t)| inside each bracket, giving
             sub-second TCA in ~25 evaluations.

    A COMMON MISTAKE, AVOIDED HERE
        It is tempting to size the coarse step so that an object cannot cross
        the threshold sphere between samples: 2*threshold/closing_speed. For a
        5 km threshold that is 0.16 s, which over a 24-hour window is 540,000
        samples per pair — around 8 billion propagations for a realistic
        candidate set. Infeasible, and unnecessary.

        The coarse pass does not need to resolve the threshold crossing. It only
        needs to BRACKET the minimum, and minima are separated by the synodic
        period (minutes to hours), not by the crossing time. Refinement then
        resolves the depth. This is what makes the search affordable without
        reintroducing the Phase 1 sampling failure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Optional

import numpy as np

INV_PHI = (math.sqrt(5.0) - 1.0) / 2.0

#: Fastest physically relevant closing speed: two objects meeting head-on in
#: low Earth orbit, ~7.8 km/s each.
MAX_CLOSING_SPEED_KM_S = 15.6


@dataclass(frozen=True, slots=True)
class CloseApproach:
    """One refined close approach between two objects."""

    tca: datetime
    miss_distance_km: float
    relative_speed_km_s: float
    rel_position_km: np.ndarray
    rel_velocity_km_s: np.ndarray
    position_a_km: np.ndarray
    position_b_km: np.ndarray
    velocity_a_km_s: np.ndarray
    velocity_b_km_s: np.ndarray
    coarse_step_s: float
    refine_evaluations: int

    @property
    def encounter_angle_deg(self) -> float:
        """Angle between the two velocity vectors.

        Near 0 deg is a co-orbital overtake (low relative speed); near 180 deg
        is head-on, which is where the energy is.
        """
        a, b = self.velocity_a_km_s, self.velocity_b_km_s
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return float("nan")
        return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


def coarse_step_seconds(period_a_s: float, period_b_s: float,
                        samples_per_period: float = 20.0) -> float:
    """Coarse step from the relative-motion timescale.

    The shorter of the two orbital periods governs how fast the geometry can
    change. Twenty samples per period resolves the range curve well enough to
    bracket every local minimum, and is independent of the detection threshold —
    which is what keeps the cost bounded.
    """
    if period_a_s <= 0 or period_b_s <= 0:
        raise ValueError("orbital periods must be positive")
    return min(period_a_s, period_b_s) / samples_per_period


def local_minima(values: np.ndarray) -> np.ndarray:
    """Indices of strict local minima, including the endpoints when descending."""
    if len(values) < 2:
        return np.array([], dtype=np.int64)
    idx = []
    if values[0] < values[1]:
        idx.append(0)
    interior = np.flatnonzero((values[1:-1] < values[:-2]) & (values[1:-1] <= values[2:]))
    idx.extend((interior + 1).tolist())
    if values[-1] < values[-2]:
        idx.append(len(values) - 1)
    return np.array(sorted(set(idx)), dtype=np.int64)


def _golden_min(f: Callable[[float], float], lo: float, hi: float,
                tol_s: float) -> tuple[float, float, int]:
    """Golden-section minimisation of a unimodal f on [lo, hi]."""
    a, b = lo, hi
    c = b - INV_PHI * (b - a)
    d = a + INV_PHI * (b - a)
    fc, fd = f(c), f(d)
    n = 2
    while abs(b - a) > tol_s:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - INV_PHI * (b - a)
            fc = f(c); n += 1
        else:
            a, c, fc = c, d, fd
            d = a + INV_PHI * (b - a)
            fd = f(d); n += 1
    t = (a + b) / 2.0
    return t, f(t), n + 1


def find_close_approach(state_fn: Callable[[float], tuple[np.ndarray, np.ndarray,
                                                          np.ndarray, np.ndarray]],
                        t_start: datetime, window_s: float,
                        threshold_km: float, step_s: float, *,
                        tol_s: float = 0.05,
                        coarse_ranges: Optional[np.ndarray] = None,
                        coarse_times: Optional[np.ndarray] = None
                        ) -> Optional[CloseApproach]:
    """Find the deepest close approach in a window, or None if none is inside.

    ``state_fn(dt_seconds)`` returns (r_a, v_a, r_b, v_b) in km and km/s in one
    consistent frame. The caller owns propagation, so this function never
    touches a frame or an epoch — that contract stays with the orbital layer.

    ``coarse_ranges``/``coarse_times`` let a caller supply an already-vectorised
    coarse scan, which is how the pipeline avoids a Python loop over the grid.
    """
    if coarse_ranges is None or coarse_times is None:
        n_steps = int(math.ceil(window_s / step_s)) + 1
        coarse_times = np.linspace(0.0, window_s, n_steps)
        coarse_ranges = np.empty(n_steps)
        for i, t in enumerate(coarse_times):
            ra, _va, rb, _vb = state_fn(float(t))
            coarse_ranges[i] = float(np.linalg.norm(ra - rb))

    def dist(t: float) -> float:
        ra, _va, rb, _vb = state_fn(t)
        return float(np.linalg.norm(ra - rb))

    minima = local_minima(coarse_ranges)
    if len(minima) == 0:
        # A range curve with no strict local minimum — monotonic, or exactly
        # flat (co-orbital objects holding a constant separation). The global
        # sampled minimum is then the correct bracket.
        minima = np.array([int(np.argmin(coarse_ranges))], dtype=np.int64)

    best: Optional[tuple[float, float, int]] = None
    for k in minima:
        lo = coarse_times[max(int(k) - 1, 0)]
        hi = coarse_times[min(int(k) + 1, len(coarse_times) - 1)]
        if hi <= lo:
            continue
        t_min, d_min, n_eval = _golden_min(dist, float(lo), float(hi), tol_s)
        if best is None or d_min < best[1]:
            best = (t_min, d_min, n_eval)

    if best is None or best[1] > threshold_km:
        return None

    t_min, d_min, n_eval = best
    ra, va, rb, vb = state_fn(t_min)
    rel_r, rel_v = ra - rb, va - vb
    return CloseApproach(
        tca=t_start + timedelta(seconds=float(t_min)),
        miss_distance_km=float(d_min),
        relative_speed_km_s=float(np.linalg.norm(rel_v)),
        rel_position_km=rel_r, rel_velocity_km_s=rel_v,
        position_a_km=ra, position_b_km=rb,
        velocity_a_km_s=va, velocity_b_km_s=vb,
        coarse_step_s=float(step_s), refine_evaluations=n_eval,
    )
