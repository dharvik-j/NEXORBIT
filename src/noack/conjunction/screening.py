"""Broad-phase conjunction screening — reject impossible pairs cheaply.

THE PROBLEM PHASE 1 MEASURED
    24,907 objects is 310,166,871 unique pairs. Evaluating each is infeasible,
    and Phase 1 concluded the binding constraint at catalogue scale is the pair
    enumeration itself, not propagation. So the cost must be removed
    algorithmically before any language-level optimisation is considered.

THE FILTER — apogee/perigee overlap (Hoots-style geometric pre-filter)
    Two objects can only approach within `threshold` if their radial shells
    overlap. Object A spans [perigee_A, apogee_A]; B spans [perigee_B, apogee_B].
    If those intervals are disjoint by more than the threshold, no conjunction is
    geometrically possible at ANY time, without propagating either object.

    This is exact, not heuristic: it produces no false negatives for the
    two-body geometry it tests. Perturbations change the shells slowly, so a
    pad is applied to absorb drift over the screening window.

    Implemented by sorting on perigee and sweeping, which is O(N log N) plus the
    surviving pairs, rather than O(N^2).

WHAT IT DELIBERATELY DOES NOT DO
    It does not filter on phasing or node geometry. Two objects in the same
    shell but never in the same place still survive to the fine stage. That is
    correct behaviour for a broad phase: it must not discard a real encounter to
    save time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import numpy as np

from noack.orbital.regimes import OrbitShape


@dataclass(frozen=True, slots=True)
class ScreeningStats:
    """What the broad phase actually did. Reported, never assumed."""

    n_objects: int
    total_possible_pairs: int
    candidate_pairs: int
    rejected_pairs: int
    seconds: float

    @property
    def reduction(self) -> float:
        if self.total_possible_pairs == 0:
            return 0.0
        return self.rejected_pairs / self.total_possible_pairs

    def describe(self) -> str:
        return (f"{self.n_objects:,} objects -> "
                f"{self.total_possible_pairs:,} possible pairs -> "
                f"{self.candidate_pairs:,} candidates "
                f"({self.reduction:.4%} rejected) in {self.seconds:.2f}s")


def shell_bounds(shapes: Sequence[OrbitShape]) -> tuple[np.ndarray, np.ndarray]:
    """Radial min/max for each object, in km from Earth's centre."""
    lo = np.array([s.perigee_radius_km for s in shapes], dtype=np.float64)
    hi = np.array([s.apogee_radius_km for s in shapes], dtype=np.float64)
    return lo, hi


def candidate_pairs(shapes: Sequence[OrbitShape], *,
                    pad_km: float = 100.0) -> np.ndarray:
    """Pairs whose radial shells overlap within ``pad_km``.

    ``pad_km`` absorbs perturbation drift and propagation error over the
    screening window. 100 km is generous against measured SGP4 growth of
    1-3 km/day, and the broad phase must err toward keeping pairs.

    Returns an (n, 2) array of index pairs, i < j.
    """
    lo, hi = shell_bounds(shapes)
    lo = lo - pad_km
    hi = hi + pad_km
    n = len(shapes)

    order = np.argsort(lo, kind="stable")
    lo_s, hi_s = lo[order], hi[order]

    # Sweep: for object i (sorted by lower bound), any j > i can only overlap
    # while lo_s[j] <= hi_s[i]. Because lo_s is sorted, that is a contiguous
    # run ending at searchsorted, so the scan never touches the whole catalogue.
    out_i: list[np.ndarray] = []
    out_j: list[np.ndarray] = []
    ends = np.searchsorted(lo_s, hi_s, side="right")
    for i in range(n - 1):
        end = int(ends[i])
        if end <= i + 1:
            continue
        j = np.arange(i + 1, end, dtype=np.int64)
        keep = hi_s[j] >= lo_s[i]        # symmetric overlap check
        if keep.any():
            j = j[keep]
            out_i.append(np.full(j.shape, i, dtype=np.int64))
            out_j.append(j)

    if not out_i:
        return np.empty((0, 2), dtype=np.int64)

    ii = order[np.concatenate(out_i)]
    jj = order[np.concatenate(out_j)]
    lo_pair = np.minimum(ii, jj)
    hi_pair = np.maximum(ii, jj)
    return np.column_stack([lo_pair, hi_pair])


def filter_by_period(pairs: np.ndarray, shapes: Sequence[OrbitShape], *,
                     max_ratio: float = 50.0) -> np.ndarray:
    """Drop pairs with wildly incompatible periods.

    A very short-period object and a very long-period one share a shell only
    briefly and at extreme relative velocity. This is a coarse economy measure,
    kept permissive by default so it removes almost nothing unless asked.
    """
    if len(pairs) == 0:
        return pairs
    p = np.array([s.period_s for s in shapes])
    a, b = p[pairs[:, 0]], p[pairs[:, 1]]
    ratio = np.maximum(a, b) / np.minimum(a, b)
    return pairs[ratio <= max_ratio]


def screen(shapes: Sequence[OrbitShape], *, pad_km: float = 100.0,
           max_period_ratio: Optional[float] = None) -> tuple[np.ndarray, ScreeningStats]:
    """Run the broad phase and report what it did."""
    import time
    n = len(shapes)
    total = n * (n - 1) // 2
    t0 = time.perf_counter()
    pairs = candidate_pairs(shapes, pad_km=pad_km)
    if max_period_ratio is not None:
        pairs = filter_by_period(pairs, shapes, max_ratio=max_period_ratio)
    dt = time.perf_counter() - t0
    return pairs, ScreeningStats(n, total, len(pairs), total - len(pairs), dt)


# ==========================================================================
# Stage 2 — orbit-path filter (mutual node geometry).
#
# The shell filter alone is too weak in LEO: most LEO objects share an altitude
# band, so it rejected only 79% of pairs on a real 19,141-object catalogue,
# leaving 38 million candidates. A second geometric stage is required.
#
# THE GEOMETRY
#   Two orbital planes intersect along a line - the mutual node line, in the
#   direction h_A x h_B. Away from that line the orbits are separated in the
#   out-of-plane direction, so the closest the two PATHS can ever come (ignoring
#   timing entirely) is attained at one of the two mutual nodes.
#
#   At a mutual node each orbit has a definite radius, from the conic equation
#   r = p / (1 + e cos(nu)) with nu measured from that orbit's perigee. If the
#   two radii differ by more than the threshold at BOTH nodes, the paths never
#   come close and no propagation can produce a conjunction.
#
# EXACTNESS
#   This is a necessary condition, not a sufficient one: passing the filter does
#   not mean an encounter occurs, only that the geometry permits one. It
#   produces no false negatives for two-body motion, which is the property a
#   broad phase must have.
#
#   Near-coplanar pairs have a degenerate node line. Those are passed through
#   rather than tested, because the filter's assumption does not hold there.
# ==========================================================================

def orbital_basis(inc_deg: np.ndarray, raan_deg: np.ndarray,
                  argp_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit angular-momentum vectors and perigee directions, in the inertial frame."""
    i = np.radians(inc_deg)
    O = np.radians(raan_deg)
    w = np.radians(argp_deg)
    si, ci = np.sin(i), np.cos(i)
    sO, cO = np.sin(O), np.cos(O)
    sw, cw = np.sin(w), np.cos(w)

    h = np.column_stack([si * sO, -si * cO, ci])
    p_hat = np.column_stack([cO * cw - sO * sw * ci,
                             sO * cw + cO * sw * ci,
                             sw * si])
    return h, p_hat


def orbit_path_min_distance(pairs: np.ndarray, sma_km: np.ndarray,
                            ecc: np.ndarray, inc_deg: np.ndarray,
                            raan_deg: np.ndarray, argp_deg: np.ndarray,
                            coplanar_tol: float = 1e-6) -> np.ndarray:
    """Minimum distance between two orbit PATHS, per pair.

    Returns NaN for near-coplanar pairs, which the caller must treat as passing.
    """
    h, p_hat = orbital_basis(inc_deg, raan_deg, argp_deg)
    a_i, b_i = pairs[:, 0], pairs[:, 1]

    node = np.cross(h[a_i], h[b_i])
    node_norm = np.linalg.norm(node, axis=1)
    coplanar = node_norm < coplanar_tol
    safe = np.where(coplanar, 1.0, node_norm)
    node = node / safe[:, None]

    semi_latus = sma_km * (1.0 - ecc ** 2)

    best = np.full(len(pairs), np.inf)
    for sign in (1.0, -1.0):
        u = sign * node
        cos_nu_a = np.einsum("ij,ij->i", u, p_hat[a_i])
        cos_nu_b = np.einsum("ij,ij->i", u, p_hat[b_i])
        ra = semi_latus[a_i] / (1.0 + ecc[a_i] * np.clip(cos_nu_a, -1.0, 1.0))
        rb = semi_latus[b_i] / (1.0 + ecc[b_i] * np.clip(cos_nu_b, -1.0, 1.0))
        best = np.minimum(best, np.abs(ra - rb))

    best[coplanar] = np.nan
    return best


def filter_by_orbit_path(pairs: np.ndarray, shapes: Sequence[OrbitShape],
                         raan_deg: np.ndarray, argp_deg: np.ndarray,
                         threshold_km: float) -> np.ndarray:
    """Keep only pairs whose orbit paths can come within ``threshold_km``."""
    if len(pairs) == 0:
        return pairs
    sma = np.array([s.sma_km for s in shapes])
    ecc = np.array([s.eccentricity for s in shapes])
    inc = np.array([s.inclination_deg for s in shapes])
    d = orbit_path_min_distance(pairs, sma, ecc, inc, raan_deg, argp_deg)
    keep = np.isnan(d) | (d <= threshold_km)      # NaN = coplanar = pass through
    return pairs[keep]
