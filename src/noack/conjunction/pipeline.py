"""End-to-end conjunction screening pipeline.

    catalogue -> propagate -> spatio-temporal screen -> TCA refine -> ML -> events

WHY A SPATIO-TEMPORAL SCREEN
    Geometric pre-filters alone are not enough. Measured on a real 19,141-object
    catalogue (183,179,370 possible pairs):

        shell overlap only          62% rejected     69,554,168 candidates
        + orbit-path (mutual node)  74% rejected     47,791,969 candidates
        spatio-temporal index     98.7% rejected        469,802 candidates

    The reason is physical, not a defect in the geometric filters: LEO is
    crowded, so most shell-sharing orbit paths genuinely do come within tens of
    km somewhere. What eliminates the pairs is TIME — the two objects must be at
    the crossing point together. Indexing position at each coarse epoch tests
    space and time at once, which is why it wins by two orders of magnitude.

THE SCREENING RADIUS IS DERIVED, NOT CHOSEN
    Between two coarse samples separated by dt, two objects close at up to
    ~15.6 km/s (head-on LEO). A pair inside the threshold at some instant is
    therefore never further apart than v_max*dt/2 + threshold at the nearest
    sample. Querying that radius cannot miss an encounter — this is what stops
    the Phase 1 aliasing failure from returning.

DEPENDENCY DIRECTION  (brief §13)
    Orchestration imports both layers; neither imports the other. The Phase 2/3
    boundary tests still hold.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree
from sgp4.api import Satrec, SatrecArray

from noack.data.catalog import SpaceObject
from noack.orbital import regimes as rg
from noack.orbital.timescales import julian_date

from .events import ConjunctionEvent, ObjectRef, make_event_id
from .tca import CloseApproach, find_close_approach

FRAME = "TEME"
MAX_CLOSING_SPEED_KM_S = 15.6

#: Phase 1 (O-3) established that SGP4 error code 0 does not guarantee a
#: physical state: 17 catalogue objects returned code 0 with radii up to
#: 6.1e13 km. Validity is therefore checked on the state, not the code.
MIN_RADIUS_KM = 6400.0
MAX_RADIUS_KM = 1e5


@dataclass
class PipelineStats:
    """Measured cost of one screening run. Reported, never estimated."""

    n_objects: int = 0
    coarse_epochs: int = 0
    coarse_step_s: float = 0.0
    screening_radius_km: float = 0.0
    total_pairs: int = 0
    candidate_pairs: int = 0
    refined_pairs: int = 0
    events: int = 0
    invalid_states: int = 0
    t_propagate_s: float = 0.0
    t_index_s: float = 0.0
    t_refine_s: float = 0.0
    t_ml_s: float = 0.0
    peak_mb: float = 0.0

    @property
    def total_s(self) -> float:
        return self.t_propagate_s + self.t_index_s + self.t_refine_s + self.t_ml_s

    @property
    def reduction(self) -> float:
        return 1.0 - self.candidate_pairs / self.total_pairs if self.total_pairs else 0.0

    def describe(self) -> str:
        return (
            f"objects {self.n_objects:,} | coarse {self.coarse_epochs:,} epochs "
            f"@ {self.coarse_step_s:g}s, radius {self.screening_radius_km:.1f} km\n"
            f"  pairs {self.total_pairs:,} -> candidates {self.candidate_pairs:,} "
            f"({self.reduction:.4%} rejected, "
            f"{self.total_pairs / max(self.candidate_pairs, 1):,.0f}x) -> "
            f"refined {self.refined_pairs:,} -> events {self.events:,}\n"
            f"  propagate {self.t_propagate_s:.1f}s  index {self.t_index_s:.1f}s  "
            f"refine {self.t_refine_s:.1f}s  ml {self.t_ml_s:.1f}s  "
            f"total {self.total_s:.1f}s  peak {self.peak_mb:.0f} MB  "
            f"invalid states {self.invalid_states:,}")


def shapes_for(objects: Sequence[SpaceObject]) -> list[rg.OrbitShape]:
    """Orbit geometry per object, from its own element set."""
    out = []
    for o in objects:
        sat = Satrec.twoline2rv(o.line1, o.line2)
        out.append(rg.shape_from_mean_motion(
            sat.no_kozai * 1440.0 / (2.0 * np.pi), sat.ecco,
            float(np.degrees(sat.inclo))))
    return out


def _object_ref(o: SpaceObject, shape: rg.OrbitShape, now: datetime) -> ObjectRef:
    return ObjectRef(
        norad_id=o.norad_id, name=o.name, object_type=o.object_type.value,
        ops_status=o.ops_status.value, orbital_regime=rg.classify(shape).value,
        data_age_days=o.age_days(now), freshness=o.freshness(now).value,
        source=o.provenance.source,
        source_timestamp=(o.provenance.source_timestamp.isoformat()
                          if o.provenance.source_timestamp else None))


@dataclass
class ConjunctionPipeline:
    """Screen a catalogue for close approaches over a time window."""

    threshold_km: float = 5.0
    window_hours: float = 2.0
    coarse_step_s: float = 10.0
    #: Pairs whose closest COARSE sample exceeds this are not refined. Set from
    #: the screening radius so refinement is never skipped for a pair that could
    #: still resolve inside the threshold.
    refine_gate_km: Optional[float] = None
    time_chunk: int = 120
    max_refined_pairs: Optional[int] = None

    @property
    def screening_radius_km(self) -> float:
        return MAX_CLOSING_SPEED_KM_S * self.coarse_step_s / 2.0 + self.threshold_km

    def run(self, objects: Sequence[SpaceObject], *,
            start: Optional[datetime] = None,
            uncertainty_fn=None) -> tuple[list[ConjunctionEvent], PipelineStats]:
        import tracemalloc

        stats = PipelineStats()
        now = start or datetime.now(timezone.utc)
        n = len(objects)
        stats.n_objects = n
        stats.total_pairs = n * (n - 1) // 2
        stats.coarse_step_s = self.coarse_step_s
        stats.screening_radius_km = self.screening_radius_km

        satrecs = [Satrec.twoline2rv(o.line1, o.line2) for o in objects]
        arr = SatrecArray(satrecs)
        shapes = shapes_for(objects)

        n_epochs = int(self.window_hours * 3600.0 / self.coarse_step_s)
        stats.coarse_epochs = n_epochs
        radius = self.screening_radius_km

        tracemalloc.start()
        best: dict[tuple[int, int], tuple[float, float]] = {}

        for c0 in range(0, n_epochs, self.time_chunk):
            c1 = min(c0 + self.time_chunk, n_epochs)
            offsets = np.arange(c0, c1) * self.coarse_step_s
            times = [now + timedelta(seconds=float(s)) for s in offsets]
            jd = np.array([julian_date(t)[0] for t in times])
            fr = np.array([julian_date(t)[1] for t in times])

            t0 = time.perf_counter()
            err, pos, _vel = arr.sgp4(jd, fr)
            stats.t_propagate_s += time.perf_counter() - t0

            radii = np.linalg.norm(pos, axis=2)
            valid = ((err == 0) & np.isfinite(radii)
                     & (radii > MIN_RADIUS_KM) & (radii < MAX_RADIUS_KM))
            stats.invalid_states += int((~valid).sum())

            t0 = time.perf_counter()
            for k in range(c1 - c0):
                ok = valid[:, k]
                if ok.sum() < 2:
                    continue
                gidx = np.flatnonzero(ok)
                pts = pos[ok, k, :]
                tree = cKDTree(pts)
                for a, b in tree.query_pairs(radius):
                    ia, ib = int(gidx[a]), int(gidx[b])
                    key = (ia, ib) if ia < ib else (ib, ia)
                    d = float(np.linalg.norm(pts[a] - pts[b]))
                    prev = best.get(key)
                    if prev is None or d < prev[0]:
                        best[key] = (d, float(offsets[k]))
            stats.t_index_s += time.perf_counter() - t0

        stats.candidate_pairs = len(best)

        gate = self.refine_gate_km if self.refine_gate_km is not None else radius
        to_refine = [(k, v) for k, v in best.items() if v[0] <= gate]
        to_refine.sort(key=lambda kv: kv[1][0])
        if self.max_refined_pairs is not None:
            to_refine = to_refine[:self.max_refined_pairs]
        stats.refined_pairs = len(to_refine)

        t0 = time.perf_counter()
        approaches: list[tuple[int, int, CloseApproach]] = []
        for (i, j), (_d, t_best) in to_refine:
            sa, sb = satrecs[i], satrecs[j]

            def state_fn(dt_s: float, sa=sa, sb=sb):
                jd_, fr_ = julian_date(now + timedelta(seconds=dt_s))
                ea, ra, va = sa.sgp4(jd_, fr_)
                eb, rb, vb = sb.sgp4(jd_, fr_)
                if ea != 0 or eb != 0:
                    raise ValueError("propagation failed")
                return np.array(ra), np.array(va), np.array(rb), np.array(vb)

            # Bracket the refinement around the best coarse sample: the true
            # minimum lies within one coarse step of it by construction.
            lo = max(0.0, t_best - self.coarse_step_s)
            hi = min(self.window_hours * 3600.0, t_best + self.coarse_step_s)
            times = np.array([lo, (lo + hi) / 2.0, hi])
            try:
                ranges = np.array([
                    float(np.linalg.norm(state_fn(float(t))[0] - state_fn(float(t))[2]))
                    for t in times])
                ca = find_close_approach(state_fn, now, hi, self.threshold_km,
                                         self.coarse_step_s,
                                         coarse_ranges=ranges, coarse_times=times)
            except ValueError:
                continue
            if ca is not None:
                approaches.append((i, j, ca))
        stats.t_refine_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        events: list[ConjunctionEvent] = []
        cache: dict[tuple[int, int], tuple[float, float, float]] = {}
        for i, j, ca in approaches:
            a, b = objects[i], objects[j]
            unc = lo_u = hi_u = None
            if uncertainty_fn is not None:
                horizon = max((ca.tca - now).total_seconds() / 86400.0, 1e-3)
                try:
                    hk = round(horizon, 4)
                    ua, la, ha = cache.setdefault((i, hk), uncertainty_fn(a, horizon))
                    ub, lb, hb = cache.setdefault((j, hk), uncertainty_fn(b, horizon))
                    # Independent per-object errors combine in quadrature.
                    unc = float(np.hypot(ua, ub))
                    lo_u, hi_u = float(np.hypot(la, lb)), float(np.hypot(ha, hb))
                except Exception:                            # noqa: BLE001
                    pass

            events.append(ConjunctionEvent(
                event_id=make_event_id(a.norad_id, b.norad_id, ca.tca),
                object_a=_object_ref(a, shapes[i], now),
                object_b=_object_ref(b, shapes[j], now),
                tca=ca.tca, miss_distance_km=ca.miss_distance_km,
                relative_velocity_km_s=ca.relative_speed_km_s,
                encounter_angle_deg=ca.encounter_angle_deg,
                position_a_km=[float(x) for x in ca.position_a_km],
                position_b_km=[float(x) for x in ca.position_b_km],
                velocity_a_km_s=[float(x) for x in ca.velocity_a_km_s],
                velocity_b_km_s=[float(x) for x in ca.velocity_b_km_s],
                frame=FRAME, screening_epoch=now,
                ml_uncertainty_km=unc,
                ml_interval_km=(lo_u, hi_u) if lo_u is not None else None,
                ml_interval_nominal=0.90 if lo_u is not None else None,
                ml_model_version="phase3-gbm-conformal" if unc is not None else None,
                screening_method=("spatio-temporal cKDTree index "
                                  f"(dt={self.coarse_step_s:g}s, r={radius:.1f}km) "
                                  "+ golden-section TCA"),
                coarse_step_s=ca.coarse_step_s,
                refine_evaluations=ca.refine_evaluations))
        stats.t_ml_s = time.perf_counter() - t0
        stats.events = len(events)

        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        stats.peak_mb = peak / 1e6
        return events, stats
