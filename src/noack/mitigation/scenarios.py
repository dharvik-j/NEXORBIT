"""Reproducible synthetic scenarios for mitigation testing (brief §12).

EVERYTHING HERE IS SYNTHETIC AND SAYS SO
    These are constructed geometries with known answers, used to test the
    mitigation machinery and later to drive the Phase 6 visualisation. They are
    NOT real conjunctions, and `Scenario.synthetic` is True on every one.

CONSTRUCTION
    Objects are built from chosen orbital elements through the same OMM -> TLE
    path the live catalogue uses, so the scenarios exercise the production
    ingestion and propagation code rather than a test-only shortcut.

    A close approach is created by giving two objects the same orbit and
    offsetting one slightly in RAAN and mean anomaly. The offset is chosen so
    the objects arrive at the mutual node together — that is what produces an
    encounter rather than merely a crossing orbit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
from sgp4.api import Satrec

from noack.data.catalog import omm_to_tle

MU_KM3_S2 = 398600.4418
R_EARTH_KM = 6378.137
BASE_EPOCH = datetime(2026, 8, 29, 0, 0, 0, tzinfo=timezone.utc)


def mean_motion_for_altitude(alt_km: float) -> float:
    """Revolutions per day for a circular orbit at the given altitude."""
    a = R_EARTH_KM + alt_km
    return 86400.0 / (2.0 * math.pi * math.sqrt(a ** 3 / MU_KM3_S2))


def make_object(norad_id: int, alt_km: float, inclination_deg: float,
                raan_deg: float, mean_anomaly_deg: float, *,
                eccentricity: float = 0.0001, argp_deg: float = 0.0,
                bstar: float = 1e-5, name: str = "SYNTHETIC",
                epoch: Optional[datetime] = None) -> tuple[str, str]:
    """Build a TLE pair from chosen elements, via the production OMM path."""
    ep = epoch or BASE_EPOCH
    return omm_to_tle({
        "OBJECT_NAME": name, "OBJECT_ID": f"2026-{norad_id % 1000:03d}A",
        "EPOCH": ep.replace(tzinfo=None).isoformat(),
        "MEAN_MOTION": mean_motion_for_altitude(alt_km),
        "ECCENTRICITY": eccentricity, "INCLINATION": inclination_deg,
        "RA_OF_ASC_NODE": raan_deg % 360.0, "ARG_OF_PERICENTER": argp_deg % 360.0,
        "MEAN_ANOMALY": mean_anomaly_deg % 360.0, "BSTAR": bstar,
        "MEAN_MOTION_DOT": 0.0, "MEAN_MOTION_DDOT": 0.0,
        "NORAD_CAT_ID": norad_id, "ELEMENT_SET_NO": 999, "REV_AT_EPOCH": 1,
        "CLASSIFICATION_TYPE": "U", "EPHEMERIS_TYPE": 0,
    })


@dataclass
class MitigationScenario:
    """A named, reproducible test case."""

    key: str
    title: str
    description: str
    epoch: datetime
    primary: tuple[str, str]
    threat: tuple[str, str]
    neighbours: list[tuple[int, tuple[str, str]]] = field(default_factory=list)
    primary_id: int = 1
    threat_id: int = 2
    warning_time_s: float = 6 * 3600.0
    uncertainty_km: Optional[float] = None
    is_debris_target: bool = False
    synthetic: bool = True
    expectation: str = ""

    def primary_sat(self) -> Satrec:
        return Satrec.twoline2rv(*self.primary)

    def threat_sat(self) -> Satrec:
        return Satrec.twoline2rv(*self.threat)

    def neighbour_sats(self) -> list[tuple[int, Satrec]]:
        return [(nid, Satrec.twoline2rv(*tle)) for nid, tle in self.neighbours]


def _miss_distance(tle_a: tuple[str, str], tle_b: tuple[str, str],
                   epoch: datetime, window_s: float, step_s: float = 20.0) -> float:
    """Minimum sampled separation over a window. Used to tune scenario geometry."""
    from noack.orbital.timescales import julian_date
    sa, sb = Satrec.twoline2rv(*tle_a), Satrec.twoline2rv(*tle_b)
    best = float("inf")
    n = int(window_s / step_s) + 1
    for k in range(n):
        jd, fr = julian_date(epoch + timedelta(seconds=k * step_s))
        ea, ra, _ = sa.sgp4(jd, fr)
        eb, rb, _ = sb.sgp4(jd, fr)
        if ea != 0 or eb != 0:
            continue
        d = float(np.linalg.norm(np.asarray(ra) - np.asarray(rb)))
        if d < best:
            best = d
    return best


def _conjunction_pair(alt_km: float = 700.0, inc_a_deg: float = 98.0,
                      inc_b_deg: float = 74.0, raan_b_deg: float = 0.0,
                      window_s: float = 6 * 3600.0,
                      epoch: Optional[datetime] = None
                      ) -> tuple[tuple[str, str], tuple[str, str]]:
    """Two CROSSING orbits phased so the objects meet at a mutual node.

    A co-orbital pair produces a slow drift-by at a few m/s, which is not the
    case avoidance planning is about. Different inclinations give a genuine
    high-energy crossing — the geometry that matters — but only if the two
    objects arrive at the crossing point together.

    The phasing is found by scanning the threat's mean anomaly for the deepest
    approach. Deterministic, reproducible, and it exercises the real propagator
    rather than assuming an analytic answer.
    """
    ep = epoch or BASE_EPOCH
    a = make_object(90001, alt_km, inc_a_deg, 0.0, 0.0, name="PRIMARY", epoch=ep)

    best_ma, best_d = 0.0, float("inf")
    for ma in np.arange(0.0, 360.0, 2.0):            # coarse sweep
        b = make_object(90002, alt_km, inc_b_deg, raan_b_deg, float(ma),
                        name="THREAT", epoch=ep)
        d = _miss_distance(a, b, ep, window_s, step_s=30.0)
        if d < best_d:
            best_ma, best_d = float(ma), d
    for ma in np.arange(best_ma - 2.0, best_ma + 2.0, 0.05):   # refine
        b = make_object(90002, alt_km, inc_b_deg, raan_b_deg, float(ma),
                        name="THREAT", epoch=ep)
        d = _miss_distance(a, b, ep, window_s, step_s=5.0)
        if d < best_d:
            best_ma, best_d = float(ma), d

    b = make_object(90002, alt_km, inc_b_deg, raan_b_deg, best_ma,
                    name="THREAT", epoch=ep)
    return a, b


def scenario_a_safe() -> MitigationScenario:
    """Two objects that never come close — the negative control."""
    return MitigationScenario(
        key="A_safe", title="Safe separation",
        description="Two objects 200 km apart in altitude; no conjunction exists.",
        epoch=BASE_EPOCH,
        primary=make_object(90001, 700.0, 98.0, 0.0, 0.0, name="PRIMARY"),
        threat=make_object(90002, 900.0, 98.0, 0.0, 0.0, name="OTHER"),
        primary_id=90001, threat_id=90002,
        expectation="no close approach within the screening threshold")


def scenario_b_conjunction() -> MitigationScenario:
    """A genuine close approach requiring a decision."""
    a, b = _conjunction_pair()
    return MitigationScenario(
        key="B_conjunction", title="Conjunction",
        description=("Two objects on crossing orbits at 700 km (98 deg and 74 deg "
                     "inclination), phased to meet at a mutual node. A genuine "
                     "high-relative-velocity encounter."),
        epoch=BASE_EPOCH, primary=a, threat=b,
        primary_id=90001, threat_id=90002,
        expectation="a close approach inside the screening threshold")


def scenario_c_late_warning() -> MitigationScenario:
    a, b, tca = long_horizon_pair()
    s = MitigationScenario(key="B", title="", description="", epoch=BASE_EPOCH,
                           primary=a, threat=b, primary_id=90001, threat_id=90002)
    s.key, s.title = "C_late_warning", "Late warning"
    s.description = ("A crossing conjunction ~93 h out, discovered 15 minutes before TCA. "
                     "Tests how little a burn can achieve with no lead time.")
    s.warning_time_s = 15 * 60.0
    s.expectation = "large delta-v required for a small improvement"
    return s


def scenario_d_early_warning() -> MitigationScenario:
    a, b, tca = long_horizon_pair()
    s = MitigationScenario(key="B", title="", description="", epoch=BASE_EPOCH,
                           primary=a, threat=b, primary_id=90001, threat_id=90002)
    s.key, s.title = "D_early_warning", "Early warning"
    s.description = ("The same crossing conjunction, discovered 72 hours before TCA. "
                     "Tests the value of lead time.")
    s.warning_time_s = 72 * 3600.0
    s.expectation = "a far smaller delta-v achieves the same separation"
    return s


def scenario_e_successful_avoidance() -> MitigationScenario:
    s = scenario_b_conjunction()
    s.key, s.title = "E_avoidance", "Successful avoidance"
    s.description = ("Threat B with a full candidate sweep; at least one "
                     "manoeuvre should increase the miss distance without "
                     "creating a secondary hazard.")
    s.warning_time_s = 6 * 3600.0
    s.expectation = "a viable manoeuvre exists on the Pareto front"
    return s


def scenario_f_bad_maneuver() -> MitigationScenario:
    """A third object placed so that avoiding the first can create a new hazard."""
    a, b = _conjunction_pair()
    # A bystander on the same orbit, displaced along-track by the distance an
    # along-track burn would move the primary. This is what makes some
    # otherwise-attractive manoeuvres unsafe.
    c = make_object(90003, 700.0, 98.0, 0.0, 0.35, name="BYSTANDER")
    return MitigationScenario(
        key="F_bad_maneuver", title="Manoeuvre creates a new hazard",
        description=("Threat B plus a bystander positioned along-track, so some "
                     "avoidance manoeuvres resolve the primary conjunction while "
                     "creating a closer one."),
        epoch=BASE_EPOCH, primary=a, threat=b,
        neighbours=[(90003, c)], primary_id=90001, threat_id=90002,
        expectation="at least one candidate is rejected for secondary risk")


def scenario_g_adr() -> MitigationScenario:
    """A debris object in the congested band, evaluated for removal."""
    return MitigationScenario(
        key="G_adr", title="ADR target",
        description=("A defunct rocket body at 850 km in the congested LEO band. "
                     "Evaluated for controlled deorbit rather than avoidance."),
        epoch=BASE_EPOCH,
        primary=make_object(90010, 850.0, 82.0, 30.0, 0.0, name="DEBRIS R/B"),
        threat=make_object(90011, 850.0, 82.1, 30.02, 0.0, name="NEIGHBOUR"),
        primary_id=90010, threat_id=90011, is_debris_target=True,
        expectation="a removal plan with a finite delta-v and transfer time")


def scenario_h_uncertain() -> MitigationScenario:
    s = scenario_b_conjunction()
    s.key, s.title = "H_uncertain", "Large state uncertainty"
    s.description = ("Threat B with a predicted propagation uncertainty "
                     "comparable to the miss distance, so the nominal geometry "
                     "cannot be trusted on its own.")
    s.uncertainty_km = 3.0
    s.expectation = ("Monte Carlo spread dominates the nominal result; margin "
                     "ratio below 1 means the manoeuvre cannot be claimed to work")
    return s


ALL_SCENARIOS = (scenario_a_safe, scenario_b_conjunction, scenario_c_late_warning,
                 scenario_d_early_warning, scenario_e_successful_avoidance,
                 scenario_f_bad_maneuver, scenario_g_adr, scenario_h_uncertain)


def build_all() -> list[MitigationScenario]:
    return [f() for f in ALL_SCENARIOS]


def long_horizon_pair(window_s: float = 96 * 3600.0
                      ) -> tuple[tuple[str, str], tuple[str, str], float]:
    """A crossing conjunction far enough ahead to study long warning times.

    The 6-hour scenario places TCA at ~1.7 h, so warning times beyond that are
    physically impossible and the brief's 24-72 h cases cannot be posed. Crossing
    orbits produce repeated approaches, so scanning a 96-hour window finds a deep
    one far enough out.

    Returns (primary, threat, tca_offset_s).
    """
    from noack.orbital.timescales import julian_date
    ep = BASE_EPOCH
    a = make_object(90001, 700.0, 98.0, 0.0, 0.0, name="PRIMARY", epoch=ep)

    def scan(tle_b, step_s):
        sa, sb = Satrec.twoline2rv(*a), Satrec.twoline2rv(*tle_b)
        best_d, best_t = float("inf"), 0.0
        n = int(window_s / step_s) + 1
        for k in range(n):
            t = k * step_s
            jd, fr = julian_date(ep + timedelta(seconds=t))
            ea, ra, _ = sa.sgp4(jd, fr)
            eb, rb, _ = sb.sgp4(jd, fr)
            if ea != 0 or eb != 0:
                continue
            d = float(np.linalg.norm(np.asarray(ra) - np.asarray(rb)))
            # Only accept approaches at least 80 h out, so a 72 h warning is
            # actually available.
            if d < best_d and t > 80 * 3600.0:
                best_d, best_t = d, t
        return best_d, best_t

    best = (float("inf"), 0.0, 0.0)
    for ma in np.arange(0.0, 360.0, 2.0):
        tle_b = make_object(90002, 700.0, 74.0, 0.0, float(ma),
                            name="THREAT", epoch=ep)
        d, t = scan(tle_b, 60.0)
        if d < best[0]:
            best = (d, t, float(ma))
    for ma in np.arange(best[2] - 2.0, best[2] + 2.0, 0.1):
        tle_b = make_object(90002, 700.0, 74.0, 0.0, float(ma),
                            name="THREAT", epoch=ep)
        d, t = scan(tle_b, 20.0)
        if d < best[0]:
            best = (d, t, float(ma))

    b = make_object(90002, 700.0, 74.0, 0.0, best[2], name="THREAT", epoch=ep)
    return a, b, best[1]
