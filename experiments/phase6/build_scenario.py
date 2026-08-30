"""PHASE 6 — build the flagship scenario bundle for the 3D command center.

Everything here comes from the Phase 1-5 engine. The demo satellite is SIMULATED
and labelled so; the threat object is a REAL catalogued object with its real
elements and provenance.

Run:  python build_scenario.py
"""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec

from noack.data import catalog as C
from noack.conjunction import screening as SCREEN
from noack.conjunction.events import ConjunctionEvent, ObjectRef, make_event_id
from noack.data.providers import GP_GROUPS, CelesTrakProvider, SatcatProvider
from noack.export import failure as FAIL
from noack.export import launch as LAUNCH
from noack.export import scenario as EX
from noack.mitigation import adr as ADR
from noack.mitigation import evaluate as EV
from noack.mitigation import optimize as OPT
from noack.mitigation.dynamics import (Deviation, apply_deviation,
                                       mean_motion_rad_s)
from noack.mitigation.maneuver import Maneuver, ManeuverType, candidate_grid
from noack.mitigation.scenarios import make_object, mean_motion_for_altitude
from noack.orbital import regimes as rg
from noack.orbital.sun import subsolar_point, sun_direction_teme
from noack.orbital.timescales import gmst_at, julian_date
from noack.ml import calibration as CAL
from noack.ml import dataset as MLDS
from noack.ml import evaluation as MLEV
from noack.ml import explain as XAI
from noack.ml import models as MLMOD
from noack.ml import splits as MLSPLIT
from noack.ml.features import (FEATURE_NAMES, build_features,
                               elements_from_satrec)
from noack.simulation.scenarios import FragmentationModel, generate_fragments
from noack.threat import ranking as TR

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "public" / "data"
# The Phase 2/3 residual dataset is built from the reference project's TLE
# file. Overridable so the build is not tied to one machine layout.
TLE_FILE = Path(os.environ.get(
    "NOACK_TLE_FILE", ROOT.parent / "sdarc" / "data" / "tle_data.txt"))
# Set NOACK_OFFLINE=1 to build from `outputs/catalog_cache` without touching the
# network. Phases 6 and 7 both require that a live source is never a hard
# dependency, and a build that can hang on a slow CDN is exactly that.
# Provenance still records whether each group came from cache.
OFFLINE = os.environ.get("NOACK_OFFLINE", "").strip() not in ("", "0", "false")

# Fixed epoch so the whole scenario is reproducible.
T0 = datetime(2026, 8, 29, 0, 0, 0, tzinfo=timezone.utc)
DURATION_S = 3 * 3600.0
STEP_S = 30.0
BACKGROUND_OBJECTS = 2000
DEMO_NORAD = 99001
SEED = 20260829

#: Display units for the frozen feature vector. Presentation only - the model
#: never sees these, and a name missing here simply renders unitless.
UNITS = {
    "dt_days": "d", "sma_km": "km", "perigee_alt_km": "km",
    "apogee_alt_km": "km", "mean_alt_km": "km", "inclination_deg": "deg",
    "mean_motion_rev_day": "rev/d", "period_min": "min", "raan_deg": "deg",
    "argp_deg": "deg",
}

SEP = "=" * 74


def log(m: str) -> None:
    print(m, flush=True)


# --------------------------------------------------------------- catalogue
def load_catalogue() -> list[C.SpaceObject]:
    prov = CelesTrakProvider(offline=OFFLINE)
    fetched = prov.fetch_many(GP_GROUPS)
    try:
        satcat = C.build_satcat_index(
            SatcatProvider(offline=OFFLINE).fetch().records)
    except Exception:                                        # noqa: BLE001
        satcat = {}
    rep = C.CatalogReport()
    objs: list[C.SpaceObject] = []
    for g, res in fetched.items():
        p = C.Provenance(res.source, res.source_url, res.fetched_utc,
                         datetime.now(timezone.utc), res.data_format,
                         res.from_cache, (f"group={g}",))
        objs += C.from_omm(res.records, p, satcat, rep, T0)
    objs = C.deduplicate(objs, rep)
    src = "cache" if OFFLINE else "live"
    log(f"  catalogue: {len(objs):,} distinct objects ({src})")
    return objs


def shape_of(obj: C.SpaceObject) -> rg.OrbitShape:
    s = Satrec.twoline2rv(obj.line1, obj.line2)
    return rg.shape_from_mean_motion(s.no_kozai * 1440.0 / (2 * np.pi),
                                     s.ecco, float(np.degrees(s.inclo)))


def min_range_km(sat_a: Satrec, sat_b: Satrec, step_s: float = 30.0
                 ) -> tuple[float, float]:
    """Minimum sampled separation and its time offset over the window."""
    n = int(DURATION_S / step_s) + 1
    best, best_t = float("inf"), 0.0
    for k in range(n):
        t = k * step_s
        jd, fr = julian_date(T0 + timedelta(seconds=t))
        ea, ra, _ = sat_a.sgp4(jd, fr)
        eb, rb, _ = sat_b.sgp4(jd, fr)
        if ea != 0 or eb != 0:
            continue
        d = float(np.linalg.norm(np.asarray(ra) - np.asarray(rb)))
        if d < best:
            best, best_t = d, t
    return best, best_t


def build_demo_satellite(threat: C.SpaceObject) -> tuple[tuple[str, str], float]:
    """A simulated LEO satellite placed on a real intercept with `threat`.

    ANALYTIC CONSTRUCTION, not a grid search. A 2D scan over node and phase
    bottomed out at 24.9 km because reaching a sub-km encounter needs angular
    precision finer than any affordable grid.

    Instead: pick an encounter time, ask the canonical engine where the threat
    actually is then, and solve for an orbit that passes through that point.

      For a circular orbit the plane normal is
          h = [sin i sin O, -sin i cos O, cos i]
      and the plane contains the target point u only if h . u = 0, giving
          sin(O) ux - cos(O) uy = -cot(i) uz
      which is A sin O + B cos O = C - solvable in closed form when |C| <= R.

      The argument of latitude then places the satellite at the point, and the
      mean anomaly is wound back to the scenario epoch by the mean motion.

    A crossing inclination is chosen deliberately: a co-orbital pair drifts past
    at a few m/s, which is not the encounter avoidance planning is about.
    Kepler gives the seed; SGP4 adds J2 precession, so a small local refinement
    follows.
    """
    ts = shape_of(threat)
    alt = 0.5 * (ts.perigee_alt_km + ts.apogee_alt_km)
    sat_t = Satrec.twoline2rv(threat.line1, threat.line2)

    t_enc = 1.6 * 3600.0
    jd, fr = julian_date(T0 + timedelta(seconds=t_enc))
    err, r_t, _v_t = sat_t.sgp4(jd, fr)
    if err != 0:
        raise RuntimeError("threat propagation failed at the encounter epoch")
    r_t = np.asarray(r_t, dtype=np.float64)
    u = r_t / np.linalg.norm(r_t)
    radius = float(np.linalg.norm(r_t))
    alt = radius - EX.R_EARTH_KM

    n_rev_day = mean_motion_for_altitude(alt)
    n_rad_s = n_rev_day * 2.0 * math.pi / 86400.0

    # Choose the largest inclination offset that still admits a solution.
    seed = None
    for delta in (25.0, 20.0, 30.0, 15.0, 35.0, 10.0):
        for sign in (-1.0, 1.0):
            inc = ts.inclination_deg + sign * delta
            if not (5.0 < inc < 175.0):
                continue
            ci = math.cos(math.radians(inc)) / max(
                math.sin(math.radians(inc)), 1e-9)
            A, B, Cc = u[0], -u[1], -ci * u[2]
            R = math.hypot(A, B)
            if R < 1e-9 or abs(Cc) > R:
                continue
            phi = math.atan2(B, A)
            for branch in (0.0, math.pi):
                raan = math.asin(max(-1.0, min(1.0, Cc / R))) - phi + branch
                node = np.array([math.cos(raan), math.sin(raan), 0.0])
                h = np.array([math.sin(math.radians(inc)) * math.sin(raan),
                              -math.sin(math.radians(inc)) * math.cos(raan),
                              math.cos(math.radians(inc))])
                if abs(float(np.dot(h, u))) > 1e-6:
                    continue                      # wrong branch
                arg_lat = math.atan2(float(np.dot(u, np.cross(h, node))),
                                     float(np.dot(u, node)))
                ma0 = math.degrees(arg_lat - n_rad_s * t_enc) % 360.0
                seed = (inc, math.degrees(raan) % 360.0, ma0)
                break
            if seed:
                break
        if seed:
            break
    if seed is None:
        raise RuntimeError("no orbital plane through the encounter point")

    inc, raan, ma = seed

    def probe(rn: float, m: float, step_s: float):
        tle = make_object(DEMO_NORAD, alt, inc, rn, m,
                          name="NOACK-DEMO-1", epoch=T0)
        return (*min_range_km(Satrec.twoline2rv(*tle), sat_t, step_s), rn, m)

    d, t, _, _ = probe(raan, ma, 20.0)
    log(f"    analytic seed: inc {inc:.2f} raan {raan:.2f} ma {ma:.2f} "
        f"-> {d:.3f} km at T+{t/3600:.2f} h")

    best = (d, t, raan, ma)
    for span, rstep, mstep, sample in ((2.0, 0.2, 0.2, 10.0),
                                       (0.3, 0.03, 0.03, 4.0),
                                       (0.05, 0.005, 0.005, 2.0)):
        for rn in np.arange(best[2] - span, best[2] + span, rstep):
            for m in np.arange(best[3] - span, best[3] + span, mstep):
                dd, tt, _, _ = probe(float(rn), float(m), sample)
                if dd < best[0]:
                    best = (dd, tt, float(rn), float(m))
        log(f"    refine +/-{span:<5g}: {best[0]:.4f} km")

    tle = make_object(DEMO_NORAD, alt, inc, best[2], best[3],
                      name="NOACK-DEMO-1", epoch=T0)
    log(f"  demo satellite: {alt:.0f} km, inc {inc:.1f} deg "
        f"-> closest approach {best[0]:.4f} km at T+{best[1]/3600:.2f} h")
    return tle, best[1]


def state_at_epoch(sat: Satrec) -> tuple[float, float]:
    """(altitude_km, speed_km_s) at the scenario epoch, from the canonical engine.

    Exported per object so the inspector can report altitude and speed as
    ENGINE outputs. The alternative - differencing the position buffer in the
    browser - would have the frontend deriving a physical quantity, which is the
    one thing the presentation layer is not allowed to do.
    """
    jd, fr = julian_date(T0)
    err, r, v = sat.sgp4(jd, fr)
    if err != 0:
        return float("nan"), float("nan")
    return (float(np.linalg.norm(r)) - EX.R_EARTH_KM,
            float(np.linalg.norm(v)))


def main() -> None:
    log(SEP); log("PHASE 6 — FLAGSHIP SCENARIO BUILD"); log(SEP)
    t_start = time.perf_counter()

    catalogue = load_catalogue()
    now = datetime.now(timezone.utc)

    # ------------------------------------------------- pick a real threat
    leo_debris = []
    for o in catalogue:
        try:
            sh = shape_of(o)
        except Exception:                                    # noqa: BLE001
            continue
        if (rg.classify(sh) is rg.Regime.LEO
                and 450.0 < sh.perigee_alt_km < 900.0
                and sh.eccentricity < 0.01
                and o.freshness(now).value == "FRESH"):
            leo_debris.append((o, sh))
    debris_first = sorted(leo_debris,
                          key=lambda t: (t[0].object_type.value != "DEBRIS",
                                         t[0].norad_id))
    threat_obj, threat_shape = debris_first[0]
    log(f"  threat object (REAL): {threat_obj.norad_id} "
        f"{threat_obj.name} [{threat_obj.object_type.value}] "
        f"{threat_shape.perigee_alt_km:.0f} km inc "
        f"{threat_shape.inclination_deg:.1f}")

    cache_p = OUT / "_demo_cache.json"
    cached = None
    if cache_p.exists():
        try:
            c = json.loads(cache_p.read_text(encoding="utf-8"))
            if c.get("threatId") == threat_obj.norad_id:
                cached = c
        except Exception:                                    # noqa: BLE001
            cached = None
    if cached:
        demo_tle = (cached["line1"], cached["line2"])
        tca_hint = cached["tcaS"]
        log(f"  demo satellite: reusing cached phasing solve "
            f"({cached['missKm']:.4f} km at T+{tca_hint/3600:.2f} h)")
    else:
        demo_tle, tca_hint = build_demo_satellite(threat_obj)
    demo_sat = Satrec.twoline2rv(*demo_tle)
    threat_sat = Satrec.twoline2rv(threat_obj.line1, threat_obj.line2)
    if not cached:
        OUT.mkdir(parents=True, exist_ok=True)
        d_chk, _t = min_range_km(demo_sat, threat_sat, 5.0)
        cache_p.write_text(json.dumps({
            "threatId": threat_obj.norad_id, "line1": demo_tle[0],
            "line2": demo_tle[1], "tcaS": tca_hint, "missKm": d_chk}),
            encoding="utf-8")

    # --------------------------------------------------- background tracks
    rng = np.random.default_rng(SEED)
    others = [o for o in catalogue if o.norad_id != threat_obj.norad_id]
    idx = rng.choice(len(others), min(BACKGROUND_OBJECTS, len(others)),
                     replace=False)
    selected = [others[int(i)] for i in idx] + [threat_obj]

    # Shapes and node/perigee angles are kept alongside the records because the
    # Phase 4 broad phase and the Phase 5 ADR prioritiser both need them, and
    # recomputing them later would mean parsing every element set twice.
    satrecs, records, shapes_sel, objs_sel = [], [], [], []
    raan_sel, argp_sel = [], []
    for o in selected:
        try:
            sh = shape_of(o)
            sat = Satrec.twoline2rv(o.line1, o.line2)
            satrecs.append(sat)
        except Exception:                                    # noqa: BLE001
            continue
        records.append(EX.object_record(o, sh, now, simulated=False,
                                        state=state_at_epoch(sat)))
        shapes_sel.append(sh)
        objs_sel.append(o)
        raan_sel.append(float(np.degrees(sat.nodeo)))
        argp_sel.append(float(np.degrees(sat.argpo)))

    # demo satellite joins the same track set, flagged simulated
    demo_shape = rg.shape_from_mean_motion(
        demo_sat.no_kozai * 1440.0 / (2 * np.pi), demo_sat.ecco,
        float(np.degrees(demo_sat.inclo)))
    demo_obj = C.SpaceObject(
        norad_id=DEMO_NORAD, name="NOACK-DEMO-1", intl_designator="2026-901A",
        object_type=C.ObjectType.PAYLOAD, ops_status=C.OpsStatus.OPERATIONAL,
        epoch=T0, line1=demo_tle[0], line2=demo_tle[1],
        provenance=C.Provenance("noack-simulation", "internal", T0, now,
                                "synthetic", False,
                                ("simulated demonstration satellite",)))
    satrecs.append(demo_sat)
    records.append(EX.object_record(demo_obj, demo_shape, now, simulated=True,
                                    state=state_at_epoch(demo_sat)))
    shapes_sel.append(demo_shape)
    objs_sel.append(demo_obj)
    raan_sel.append(float(np.degrees(demo_sat.nodeo)))
    argp_sel.append(float(np.degrees(demo_sat.argpo)))

    log(f"  sampling {len(satrecs):,} objects x "
        f"{int(DURATION_S/STEP_S)+1} epochs @ {STEP_S:.0f}s")
    t0 = time.perf_counter()
    tracks = EX.sample_states(satrecs, T0, DURATION_S, STEP_S)
    log(f"    {time.perf_counter()-t0:.1f}s, "
        f"{int(tracks.valid.sum()):,} valid states")

    # ------------------------------------------- conjunction + mitigation
    ev = EV.ManeuverEvaluator(epoch=T0, window_s=DURATION_S, coarse_step_s=10.0,
                              primary_threshold_km=50.0,
                              secondary_threshold_km=5.0)
    base = ev.baseline(demo_sat, threat_sat)
    log(f"  baseline conjunction: miss {base[0]:.3f} km at "
        f"T+{base[1]/3600:.2f} h, v_rel {base[2]:.3f} km/s")

    t_burn = max(base[1] - 2 * 3600.0, 300.0)
    # Phase 5 measured that along-track displacement does not map one-to-one
    # onto miss distance at a crossing, so a 1 m/s ceiling cannot reach a useful
    # separation with ~1.5 h of warning. The grid spans what such a manoeuvre
    # actually costs.
    dv_grid = (0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    evals = [ev.evaluate(m, demo_sat, threat_sat, baseline=base)
             for m in candidate_grid(t_burn, delta_v_m_s=dv_grid)]
    # Mitigation must REACH a safe separation, not merely improve on it.
    target_km = max(3.0 * base[0], 15.0)
    ranked = OPT.rank(evals, target_miss_km=target_km)
    log(f"  mitigation target: {target_km:.1f} km "
        f"(3x baseline miss of {base[0]:.3f} km)")
    viable = [r for r in ranked if r.viable
              and not r.evaluation.maneuver.is_null]
    chosen = viable[0] if viable else None
    log(f"  mitigation: {len(ranked)} candidates, "
        f"{sum(1 for r in ranked if r.viable)} viable")
    if chosen:
        log(f"    selected: {chosen.evaluation.summary()}")

    # ---------------------------------------------------- trajectories
    n_traj = int(DURATION_S / STEP_S) + 1
    pos_nom, vel_nom = EX.sample_one(demo_sat, T0, DURATION_S, STEP_S)
    epochs = np.arange(n_traj) * STEP_S
    trajectories = [EX.trajectory_record(
        "Nominal predicted orbit", "nominal", pos_nom, epochs, "#2fbf71",
        simulated=True,
        note="Demo satellite propagated by the canonical SGP4 engine.")]

    # Perturbed: a controlled along-track velocity error (Phase 5 machinery).
    err_dv_m_s = 0.35
    r_b, v_b = EV._state(demo_sat, T0, t_burn)
    n_mm = mean_motion_rad_s(float(np.linalg.norm(r_b)))
    err_dev = Deviation(t_burn, np.array([0.0, -err_dv_m_s / 1000.0, 0.0]), n_mm)
    pos_err = np.array([apply_deviation(pos_nom[i], vel_nom[i], err_dev,
                                        float(epochs[i]))[0]
                        for i in range(n_traj)])
    trajectories.append(EX.trajectory_record(
        "Perturbed trajectory", "perturbed", pos_err, epochs, "#e0533d",
        note=(f"Controlled {err_dv_m_s:.2f} m/s along-track velocity error "
              f"applied at T+{t_burn/3600:.2f} h. Divergence is computed, "
              "not drawn for effect.")))

    if chosen:
        m = chosen.evaluation.maneuver
        mit_dev = Deviation(m.t_burn_s, m.dv_rsw_km_s, n_mm)
        pos_mit = np.array([apply_deviation(pos_nom[i], vel_nom[i], mit_dev,
                                            float(epochs[i]))[0]
                            for i in range(n_traj)])
        trajectories.append(EX.trajectory_record(
            "Mitigation trajectory", "mitigation", pos_mit, epochs, "#f2c14e",
            note=(f"{m.describe()}; miss {chosen.evaluation.baseline_miss_km:.3f}"
                  f" -> {chosen.evaluation.post_miss_km:.3f} km.")))

    pos_threat, _ = EX.sample_one(threat_sat, T0, DURATION_S, STEP_S)
    trajectories.append(EX.trajectory_record(
        "Threat object orbit", "threat", pos_threat, epochs, "#8892a6",
        simulated=False,
        note=f"Real catalogued object {threat_obj.norad_id}, "
             f"source {threat_obj.provenance.source}."))

    # ------------------------------------------------------------- events
    jd, fr = julian_date(T0 + timedelta(seconds=base[1]))
    _e, r_at, _v = demo_sat.sgp4(jd, fr)
    _e2, r_th, v_th = threat_sat.sgp4(jd, fr)
    _va, _vb = np.asarray(_v), np.asarray(v_th)
    encounter_angle = float(np.degrees(np.arccos(np.clip(
        float(np.dot(_va, _vb)) / (np.linalg.norm(_va) * np.linalg.norm(_vb)),
        -1.0, 1.0))))
    events = [{
        "id": f"CJ-{DEMO_NORAD}-{threat_obj.norad_id}",
        "kind": "conjunction", "simulated": True,
        "primaryId": DEMO_NORAD, "threatId": threat_obj.norad_id,
        "primaryName": "NOACK-DEMO-1", "threatName": threat_obj.name,
        "threatIsReal": True,
        "tcaS": round(base[1], 2),
        "tcaUtc": (T0 + timedelta(seconds=base[1])).isoformat(),
        "missDistanceKm": round(base[0], 4),
        "relativeVelocityKmS": round(base[2], 4),
        "positionKm": [round(float(c), 3) for c in r_at],
        "frame": "TEME",
        "note": ("The demonstration satellite is simulated; the threat object "
                 "and its elements are real catalogue data."),
    }]

    # --------------------------------------------------------- mitigation
    mitigation = []
    for r in ranked[:12]:
        e = r.evaluation
        mitigation.append({
            "maneuver": e.maneuver.maneuver_type.value,
            "label": e.maneuver.describe(),
            "deltaVMs": round(e.delta_v_m_s, 5),
            "tBurnS": round(e.maneuver.t_burn_s, 1),
            "propellantG": round(e.propellant_kg * 1000.0, 3),
            "burnDurationS": round(e.burn_duration_s, 2),
            "baselineMissKm": round(e.baseline_miss_km, 4),
            "postMissKm": round(e.post_miss_km, 4),
            "improvementKm": round(e.improvement_km, 4),
            "worstSecondaryKm": (None if not np.isfinite(e.worst_secondary_km)
                                 else round(e.worst_secondary_km, 4)),
            "objectives": {k: round(v, 4)
                           for k, v in r.objectives.as_dict().items()},
            "composite": round(r.composite, 5),
            "onParetoFront": r.on_pareto_front,
            "viable": r.viable,
            "rejectedReason": r.rejected_reason,
            "selected": bool(chosen is not None and r is chosen),
        })

    # ------------------------------------------------------------ cascade
    frag_model = FragmentationModel(fragment_count=120,
                                    velocity_sigma_km_s=0.08, seed=SEED)
    f_pos, f_vel = generate_fragments(np.asarray(r_at), np.asarray(_v),
                                      frag_model)
    cascade = {
        "fragmentCount": frag_model.fragment_count,
        "velocitySigmaKmS": frag_model.velocity_sigma_km_s,
        "originKm": [round(float(c), 3) for c in r_at],
        "originVelocityKmS": [round(float(c), 4) for c in _v],
        "velocitiesKmS": [[round(float(c), 5) for c in v] for v in f_vel],
        "assumptions": [
            {"name": a.name, "value": a.value, "unit": a.unit,
             "kind": a.kind.value, "rationale": a.rationale}
            for a in frag_model.assumptions()],
        "disclaimer": ("Isotropic Gaussian fragment spread. This is NOT the "
                       "NASA standard breakup model and makes no claim about "
                       "real fragment yield or size distribution."),
    }

    # ================================================================
    # PHASE 7 — launch, ML intelligence, solved failure case, cascade
    # ================================================================

    # ---- launch: kinematic ascent handing off to the canonical state ----
    site = LAUNCH.SITES["KOUROU"]
    asc_t, asc_pos = LAUNCH.ascent_profile(
        site, pos_nom[0], vel_nom[0], 0.0, T0, duration_s=600.0, samples=90)
    asc_alt = LAUNCH.altitude_series_km(asc_pos)
    trajectories.insert(0, EX.trajectory_record(
        "Launch ascent (kinematic)", "launch", asc_pos, asc_t, "#8fd6ff",
        note=("Kinematic ascent profile from " + site.name + ". NOT a validated "
              "trajectory model: thrust, staging and drag are not modelled. It "
              "interpolates between the real launch-site position in TEME and "
              "the canonical SGP4 insertion state.")))
    log(f"  launch profile: {site.name}, {len(asc_t)} samples, "
        f"{asc_alt[0]:.1f} -> {asc_alt[-1]:.1f} km")

    # ---- Phase 3 uncertainty and explanation, on THIS encounter ----
    log(f"  Phase 2/3 model on {TLE_FILE.name} ...")
    t_ml = time.perf_counter()
    mldata = MLDS.load_from_tle_file(TLE_FILE)
    y_ml = mldata.y_log10
    msplit = MLSPLIT.population_split(mldata, seed=SEED)
    Xtr, ytr = mldata.X[msplit.train], y_ml[msplit.train]
    model = MLMOD.make_gradient_boost(SEED).fit(Xtr, ytr)
    conf = CAL.SplitConformal(normalise=True)
    conf.fit_difficulty(Xtr, ytr, model, seed=SEED)
    conf.fit(mldata.X[msplit.val], y_ml[msplit.val], model, X_train=Xtr)

    # The model predicts propagation-consistency error over an interval, so the
    # interval it is asked about is the lead time to this encounter.
    horizon_days = max(base[1] / 86400.0, 1e-3)

    def predict_for(sat: Satrec) -> dict:
        X = build_features(elements_from_satrec(sat), horizon_days,
                           True).reshape(1, -1)
        lo_, pt_, hi_ = conf.interval(X, model, nominal=0.90)
        # Six decimals, not four. These are hundredths of a kilometre, so 4 dp
        # leaves only two significant figures — enough that the published margin
        # ratio disagreed with the ratio of the published numbers it came from.
        return {"pointKm": round(float(10 ** pt_[0]), 6),
                "lowKm": round(float(10 ** lo_[0]), 6),
                "highKm": round(float(10 ** hi_[0]), 6)}

    def feature_rows(sat: Satrec) -> list[dict]:
        """The ACTUAL model input vector, named and in order.

        Exported so the demo can show what the model was fed rather than a
        plausible-looking selection invented for the screen. It is the same
        `build_features` call the prediction uses, on the same elements.
        """
        vec = build_features(elements_from_satrec(sat), horizon_days, True)
        return [{"name": nm, "value": round(float(v), 6),
                 "unit": UNITS.get(nm, "")}
                for nm, v in zip(FEATURE_NAMES, vec)]

    unc_demo = predict_for(demo_sat)
    unc_threat = predict_for(threat_sat)
    # Independent errors add in quadrature. Stated as an assumption, not a fact:
    # nothing in a public element set establishes that they are independent.
    combined = float(np.hypot(unc_demo["pointKm"], unc_threat["pointKm"]))

    Xte, yte = mldata.X[msplit.test], y_ml[msplit.test]

    # THE LADDER. Phase 2's rule was that a learned model earns its place only by
    # beating a physics-only competitor and the trivial floor beneath it, so the
    # comparison ships with the result rather than living in a report nobody
    # opens. The physical baseline is a two-parameter power law in propagation
    # interval - the standard expectation that along-track error grows with time.
    ladder = []
    for lname, lmodel, fit_it in (
            ("constant (train median)", MLMOD.ConstantBaseline(), True),
            ("physics power law", MLMOD.PhysicalBaseline(), True),
            ("gradient boosting", model, False)):
        if fit_it:
            lmodel.fit(Xtr, ytr)
        met = MLEV.evaluate(yte, lmodel.predict(Xte))
        entry = {"name": lname, "maeLogDex": round(met.mae_log, 5),
                 "r2": round(met.r2_log, 4),
                 "spearman": round(met.spearman, 4),
                 "medianFactorError": round(met.factor_error_median, 3),
                 "isPhysicsOnly": lname.startswith("physics")}
        if isinstance(lmodel, MLMOD.PhysicalBaseline):
            entry["fittedExponent"] = round(lmodel.exponent, 4)
        ladder.append(entry)
    gb_mae = ladder[-1]["maeLogDex"]
    phys_mae = ladder[1]["maeLogDex"]
    beats_physics = gb_mae < phys_mae

    # Coverage on the TEST fold - data used neither for fitting nor calibration.
    # A calibrated interval that has only been checked on its own calibration
    # fold has not been checked.
    lo_t, _pt_t, hi_t = conf.interval(Xte, model, nominal=0.90)
    cov = CAL.coverage(yte, lo_t, hi_t, nominal=0.90)

    imps = MLEV.permutation_importance(model, Xte, yte, FEATURE_NAMES,
                                       n_repeats=3, seed=SEED)
    pds = [XAI.partial_dependence(model, Xte, FEATURE_NAMES.index(nm), nm,
                                  seed=SEED) for nm, _d, _sd in imps[:5]]
    demo_X = build_features(elements_from_satrec(demo_sat), horizon_days, True)
    local = XAI.local_contributions(model, demo_X, Xtr, FEATURE_NAMES,
                                    seed=SEED)[:6]

    intelligence = {
        "model": "Phase 2 gradient boosting + Phase 3 normalised split conformal",
        "datasetRows": int(len(mldata)),
        "trainedOn": int(len(msplit.train)),
        "calibratedOn": int(conf.n_calibration),
        "split": "grouped by orbital population",
        "nominalCoverage": 0.90,
        "horizonDays": round(horizon_days, 4),
        "primary": unc_demo,
        "secondary": unc_threat,
        "combinedKm": round(combined, 6),
        "missKm": round(base[0], 4),
        "marginRatio": (round(base[0] / combined, 3) if combined > 0 else None),
        "ladder": ladder,
        "beatsPhysicsBaseline": bool(beats_physics),
        "improvementOverPhysicsPct": round(
            100.0 * (phys_mae - gb_mae) / phys_mae, 2) if phys_mae > 0 else None,
        "testCoverage": {
            "nominal": cov.nominal, "empirical": round(cov.empirical, 4),
            "gap": round(cov.gap, 4), "n": cov.n,
            "medianWidthDex": round(cov.median_width, 4),
            "verdict": cov.verdict(),
        },
        "featureNames": list(FEATURE_NAMES),
        "featureVector": feature_rows(demo_sat),
        "featureVectorThreat": feature_rows(threat_sat),
        "target": ("log10 of the TLE-to-TLE propagation-inconsistency magnitude "
                   "in km, over the requested interval"),
        "globalImportance": [
            {"feature": nm, "deltaMae": round(d, 5), "sd": round(sd, 5)}
            for nm, d, sd in imps[:8]],
        "localContributions": [
            {"feature": nm, "contributionDex": round(c, 4)} for nm, c in local],
        "summary": XAI.summarise(imps, pds),
        "caveat": ("A TLE-to-TLE propagation-consistency estimate, not true "
                   "position error and not a covariance. Public element sets "
                   "carry no covariance, so no collision probability is "
                   "computed anywhere in this system."),
    }
    log(f"    uncertainty {unc_demo['pointKm']:.3f} / "
        f"{unc_threat['pointKm']:.3f} km, combined {combined:.3f} km, "
        f"margin {intelligence['marginRatio']}x  "
        f"[{time.perf_counter()-t_ml:.1f}s]")
    log(f"    ladder: " + " | ".join(
        f"{e['name']} {e['maeLogDex']:.4f}" for e in ladder))
    log(f"    beats physics-only baseline: {beats_physics} "
        f"({intelligence['improvementOverPhysicsPct']}%)  "
        f"test coverage {cov.empirical:.1%} vs 90% nominal ({cov.verdict()})")
    log(f"    {intelligence['summary']}")

    # ---- failure case: SOLVE for the error, do not choose it ----
    # The error epoch is placed where a cross-track error has maximum
    # authority, so the solved magnitude is the smallest that can produce the
    # encounter. See failure.best_error_epoch_s for why that is not stagecraft.
    t_err = FAIL.best_error_epoch_s(demo_sat, T0, base[1])
    log(f"  solving for the velocity error at T+{t_err/3600:.3f} h ...")
    t_solve = time.perf_counter()
    impact = FAIL.solve_impact_delta_v(ev, demo_sat, threat_sat, t_err,
                                       base[1], baseline=base,
                                       dv_range_m_s=12.0, coarse_samples=25,
                                       refine_passes=4)
    log(f"    {impact.describe()}  "
        f"[{impact.searched} evaluations, {time.perf_counter()-t_solve:.1f}s]")

    fail_dev = Deviation(t_err, impact.dv_rsw_m_s / 1000.0, n_mm)
    pos_fail = np.array([apply_deviation(pos_nom[i], vel_nom[i], fail_dev,
                                         float(epochs[i]))[0]
                         for i in range(n_traj)])
    trajectories.append(EX.trajectory_record(
        "Failure trajectory", "failure", pos_fail, epochs, "#ff3b30",
        note=(f"RSW velocity error "
              f"[{impact.dv_rsw_m_s[0]:+.3f}, {impact.dv_rsw_m_s[1]:+.3f}, "
              f"{impact.dv_rsw_m_s[2]:+.3f}] m/s at T+{t_err/3600:.2f} h, "
              f"SOLVED over "
              f"{impact.searched} evaluations as the value that minimises the "
              f"miss distance ({impact.min_miss_km:.4f} km against a baseline "
              f"of {impact.baseline_miss_km:.4f} km) rather than chosen for "
              f"effect.")))

    # ---- cascade from the solved encounter point ----
    log("  propagating the fragment cloud ...")
    t_casc = time.perf_counter()
    _fp2, f_vel2 = generate_fragments(impact.position_km, impact.velocity_km_s,
                                      frag_model)
    casc = FAIL.propagate_fragments(
        impact.position_km, f_vel2,
        duration_s=max(min(3600.0, DURATION_S - impact.tca_offset_s), 600.0),
        step_s=60.0, integrator_step_s=15.0)
    casc_events = FAIL.count_cascade_conjunctions(
        casc, tracks.positions_km, [r["noradId"] for r in records],
        tracks.epochs_s - impact.tca_offset_s, threshold_km=25.0,
        max_events=300)
    log(f"    {casc.summary()}, {len(casc_events)} screened close approaches  "
        f"[{time.perf_counter()-t_casc:.1f}s]")


    # ---- ADR: which debris is worth removing, and what it would cost ----
    # Phase 5 built this and Phase 6 never surfaced it, so the import sat unused.
    # Exposure comes from the Phase 4 broad phase rather than a guess: shell
    # filter, then the mutual-node orbit-path filter. That is a NECESSARY
    # condition for an encounter, not a confirmed conjunction, and it is
    # labelled as such wherever it appears.
    log("  ADR: screening the catalogue for removal candidates ...")
    t_adr = time.perf_counter()
    pairs, sstats = SCREEN.screen(shapes_sel, pad_km=50.0)
    pairs = SCREEN.filter_by_orbit_path(pairs, shapes_sel,
                                        np.array(raan_sel), np.array(argp_sel),
                                        threshold_km=50.0)
    exposure = np.bincount(pairs.ravel(), minlength=len(shapes_sel)) if len(pairs) \
        else np.zeros(len(shapes_sel), dtype=int)
    log(f"    {sstats.describe()}")
    log(f"    orbit-path filter -> {len(pairs):,} pairs")

    adr_candidates = [
        (o.norad_id, o.name, sh, o.rcs_m2, int(exposure[i]))
        for i, (o, sh) in enumerate(zip(objs_sel, shapes_sel))
        if o.object_type is C.ObjectType.DEBRIS and o.norad_id != DEMO_NORAD]
    adr_ranked = ADR.prioritise(adr_candidates)[:12]

    adr = {
        "targets": [{
            "noradId": d.norad_id,
            "name": d.name,
            "score": round(d.score, 5),
            "components": {k: round(v, 4) for k, v in d.components.items()},
            "perigeeAltKm": round(d.plan.initial_perigee_km, 1),
            "apogeeAltKm": round(d.plan.initial_apogee_km, 1),
            "targetPerigeeKm": round(d.plan.target_perigee_km, 1),
            "deltaVMs": round(d.plan.delta_v_m_s, 2),
            "transferHours": round(d.plan.transfer_time_hours, 3),
            "method": d.plan.method,
            "feasible": bool(d.plan.feasible),
            "lifetimeYears": round(d.lifetime_years, 1),
            "screeningExposure": d.conjunction_count,
            "notes": list(d.plan.notes),
        } for d in adr_ranked],
        "candidatesConsidered": len(adr_candidates),
        "weights": ADR.PriorityWeights().normalised(),
        "exposureBasis": ("Phase 4 broad phase: apogee/perigee shell filter then "
                          "mutual-node orbit-path filter at 50 km. A necessary "
                          "condition for an encounter, NOT a confirmed "
                          "conjunction count."),
        "screening": {
            "objects": sstats.n_objects,
            "possiblePairs": sstats.total_possible_pairs,
            "afterShellFilter": sstats.candidate_pairs,
            "afterOrbitPathFilter": int(len(pairs)),
            "seconds": round(sstats.seconds, 3),
        },
        "disclaimer": ("Transfer cost is a single retrograde impulse at apogee "
                       "from the vis-viva equation. It is not a mission design: "
                       "no rendezvous, capture, attitude control or servicer "
                       "mass budget is modelled, and the priority score is a "
                       "transparent weighted sum, not a learned ranking."),
    }
    if adr_ranked:
        log(f"    top target {adr_ranked[0].norad_id} "
            f"{(adr_ranked[0].name or '')[:28]} score {adr_ranked[0].score:.4f} "
            f"dv {adr_ranked[0].plan.delta_v_m_s:.1f} m/s  "
            f"[{time.perf_counter()-t_adr:.1f}s]")


    # ---- threat assessment, from the Phase 4 ranking engine ----------------
    # Phase 4 built this indicator and the bundle never carried it, so the UI
    # had a miss distance and no assessment of what it means. The factors are
    # multiplied, not summed, and every one is exported: an indicator whose
    # components are hidden is a number the audience has to take on faith.
    def _ref(o, rec) -> ObjectRef:
        return ObjectRef(
            norad_id=rec["noradId"], name=rec["name"],
            object_type=rec["objectType"], ops_status=rec["opsStatus"],
            orbital_regime=rec["regime"], data_age_days=rec["ageDays"],
            freshness=rec["freshness"], source=rec["source"],
            source_timestamp=rec["epoch"])

    rec_demo = next(r for r in records if r["noradId"] == DEMO_NORAD)
    rec_threat = next(r for r in records if r["noradId"] == threat_obj.norad_id)
    tca_dt = T0 + timedelta(seconds=base[1])
    threat_event = ConjunctionEvent(
        event_id=make_event_id(DEMO_NORAD, threat_obj.norad_id, tca_dt),
        object_a=_ref(demo_obj, rec_demo), object_b=_ref(threat_obj, rec_threat),
        tca=tca_dt, miss_distance_km=base[0], relative_velocity_km_s=base[2],
        encounter_angle_deg=encounter_angle,
        position_a_km=[float(c) for c in r_at],
        position_b_km=[float(c) for c in r_th],
        velocity_a_km_s=[float(c) for c in _va],
        velocity_b_km_s=[float(c) for c in _vb],
        frame="TEME", screening_epoch=T0,
        ml_uncertainty_km=combined,
        ml_interval_km=(unc_demo["lowKm"], unc_demo["highKm"]),
        ml_interval_nominal=0.90,
        ml_model_version="phase2-gb + phase3-conformal",
        coarse_step_s=10.0)
    risk_value, risk_factors = TR.score(threat_event)
    threat = {
        "eventId": threat_event.event_id,
        "screeningRisk": round(risk_value, 6),
        "factors": {k: round(v, 5) for k, v in risk_factors.as_dict().items()},
        "explanation": TR.explain(threat_event),
        "encounterAngleDeg": round(encounter_angle, 3),
        "inputs": {
            "missDistanceKm": round(base[0], 4),
            "relativeVelocityKmS": round(base[2], 4),
            "timeToTcaS": round(base[1], 1),
            "mlUncertaintyKm": round(combined, 6),
            "dataAgeDaysA": rec_demo["ageDays"],
            "dataAgeDaysB": rec_threat["ageDays"],
            "objectTypeA": rec_demo["objectType"],
            "objectTypeB": rec_threat["objectType"],
        },
        "note": ("A screening INDICATOR, deliberately not called a probability. "
                 "It is the product of five bounded factors, each shown. "
                 "Deterministic orbital mechanics fixes the geometry; the ML "
                 "model contributes only the uncertainty factor."),
    }
    log(f"  threat: screening risk {risk_value:.5f}  "
        + " ".join(f"{k}={v:.2f}" for k, v in risk_factors.as_dict().items()))

    # ------------------------------------------------------------ timeline
    timeline = [
        {"key": "launch", "label": "Launch", "tS": 0.0,
         "text": f"Kinematic ascent from {site.name}."},
        {"key": "insertion", "label": "Insertion", "tS": 1.0,
         "text": "Demonstration satellite established in LEO."},
        {"key": "orbit", "label": "Nominal orbit", "tS": 300.0,
         "text": "Green trajectory is the canonical SGP4 prediction."},
        {"key": "error", "label": "Controlled error", "tS": round(t_burn, 1),
         "text": f"{err_dv_m_s:.2f} m/s along-track velocity error introduced."},
        {"key": "threat", "label": "Conjunction detected", "tS": round(base[1] - 1800, 1),
         "text": (f"Close approach with real object {threat_obj.norad_id} "
                  f"at {base[0]:.3f} km.")},
        {"key": "intelligence", "label": "Uncertainty", "tS": round(base[1] - 1500, 1),
         "text": (f"Calibrated 90% interval: combined {combined:.3f} km "
                  f"against a {base[0]:.3f} km miss.")},
        {"key": "mitigation", "label": "Mitigation analysis", "tS": round(base[1] - 900, 1),
         "text": f"{len(ranked)} candidates evaluated with secondary screening."},
        {"key": "tca", "label": "Time of closest approach", "tS": round(base[1], 1),
         "text": "Outcome shown for nominal, perturbed and mitigated cases."},
        {"key": "failure", "label": "Failure case",
         "tS": round(impact.tca_offset_s, 1),
         "text": (f"Solved {impact.delta_v_m_s:.4f} m/s RSW error drives "
                  f"the miss to {impact.min_miss_km:.3f} km.")},
        {"key": "adr", "label": "Debris removal",
         "tS": round(impact.tca_offset_s + 120.0, 1),
         "text": (f"{len(adr['targets'])} removal targets ranked from "
                  f"{adr['candidatesConsidered']} debris candidates.")},
        {"key": "cascade", "label": "Cascade",
         "tS": round(impact.tca_offset_s + 60.0, 1),
         "text": (f"{casc.fragment_count} fragments, {len(casc_events)} "
                  f"new close approaches screened.")},
    ]

    manifest = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "scenarioEpochUtc": T0.isoformat(),
        "frame": "TEME",
        "propagator": "SGP4 (sgp4 2.27, Vallado reference port)",
        "earthRadiusKm": EX.R_EARTH_KM,
        # GMST at the scenario epoch, from the Phase 1 time-system module. The
        # frontend rotates the globe by gmst0 + rate*t so the continents sit
        # correctly under the TEME object positions.
        "gmstRad": round(gmst_at(T0), 9),
        # Real solar direction, so the terminator sits where the Sun actually
        # is rather than where it looked best. Held fixed across the window:
        # the Sun moves about 1 deg/day, so 0.13 deg over three hours, which is
        # far below what a rendered terminator can show. The terminator still
        # sweeps the globe, because that motion is the EARTH rotating.
        "sunDirTeme": [round(float(c), 9) for c in sun_direction_teme(T0)],
        "subsolarPointDeg": [round(v, 4) for v in
                             subsolar_point(T0, gmst_at(T0))],
        "demoSatelliteId": DEMO_NORAD,
        "threatObjectId": threat_obj.norad_id,
        "catalogueSource": "CelesTrak GP (OMM) + SATCAT",
        "phaseProvenance": {
            "orbitalEngine": "Phase 1", "uncertaintyModel": "Phase 3",
            "conjunctionScreening": "Phase 4", "mitigation": "Phase 5",
            "integration": "Phase 7"},
        "cascade": cascade,
        "intelligence": intelligence,
        "launch": {
            "site": site.name,
            "latitudeDeg": site.latitude_deg,
            "longitudeDeg": site.longitude_deg,
            "durationS": 600.0,
            "kinematic": True,
            "startAltitudeKm": round(float(asc_alt[0]), 3),
            "endAltitudeKm": round(float(asc_alt[-1]), 3),
            "note": ("Kinematic ascent profile, not a validated trajectory "
                     "model. Both endpoints are real; the shape between them "
                     "is a display choice."),
        },
        "failure": {
            "deltaVMs": round(impact.delta_v_m_s, 6),
            "dvRswMs": [round(float(c), 6) for c in impact.dv_rsw_m_s],
            "errorEpochS": round(t_err, 1),
            "minMissKm": round(impact.min_miss_km, 5),
            "baselineMissKm": round(impact.baseline_miss_km, 5),
            "tcaOffsetS": round(impact.tca_offset_s, 2),
            "relativeSpeedKmS": round(impact.relative_speed_km_s, 4),
            "impact": bool(impact.impact),
            "contactThresholdKm": FAIL.CONTACT_THRESHOLD_KM,
            "evaluations": impact.searched,
            "positionKm": [round(float(c), 3) for c in impact.position_km],
            "note": ("The velocity error is SOLVED as the value that minimises "
                     "the miss distance across a swept and refined range, not "
                     "chosen to produce a collision. Miss distances come from "
                     "the Phase 5 evaluator with golden-section TCA refinement."),
        },
        "adr": adr,
        "threat": threat,
        "cascadeResult": {
            "fragmentCount": casc.fragment_count,
            # timesS are relative to the collision; startS puts them on the
            # scenario clock. Keeping them relative means the frontend never has
            # to subtract to index the fragment buffer.
            "startS": round(impact.tca_offset_s, 2),
            "reentered": casc.reentered,
            "timesS": [round(float(t), 1) for t in casc.times_s],
            "cloudRadiusKm": [round(float(v), 3) for v in casc.cloud_radius_km],
            "conjunctionCount": len(casc_events),
            "conjunctions": casc_events[:60],
            "screeningThresholdKm": 25.0,
            "propagator": ("two-body + J2 (fragments have no element set, so "
                           "SGP4 cannot represent them)"),
        },
        "notes": ("All positions precomputed by the canonical engine. The "
                  "frontend interpolates for display only and never propagates."),
    }

    timeline.sort(key=lambda step: step["tS"])

    bundle = EX.ScenarioBundle(manifest=manifest, objects=records,
                               tracks=tracks, trajectories=trajectories,
                               events=events, mitigation=mitigation,
                               timeline=timeline,
                               fragments=casc.positions_km)
    sizes = bundle.write(OUT)

    log(f"\n{SEP}\nBUNDLE WRITTEN -> {OUT}\n{SEP}")
    for k, v in sizes.items():
        log(f"  {k:<22} {v/1024:>10,.1f} KB")
    log(f"  total {sum(sizes.values())/1e6:.2f} MB  "
        f"[{time.perf_counter()-t_start:.1f}s]")


if __name__ == "__main__":
    main()
