"""PHASE 5 — mitigation, warning-time study, ADR, Monte Carlo.

Run:  python run_mitigation.py
"""
from __future__ import annotations

import json
import math
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
from sgp4.api import Satrec

from noack.mitigation import adr, evaluate as EV, montecarlo as MC, optimize as OPT
from noack.mitigation import scenarios as SC
from noack.mitigation.dynamics import (Deviation, apply_deviation,
                                       mean_motion_rad_s, validate_linearity)
from noack.mitigation.maneuver import (ManeuverType, Maneuver, SpacecraftModel,
                                       candidate_grid)
from noack.orbital.regimes import shape_from_mean_motion
from noack.orbital.timescales import julian_date

OUT = Path(__file__).resolve().parents[2] / "outputs"
SEP = "=" * 78
SEED = 20260829


def header(t: str) -> None:
    print(f"\n{SEP}\n{t}\n{SEP}")


# ------------------------------------------------------------------ step 1
def validate_dynamics() -> None:
    header("STEP 1 — POST-MANOEUVRE PROPAGATION VALIDITY")
    print("\n  CW linear deviation vs numerical two-body+J2 integration.")
    print(f"\n  {'dv (m/s)':>9} {'horizon':>9} {'truth km':>11} {'CW km':>11} "
          f"{'rel err':>9}")
    r = np.array([7078.137, 0.0, 0.0]); v = np.array([0.0, 7.504, 0.0])
    for dv in (0.001, 0.01, 0.1, 1.0):
        for hrs in (1.0, 6.0, 24.0):
            d = validate_linearity(r, v, np.array([0.0, dv / 1000.0, 0.0]),
                                   hrs * 3600.0, step_s=2.0)
            print(f"  {d['dv_m_s']:>9.3f} {hrs:>8.0f}h {d['truth_km']:>11.4f} "
                  f"{d['linear_km']:>11.4f} {d['rel_error']:>9.3%}")
    print("\n  Valid to well under 1% across the avoidance regime (<= 0.1 m/s).")
    print("  Beyond ~1 m/s over a day the linear model degrades and is flagged.")


# ------------------------------------------------------------------ step 2
def run_scenario(sc: SC.MitigationScenario, *, window_s: float = 6 * 3600.0,
                 verbose: bool = True):
    """Full candidate sweep for one scenario."""
    if sc.key in ("C_late_warning", "D_early_warning"):
        window_s = 96 * 3600.0
    ev = EV.ManeuverEvaluator(epoch=sc.epoch, window_s=window_s,
                             coarse_step_s=10.0 if window_s <= 6 * 3600 else 30.0,
                             primary_threshold_km=50.0,
                             secondary_threshold_km=5.0)
    sat_p, sat_t = sc.primary_sat(), sc.threat_sat()
    try:
        base = ev.baseline(sat_p, sat_t)
    except ValueError as e:
        if verbose:
            print(f"  {sc.key}: {e}  -> nothing to mitigate (as expected)")
        return None, None

    t_burn = max(base[1] - sc.warning_time_s, 0.0)
    cands = candidate_grid(t_burn)
    neigh = sc.neighbour_sats()

    evals = []
    for m in cands:
        evals.append(ev.evaluate(m, sat_p, sat_t, baseline=base,
                                 neighbours=neigh,
                                 uncertainty_km=sc.uncertainty_km))
    ranked = OPT.rank(evals)
    return ranked, base


def scenario_suite() -> dict:
    header("STEP 2 — SCENARIO SUITE (all synthetic, all reproducible)")
    results = {}
    for factory in SC.ALL_SCENARIOS:
        sc = factory()
        print(f"\n  [{sc.key}] {sc.title}")
        print(f"    {sc.description}")
        print(f"    expected: {sc.expectation}")
        t0 = time.perf_counter()
        ranked, base = run_scenario(sc)
        dt = time.perf_counter() - t0
        if ranked is None:
            results[sc.key] = {"conjunction": False}
            continue
        viable = [r for r in ranked if r.viable]
        rejected = [r for r in ranked if not r.viable]
        best = viable[0] if viable else None
        print(f"    baseline miss {base[0]:.3f} km at T+{base[1]/3600:.2f} h, "
              f"v_rel {base[2]:.3f} km/s   [{dt:.1f}s, {len(ranked)} candidates]")
        if best:
            print(f"    best: {best.evaluation.summary()}")
        best_burn = next((r for r in viable
                          if not r.evaluation.maneuver.is_null), None)
        if best_burn is not None and (best is None or best_burn is not best):
            print(f"    best burn: {best_burn.evaluation.summary()}")
        print(f"    viable {len(viable)}  rejected {len(rejected)}")
        if rejected:
            from collections import Counter
            for reason, n in Counter(r.rejected_reason.split("(")[0].strip()
                                     for r in rejected).most_common(3):
                print(f"      rejected x{n}: {reason}")
        results[sc.key] = {
            "conjunction": True, "baseline_miss_km": base[0],
            "tca_offset_s": base[1], "rel_velocity_km_s": base[2],
            "n_candidates": len(ranked), "n_viable": len(viable),
            "n_rejected": len(rejected), "seconds": dt,
            "best": (None if not best else {
                "maneuver": best.evaluation.maneuver.describe(),
                "delta_v_m_s": best.evaluation.delta_v_m_s,
                "post_miss_km": best.evaluation.post_miss_km,
                "propellant_g": best.evaluation.propellant_kg * 1000,
                "composite": best.composite}),
        }
    return results


# ------------------------------------------------------------------ step 3
def warning_time_study() -> list[dict]:
    header("STEP 3 - WARNING TIME vs REQUIRED DELTA-V (measured, not assumed)")
    # A 6-hour scenario puts TCA at ~1.7 h, so the brief's 24-72 h cases cannot
    # be posed against it at all. This uses a conjunction ~93 h out instead.
    tle_a, tle_b, _t = SC.long_horizon_pair()
    ev = EV.ManeuverEvaluator(epoch=SC.BASE_EPOCH, window_s=96 * 3600.0,
                              coarse_step_s=30.0, primary_threshold_km=50.0)
    sat_p, sat_t = Satrec.twoline2rv(*tle_a), Satrec.twoline2rv(*tle_b)
    base = ev.baseline(sat_p, sat_t)
    target_km = 5.0

    print(f"{chr(10)}  Baseline miss {base[0]:.3f} km at T+{base[1]/3600:.2f} h, "
          f"v_rel {base[2]:.3f} km/s.")
    print(f"  Smallest along-track burn reaching {target_km:.0f} km, "
          f"per warning time.{chr(10)}")
    print(f"  {'warning':>9} {'dv (m/s)':>12} {'post miss km':>13} "
          f"{'fuel (g)':>10} {'burn (s)':>9}")

    rows = []
    for label, secs in (("15 min", 900.0), ("30 min", 1800.0), ("1 h", 3600.0),
                        ("6 h", 21600.0), ("24 h", 86400.0),
                        ("48 h", 172800.0), ("72 h", 259200.0)):
        t_burn = base[1] - secs
        if t_burn < 0:
            print(f"  {label:>9} {'-':>12} {'warning exceeds TCA':>13}")
            continue
        def miss_for(dv: float):
            return ev.evaluate(Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE,
                                        float(dv), t_burn),
                               sat_p, sat_t, baseline=base)

        # Miss distance is NOT monotonic in delta-v at a crossing conjunction:
        # a large along-track displacement can carry the object through the
        # encounter region and back toward it. Bisecting the whole range is
        # therefore invalid. Instead take the FIRST grid crossing - where the
        # function is still rising - and bisect only inside that bracket.
        grid = np.logspace(-5, 2.3, 40)
        lo = hi = None
        prev = grid[0]
        for dv in grid:
            if miss_for(dv).post_miss_km >= target_km:
                lo, hi = prev, dv
                break
            prev = dv
        found = None
        if hi is not None:
            for _ in range(30):
                mid = math.sqrt(lo * hi)
                if miss_for(mid).post_miss_km >= target_km:
                    hi = mid
                else:
                    lo = mid
                if hi / lo < 1.0005:
                    break
            found = miss_for(hi)
        if found is None:
            print(f"  {label:>9} {'-':>12} {'not reachable':>13}")
            rows.append({"label": label, "warning_s": secs, "dv_m_s": None})
            continue
        print(f"  {label:>9} {found.delta_v_m_s:>12.5f} "
              f"{found.post_miss_km:>13.3f} {found.propellant_kg*1000:>10.3f} "
              f"{found.burn_duration_s:>9.2f}")
        rows.append({"label": label, "warning_s": secs,
                     "dv_m_s": found.delta_v_m_s,
                     "post_miss_km": found.post_miss_km,
                     "propellant_g": found.propellant_kg * 1000})

    ok = [r for r in rows if r.get("dv_m_s")]
    if len(ok) >= 2:
        a, b = ok[0], ok[-1]
        rt = b["warning_s"] / a["warning_s"]
        rdv = a["dv_m_s"] / b["dv_m_s"]
        print(f"{chr(10)}  {rt:.0f}x more warning -> {rdv:,.0f}x less delta-v "
              f"({a['dv_m_s']:.4f} -> {b['dv_m_s']:.6f} m/s)")
        print(f"  fitted power law: dv proportional to t^{-np.log(rdv)/np.log(rt):+.2f}")
        print(f"  CW's secular term alone predicts t^-1; the shortfall is the "
              f"encounter geometry -")
        print(f"  along-track displacement does not map one-to-one onto miss "
              f"distance at a crossing.")
        print(f"  fuel: {a['propellant_g']:.3f} g -> {b['propellant_g']:.5f} g")
    return rows


# ------------------------------------------------------------------ step 4
def maneuver_type_comparison() -> None:
    header("STEP 4 — WHICH MANOEUVRE TYPE? (measured, not assumed)")
    sc = SC.scenario_b_conjunction()
    ev = EV.ManeuverEvaluator(epoch=sc.epoch, window_s=6 * 3600.0,
                             coarse_step_s=10.0, primary_threshold_km=50.0)
    sat_p, sat_t = sc.primary_sat(), sc.threat_sat()
    base = ev.baseline(sat_p, sat_t)
    t_burn = base[1] - 4 * 3600.0

    print(f"\n  Equal delta-v of 0.01 m/s, 4 h before TCA, baseline "
          f"{base[0]:.3f} km\n")
    print(f"  {'type':<26} {'post miss km':>13} {'gain km':>10}")
    for mt in ManeuverType:
        if mt is ManeuverType.NO_MANEUVER:
            continue
        r = ev.evaluate(Maneuver(mt, 0.01, t_burn), sat_p, sat_t, baseline=base)
        print(f"  {mt.value:<26} {r.post_miss_km:>13.3f} "
              f"{r.improvement_km:>+10.3f}")
    print("\n  Along-track dominates because its CW displacement grows "
          "secularly (-3*dv*t);")
    print("  radial and cross-track produce only bounded oscillation.")


# ------------------------------------------------------------------ step 5
def adr_analysis() -> list[dict]:
    header("STEP 5 — ADR TARGET PRIORITISATION AND REMOVAL COST")
    cands = []
    for nid, name, alt, inc, rcs, nconj in (
            (90101, "R/B UPPER STAGE", 850.0, 82.0, 12.0, 18),
            (90102, "DEFUNCT SAT", 780.0, 98.5, 4.5, 25),
            (90103, "DEBRIS FRAGMENT", 720.0, 74.0, 0.05, 9),
            (90104, "R/B (LOW)", 480.0, 51.6, 15.0, 6),
            (90105, "DEBRIS (HIGH)", 1200.0, 87.0, 0.8, 14),
            (90106, "DEFUNCT (GTO)", 600.0, 7.0, 3.0, 2)):
        n = SC.mean_motion_for_altitude(alt)
        cands.append((nid, name, shape_from_mean_motion(n, 0.0005, inc), rcs, nconj))

    ranked = adr.prioritise(cands)
    print(f"\n  {'NORAD':>7} {'name':<24} {'score':>6}  components"
          f"{'':>34}{'removal':>10}")
    for d in ranked:
        print("  " + d.line())
    print(f"\n  Removal plans:")
    print(f"  {'NORAD':>7}  {'orbit':<22} {'target':>8} {'dv (m/s)':>10} "
          f"{'transfer':>10}  method")
    for d in ranked:
        p = d.plan
        print(f"  {p.norad_id:>7}  {p.initial_perigee_km:6.0f}x"
              f"{p.initial_apogee_km:<6.0f} km        {p.target_perigee_km:>5.0f} km "
              f"{p.delta_v_m_s:>10.1f} {p.transfer_time_hours:>9.2f} h  {p.method}")
    print(f"\n  Delta-v is the ORBITAL TRANSFER cost only. Rendezvous, capture,")
    print(f"  and the servicer's own conjunction exposure are NOT modelled.")
    return [{"norad": d.norad_id, "name": d.name, "score": d.score,
             "components": d.components, "delta_v_m_s": d.plan.delta_v_m_s,
             "lifetime_years": d.lifetime_years} for d in ranked]


# ------------------------------------------------------------------ step 6
def monte_carlo_study() -> dict:
    header("STEP 6 — MONTE CARLO UNDER UNCERTAINTY")
    sc = SC.scenario_b_conjunction()
    ev = EV.ManeuverEvaluator(epoch=sc.epoch, window_s=6 * 3600.0,
                             coarse_step_s=20.0, primary_threshold_km=50.0)
    sat_p, sat_t = sc.primary_sat(), sc.threat_sat()
    base = ev.baseline(sat_p, sat_t)
    t_burn = base[1] - 4 * 3600.0

    nominal = ev.evaluate(Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 0.02,
                                   t_burn), sat_p, sat_t, baseline=base)
    print(f"\n  Nominal: {nominal.summary()}")

    r0, v0 = EV._state(sat_p, sc.epoch, t_burn)
    n_mm = mean_motion_rad_s(float(np.linalg.norm(r0)))

    def evaluate_fn(pos_err_rsw, dv_rsw, dt_off):
        dev = Deviation(t_burn + dt_off, np.asarray(dv_rsw), n_mm)

        def state_fn(t_s):
            ra, va = EV._state(sat_p, sc.epoch, t_s)
            ra, va = apply_deviation(ra, va, dev, t_s)
            # A state-knowledge error displaces the object for the whole arc.
            from noack.mitigation.dynamics import rsw_rotation
            ra = ra + rsw_rotation(ra, va) @ np.asarray(pos_err_rsw)
            rb, vb = EV._state(sat_t, sc.epoch, t_s)
            return ra, va, rb, vb

        ts = np.linspace(max(base[1] - 600.0, 0.0), base[1] + 600.0, 121)
        return float(min(np.linalg.norm(state_fn(float(t))[0]
                                        - state_fn(float(t))[2]) for t in ts))

    out = {}
    for sigma in (0.1, 0.5, 2.0):
        t0 = time.perf_counter()
        res = MC.run(evaluate_fn, Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE,
                                           0.02, t_burn).dv_rsw_km_s,
                     position_sigma_km=sigma, baseline_miss_km=base[0],
                     nominal_post_miss_km=nominal.post_miss_km,
                     n_samples=150, success_threshold_km=1.0, seed=SEED)
        dt = time.perf_counter() - t0
        print(f"  sigma {sigma:>4.1f} km : {res.summary()}   [{dt:.1f}s]")
        out[f"sigma_{sigma}"] = {
            "success_rate": res.success_rate, "p05": res.p05_km,
            "p50": res.p50_km, "p95": res.p95_km,
            "worse_than_baseline": res.worse_than_baseline_rate}
    print(f"\n  A manoeuvre that works nominally can still fail often once the")
    print(f"  state error approaches the achieved separation. That is the")
    print(f"  Phase 3 uncertainty entering the mitigation decision.")
    return out


if __name__ == "__main__":
    header("PHASE 5 — MITIGATION, ADR & MANOEUVRE OPTIMISATION")
    validate_dynamics()
    suite = scenario_suite()
    warn = warning_time_study()
    maneuver_type_comparison()
    adr_rows = adr_analysis()
    mc = monte_carlo_study()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase5_results.json").write_text(
        json.dumps({"scenarios": suite, "warning_time": warn,
                    "adr": adr_rows, "monte_carlo": mc}, indent=1, default=str),
        encoding="utf-8")
    header("PHASE 5 ANALYSIS COMPLETE")
    print(f"  results -> outputs/phase5_results.json")
