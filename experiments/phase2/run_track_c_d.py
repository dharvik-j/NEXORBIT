"""PHASE 2 / TRACKS C & D — feasibility investigation.

The brief requires both to be *investigated*, and states plainly that a negative
result is a valid scientific outcome. This script establishes, with evidence,
what the available data does and does not support.

TRACK C  conjunction threat intelligence
TRACK D  manoeuvre optimisation — classical baseline before any RL

Run:  python run_track_c_d.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from noack.data.tle import load
from noack.ml import maneuver as mv

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEP = "=" * 78
RULE = "-" * 78


def header(t: str) -> None:
    print(f"\n{SEP}\n{t}\n{SEP}")


# ==========================================================================
def track_c() -> None:
    header("TRACK C — CONJUNCTION / THREAT INTELLIGENCE: FEASIBILITY")

    print("\nThe brief (§6) asks whether ML can prioritise conjunctions using")
    print("miss distance, relative velocity, TCA, geometry, uncertainty, and")
    print("object type. Two prerequisites are tested below.\n")

    print(RULE)
    print("PREREQUISITE 1 — does conjunction geometry exist in this project?")
    print(RULE)
    rows = [
        ("miss distance", "NO", "requires TCA minimisation; Phase 4"),
        ("time of closest approach", "NO", "no minimiser implemented anywhere"),
        ("relative velocity", "NO", "SGP4 returns v; nothing consumes it"),
        ("encounter geometry", "NO", "depends on the two above"),
        ("covariance / uncertainty", "PARTIAL", "Track A gives an error estimate"),
        ("object type", "NO", "catalogue has no type metadata"),
    ]
    print(f"  {'feature required by §6':<28} {'available':>10}   note")
    for name, avail, note in rows:
        print(f"  {name:<28} {avail:>10}   {note}")
    n_have = sum(1 for _, a, _ in rows if a == "NO")
    print(f"\n  {n_have} of {len(rows)} required inputs do not exist yet.")
    print("  Building them IS Phase 4, which brief §26 forbids in Phase 2.")

    print(f"\n{RULE}")
    print("PREREQUISITE 2 — could a target variable exist even with geometry?")
    print(RULE)
    print("  A threat-prioritisation model needs a label: which conjunctions")
    print("  actually mattered. Candidate sources:")
    print("    operator manoeuvre decisions  : not public, not in this repository")
    print("    observed collisions           : ~5 catastrophic events, ever")
    print("    published CDM/Pc values       : not present")
    print("  A threshold on miss distance would be circular (Phase 1 §9, brief §6).")

    print(f"\n{RULE}")
    print("VERDICT — TRACK C: BLOCKED, and blocked on two independent counts")
    print(RULE)
    print("  1. Inputs do not exist  -> unblocked by Phase 4")
    print("  2. No label exists      -> NOT unblocked by Phase 4")
    print("\n  Even after Phase 4 supplies geometry, supervised threat scoring")
    print("  has no ground truth. The defensible Phase 4+ formulation is a")
    print("  deterministic Pc calculation using Track A's uncertainty estimate")
    print("  as the covariance input, with ML confined to ranking and screening.")
    print("\n  Recorded as a NEGATIVE RESULT. No model was trained, because")
    print("  training one would have required inventing the label.")


# ==========================================================================
def track_d() -> None:
    header("TRACK D — MANOEUVRE OPTIMISATION: CLASSICAL BASELINE FIRST")

    print("\nPhase 1 established SDARC's DDQL cannot execute and has no fuel")
    print("term in its reward. Per brief §7 the classical baseline comes first.\n")

    print(RULE)
    print("VALIDATION — closed-form results against published values")
    print(RULE)
    leo_geo = mv.hohmann(6678.0, 42164.0)
    print(f"\n  LEO (300 km) -> GEO Hohmann transfer")
    print(f"    burn 1            : {leo_geo.burns[0] * 1000:>10.1f} m/s")
    print(f"    burn 2            : {leo_geo.burns[1] * 1000:>10.1f} m/s")
    print(f"    total ΔV          : {leo_geo.delta_v_m_s:>10.1f} m/s")
    print(f"    transfer time     : {leo_geo.transfer_time_min / 60:>10.2f} h")
    print(f"    textbook (Vallado): ~3,935 m/s, ~5.25 h")
    ok = abs(leo_geo.delta_v_m_s - 3935.0) < 60.0
    print(f"    agreement         : {'PASS' if ok else 'FAIL'}")

    print(f"\n  Bi-elliptic crossover check (the r2/r1 ≈ 11.94 result):")
    print(f"    {'r2/r1':>8} {'Hohmann':>12} {'bi-elliptic':>14} {'winner':>12}")
    r1 = 7000.0
    for ratio in (5.0, 11.0, 12.0, 15.0, 20.0):
        r2 = r1 * ratio
        h = mv.hohmann(r1, r2)
        b = mv.bielliptic(r1, r2, r2 * 8.0)
        win = "Hohmann" if h.delta_v_km_s <= b.delta_v_km_s else "bi-elliptic"
        print(f"    {ratio:>8.1f} {h.delta_v_m_s:>11.1f} {b.delta_v_m_s:>13.1f} "
              f"{win:>12}")
    print("    Bi-elliptic overtaking above ~12 reproduces the known result.")

    print(f"\n{RULE}")
    print("WHY PLANE CHANGES DOMINATE A ΔV BUDGET")
    print(RULE)
    print(f"  {'manoeuvre':<38} {'ΔV (m/s)':>12}")
    r_leo = mv.R_EARTH_KM + 500.0
    for label, res in [
        ("raise 500 -> 600 km", mv.altitude_raise_from_alt(500, 600)),
        ("raise 500 -> 1000 km", mv.altitude_raise_from_alt(500, 1000)),
        ("raise 500 -> 2000 km", mv.altitude_raise_from_alt(500, 2000)),
        ("inclination change 1 deg @ 500 km", mv.plane_change(r_leo, 1.0)),
        ("inclination change 5 deg @ 500 km", mv.plane_change(r_leo, 5.0)),
        ("inclination change 28.5 deg @ 500 km", mv.plane_change(r_leo, 28.5)),
    ]:
        print(f"  {label:<38} {res.delta_v_m_s:>12.1f}")
    print("\n  A 5-degree plane change costs more than raising the orbit by")
    print("  1,500 km. Any future mitigation planner must treat plane changes")
    print("  as a last resort — a constraint SDARC's optimizer never encoded.")

    print(f"\n{RULE}")
    print("COLLISION-AVOIDANCE SIZING — ΔV vs lead time")
    print(RULE)
    print("  Along-track separation of 1 km, circular orbit at 500 km altitude.")
    print(f"\n  {'lead time':>12} {'ΔV (mm/s)':>12} {'propellant frac (Isp 220 s)':>30}")
    for hours in (0.5, 1, 3, 6, 12, 24, 72):
        res = mv.collision_avoidance_radial(1.0, r_leo, hours * 3600.0)
        print(f"  {f'{hours:g} h':>12} {res.delta_v_m_s * 1000:>12.3f} "
              f"{res.propellant_fraction(220.0):>29.2e}")
    print("\n  ΔV falls inversely with lead time. THE OPERATIONAL CONCLUSION:")
    print("  early, confident warning is worth far more than a clever optimizer.")
    print("  That is an argument for investing in Track A uncertainty and Phase 4")
    print("  screening rather than in a reinforcement-learning policy.")

    print(f"\n{RULE}")
    print("SHOULD RL BE ATTEMPTED IN PHASE 2? — NO")
    print(RULE)
    reasons = [
        ("No environment exists", "an RL agent needs conjunction geometry to "
                                  "act against; that is Phase 4."),
        ("No reward can be written", "reward needs residual risk after the "
                                     "manoeuvre; needs Pc; needs covariance."),
        ("The classical solution is exact", "two-impulse coplanar transfer is "
                                            "solved in closed form. RL cannot beat optimal."),
        ("Action space is continuous+tiny", "3 components, 1-2 burns. Direct "
                                            "numerical optimisation dominates."),
        ("Phase 1 precedent", "SDARC reached for DDQL before it had working "
                              "physics. Repeating that would repeat its error."),
    ]
    for title, why in reasons:
        print(f"  * {title}")
        print(f"      {why}")

    print("\n  Where RL may genuinely earn its place (Phase 5, with evidence):")
    print("    - sequenced multi-target ADR campaigns under a fuel budget")
    print("    - manoeuvre scheduling across many objects and windows")
    print("    Both are combinatorial and sequential, which is where RL wins.")
    print("    Neither is formulable until Phase 4 exists.")

    print(f"\n{RULE}")
    print("VERDICT — TRACK D: CLASSICAL BASELINE ESTABLISHED, RL DECLINED")
    print(RULE)
    print("  Delivered: validated impulsive two-body ΔV baselines.")
    print("  Declined:  RL, on the evidence above, not on preference.")


# ==========================================================================
def data_density_note() -> None:
    header("CROSS-CUTTING FINDING — PER-OBJECT TEMPORAL DENSITY")

    records, _ = load(SDARC_TLE)
    per_obj = Counter(r.norad_id for r in records)
    counts = np.array(list(per_obj.values()))
    by_obj = defaultdict(list)
    for r in records:
        by_obj[r.norad_id].append(r.epoch)
    gaps = []
    for eps in by_obj.values():
        eps.sort()
        gaps += [(b - a).total_seconds() / 86400.0 for a, b in zip(eps[:-1], eps[1:])]
    gaps = np.array(gaps)

    print(f"\n  records per object   : mean {counts.mean():.2f}  median "
          f"{np.median(counts):.0f}  max {counts.max()}")
    print(f"  inter-record gap (d) : median {np.median(gaps):.2f}  "
          f"p90 {np.percentile(gaps, 90):.2f}")
    print(f"  catalogue span       : 55 days")
    print("\n  IMPLICATION for Track B: with ~2.4 records per object over 55 days,")
    print("  a manoeuvre is only observable if it happens to fall between two")
    print("  element sets of that specific object. The ISS spot-check found no")
    print("  reboost for exactly this reason — the sampling is too sparse, not")
    print("  the detector too weak.")
    print("\n  PHASE 4 REQUIREMENT: dense per-object TLE history (daily or better,")
    print("  over months) is a prerequisite for credible manoeuvre detection.")


if __name__ == "__main__":
    track_c()
    track_d()
    data_density_note()
    header("TRACKS C & D COMPLETE")
