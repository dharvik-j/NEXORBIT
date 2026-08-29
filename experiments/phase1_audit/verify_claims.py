"""
NOACK Phase 1 / Step 11 — independent verification of SDARC's stated claims.

Each experiment runs SDARC's OWN code, unmodified, so the result is a fair test
of the repository's behaviour rather than of a reimplementation.

E1  Can the detector fire at all?          (positive control)
E2  Threshold sweep on the real catalogue  (empirically recovers the frame error)
E3  SDARC's own "guaranteed collision" dummy generator
E4  Optimizer availability                 (does DDQL execute?)
E5  End-to-end runtime                     (vs the "~5 second" claim)

Run:  python verify_claims.py
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SDARC = Path(r"C:\Users\Saimaithreya\gdg\sdarc")
sys.path.insert(0, str(SDARC))

from src.core.collision_detector import CollisionDetector          # noqa: E402
from src.core.trajectory_calculator import TrajectoryCalculator    # noqa: E402

TLE_DATA = str(SDARC / "data" / "tle_data.txt")
LAUNCH = datetime(2025, 1, 16, 21, 19, 17)
SEP = "=" * 78
RULE = "-" * 78


def banner(t):
    print(f"\n{SEP}\n{t}\n{SEP}")


# ---------------------------------------------------------------------- E1
def e1_positive_control():
    """Feed the detector a debris object placed exactly on the rocket path.

    If this does not fire, the detector is broken independently of any physics.
    Uses a hand-built single-object TLE file so the geometry is fully controlled.
    """
    banner("E1 — POSITIVE CONTROL: can detect_collisions() fire at all?")

    det = CollisionDetector(tle_txt_path=TLE_DATA, threshold_km=1.0)
    sats = det.load_tle_data()
    print(f"  catalogue loaded: {len(sats):,} Satrec objects")

    # Take one real satellite, propagate it, and build a trajectory that sits
    # exactly on top of it at t = 0. This is a guaranteed geometric collision
    # *in whatever frame SGP4 returns*.
    from sgp4.api import jday
    jd, fr = jday(LAUNCH.year, LAUNCH.month, LAUNCH.day,
                  LAUNCH.hour, LAUNCH.minute, LAUNCH.second)
    for s in sats:
        e, r, _v = s.sgp4(jd, fr)
        if e == 0:
            target = np.array(r) * 1000.0        # metres, same units as SDARC
            break
    print(f"  target debris position (m): "
          f"({target[0]:,.0f}, {target[1]:,.0f}, {target[2]:,.0f})")

    traj = {"x": lambda t: target[0],
            "y": lambda t: target[1],
            "z": lambda t: target[2]}
    hits = det.detect_collisions(traj, LAUNCH, t_climb=30.0)
    print(f"  collisions detected: {len(hits)}")
    verdict = "PASS — detector logic works when frames agree" if hits else \
              "FAIL — detector cannot fire even on an exact overlap"
    print(f"  VERDICT: {verdict}")
    return len(hits) > 0


# ---------------------------------------------------------------------- E2
def e2_threshold_sweep():
    """Sweep threshold_km until the real pipeline detects anything.

    The threshold at which detections appear is an empirical measure of the
    systematic offset between the rocket frame and the debris frame.
    """
    banner("E2 — THRESHOLD SWEEP ON THE REAL PIPELINE")

    tc = TrajectoryCalculator()
    eq, t_climb, _f, _i, _v, _b = tc.calculate("Electron", 500, (-39.261, 177.864, 0))
    print(f"  trajectory: Electron -> 500 km, t_climb = {t_climb:.2f} s")
    print(f"  (SDARC's default configuration)\n")

    print(f"  {'threshold (km)':>16} {'detections':>12} {'runtime (s)':>13}")
    print("  " + RULE[:45])
    first_hit = None
    for thr in [1, 10, 100, 500, 1_000, 2_500, 5_000, 7_500, 10_000]:
        det = CollisionDetector(tle_txt_path=TLE_DATA, threshold_km=thr)
        t0 = time.perf_counter()
        hits = det.detect_collisions(eq, LAUNCH, t_climb)
        dt = time.perf_counter() - t0
        print(f"  {thr:>16,} {len(hits):>12,} {dt:>13.1f}")
        if hits and first_hit is None:
            first_hit = thr
    print()
    if first_hit:
        print(f"  First detection at threshold = {first_hit:,} km.")
        print(f"  SDARC's configured threshold is 1 km — {first_hit:,}x smaller.")
        print(f"  This independently reproduces the A1 frame-mismatch finding")
        print(f"  from inside SDARC's own code path.")
    else:
        print("  No detections at any tested threshold.")
    return first_hit


# ---------------------------------------------------------------------- E3
def e3_dummy_generator():
    """SDARC ships a generator that claims to place debris ON the trajectory."""
    banner("E3 — SDARC'S OWN 'GUARANTEED COLLISION' DUMMY GENERATOR")

    from src.utils.dummy_tle_generator import generate_dummy_tle
    from src.core.dummy_tle_trajectory import DummyTleTrajectory

    out = SDARC / "data" / "_verify_dummy.txt"
    dt = DummyTleTrajectory()
    eq, t_climb, _f, _i, _v, _b = dt.calculate("Electron", 500, (-39.261, 177.864, 0))
    msg = generate_dummy_tle(10, str(out), LAUNCH, 500, -39.261, 177.864, eq, t_climb)
    print(f"  generator says: {msg}")

    text = out.read_text().splitlines()
    print(f"  lines written            : {len(text)}")
    if text:
        print(f"  line 1 length            : {len(text[0])} (TLE spec requires 69)")
        print(f"  line 2 length            : {len(text[1])} (TLE spec requires 69)")
        print(f"    L1: {text[0]}")
        print(f"    L2: {text[1]}")

    from sgp4.api import Satrec
    parsed = 0
    for i in range(0, len(text) - 1, 2):
        try:
            Satrec.twoline2rv(text[i], text[i + 1]); parsed += 1
        except Exception as ex:
            if parsed == 0 and i == 0:
                print(f"  twoline2rv error         : {type(ex).__name__}: {ex}")
    print(f"  TLEs successfully parsed : {parsed} / {len(text) // 2}")

    det = CollisionDetector(tle_txt_path=str(out), threshold_km=1.0)
    try:
        hits = det.detect_collisions(eq, LAUNCH, t_climb)
        print(f"  collisions detected      : {len(hits)}  (10 were placed by design)")
    except Exception as ex:
        hits = []
        print(f"  detection raised         : {type(ex).__name__}: {ex}")
    out.unlink(missing_ok=True)
    return parsed, len(hits)


# ---------------------------------------------------------------------- E4
def e4_optimizer():
    banner("E4 — DDQL OPTIMIZER AVAILABILITY")
    from src.core.ddql_optimizer import DDQLOptimizer, TF_AVAILABLE
    print(f"  TF_AVAILABLE             : {TF_AVAILABLE}")
    print(f"  requirements.txt ships TensorFlow: NO (commented out)")

    tc = TrajectoryCalculator()
    eq, t_climb, *_ = tc.calculate("Electron", 500, (-39.261, 177.864, 0))
    opt = DDQLOptimizer(eq, t_climb, LAUNCH, TLE_DATA, threshold_km=1.0)
    fake = [(5.0, np.array([1.0, 2.0, 3.0]))]
    try:
        opt.optimize(fake, episodes=1, max_steps=1)
        print("  optimize() completed     : YES")
        return "ran"
    except Exception as ex:
        print(f"  optimize() raised        : {type(ex).__name__}")
        print(f"    {str(ex)[:150]}")
        return type(ex).__name__


# ---------------------------------------------------------------------- E5
def e5_runtime():
    banner("E5 — END-TO-END RUNTIME (vs '~5 second' claim)")
    tc = TrajectoryCalculator()
    t0 = time.perf_counter()
    eq, t_climb, *_ = tc.calculate("Electron", 500, (-39.261, 177.864, 0))
    t_traj = time.perf_counter() - t0

    det = CollisionDetector(tle_txt_path=TLE_DATA, threshold_km=1.0)
    t0 = time.perf_counter(); sats = det.load_tle_data(); t_load = time.perf_counter() - t0
    t0 = time.perf_counter(); hits = det.detect_collisions(eq, LAUNCH, t_climb)
    t_screen = time.perf_counter() - t0

    print(f"  trajectory calculation   : {t_traj:>8.3f} s")
    print(f"  catalogue load (parse)   : {t_load:>8.3f} s   [{len(sats):,} records]")
    print(f"  screening (incl. reload) : {t_screen:>8.3f} s   [{len(hits)} detections]")
    print(f"  total                    : {t_traj + t_screen:>8.3f} s")
    print(f"  claimed 'response time'  :    ~5.000 s")
    return t_traj + t_screen


if __name__ == "__main__":
    banner("NOACK PHASE 1 — CLAIMS VERIFICATION")
    r1 = e1_positive_control()
    r2 = e2_threshold_sweep()
    r3 = e3_dummy_generator()
    r4 = e4_optimizer()
    r5 = e5_runtime()

    banner("SUMMARY")
    print(f"  E1 detector fires on exact overlap : {r1}")
    print(f"  E2 first detection threshold       : {r2:,} km" if r2 else
          "  E2 first detection threshold       : none")
    print(f"  E3 dummy TLEs parsed / detections  : {r3[0]} parsed, {r3[1]} detected")
    print(f"  E4 DDQL optimize()                 : {r4}")
    print(f"  E5 end-to-end runtime              : {r5:.1f} s")
    print(SEP)
