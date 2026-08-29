"""
NOACK Phase 1 audit — A1: reference-frame consistency of SDARC collision detection.

HYPOTHESIS
    SDARC compares a rocket position expressed in an Earth-fixed (ECEF-like) frame
    against SGP4 debris positions expressed in TEME (a quasi-inertial frame),
    without applying the Earth-rotation transformation between them.

    src/core/trajectory_calculator.py:31-33
        x0 = R*cos(lat)*cos(lon); y0 = R*cos(lat)*sin(lon); z0 = R*sin(lat)
        -> Earth-FIXED (rotates with the planet)

    src/core/collision_detector.py:54-58
        e, r, v = sat.sgp4(jd, fr); debris_pos = r*1000
        -> TEME (does NOT rotate with the planet)

    src/core/collision_detector.py:58
        distance = norm(rocket_pos - debris_pos)
        -> subtracts vectors defined in two different frames

MEASUREMENT
    For real catalogue objects, compute the position difference between the TEME
    vector SGP4 returns and the same physical point expressed in ECEF. That
    difference is the systematic error SDARC injects into every range it computes.

Run:  python audit_frames.py
"""
import math
from datetime import datetime, timezone

import numpy as np
from sgp4.api import Satrec, jday

TLE_PATH = r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt"
# SDARC's own default launch epoch for this catalogue (earliest TLE epoch).
EPOCH = datetime(2025, 1, 16, 21, 19, 17, tzinfo=timezone.utc)


def gmst_rad(jd, fr):
    """Greenwich Mean Sidereal Time (radians), Vallado Alg. 15 / IAU-82.

    This is the rotation angle between the Earth-fixed frame and TEME. SDARC
    never applies it; this function exists solely to measure what omitting it costs.
    """
    tut1 = ((jd - 2451545.0) + fr) / 36525.0
    gmst_sec = (67310.54841
                + (876600.0 * 3600.0 + 8640184.812866) * tut1
                + 0.093104 * tut1 * tut1
                - 6.2e-6 * tut1 * tut1 * tut1)
    gmst = math.radians((gmst_sec % 86400.0) / 240.0)  # 240 s per degree
    return gmst % (2.0 * math.pi)


def teme_to_ecef(r_teme, theta):
    """Rotate a TEME position vector into the Earth-fixed frame about +Z by -theta."""
    c, s = math.cos(theta), math.sin(theta)
    x, y, z = r_teme
    return np.array([c * x + s * y, -s * x + c * y, z])


def load_tles(path, limit):
    sats, seen = [], set()
    with open(path, "r") as fh:
        lines = fh.readlines()
    for i in range(0, len(lines) - 1, 2):
        l1, l2 = lines[i].strip(), lines[i + 1].strip()
        if not (l1.startswith("1 ") and l2.startswith("2 ")):
            continue
        norad = l1[2:7].strip()
        if norad in seen:            # one record per object for this test
            continue
        try:
            sats.append((norad, Satrec.twoline2rv(l1, l2)))
            seen.add(norad)
        except Exception:
            continue
        if len(sats) >= limit:
            break
    return sats


def main():
    jd, fr = jday(EPOCH.year, EPOCH.month, EPOCH.day,
                  EPOCH.hour, EPOCH.minute, EPOCH.second)
    theta = gmst_rad(jd, fr)

    print("=" * 74)
    print("NOACK PHASE 1 / AUDIT A1 — REFERENCE-FRAME CONSISTENCY")
    print("=" * 74)
    print(f"Evaluation epoch (UTC) : {EPOCH:%Y-%m-%d %H:%M:%S}")
    print(f"Julian date            : {jd + fr:.6f}")
    print(f"GMST                   : {math.degrees(theta):.4f} deg")
    print("  -> This is the angle SDARC implicitly assumes to be ZERO.\n")

    sats = load_tles(TLE_PATH, limit=3000)
    print(f"Objects evaluated      : {len(sats)} (unique NORAD IDs)\n")

    errors_km, alts_km, ok = [], [], 0
    for _, sat in sats:
        e, r, _v = sat.sgp4(jd, fr)
        if e != 0:
            continue
        r_teme = np.array(r)                      # km, TEME
        r_ecef = teme_to_ecef(r_teme, theta)      # km, Earth-fixed
        errors_km.append(np.linalg.norm(r_teme - r_ecef))
        alts_km.append(np.linalg.norm(r_teme) - 6378.137)
        ok += 1

    errors_km = np.array(errors_km)
    alts_km = np.array(alts_km)

    print(f"Successful propagations: {ok}\n")
    print("FRAME-MISMATCH ERROR  |r_TEME - r_ECEF|  (km)")
    print("-" * 74)
    print(f"  min      : {errors_km.min():12,.1f}")
    print(f"  median   : {np.median(errors_km):12,.1f}")
    print(f"  mean     : {errors_km.mean():12,.1f}")
    print(f"  max      : {errors_km.max():12,.1f}")
    print(f"  p95      : {np.percentile(errors_km, 95):12,.1f}")
    print()
    print("SDARC's collision threshold is 1.0 km (collision_detector.py:7).")
    frac = float((errors_km > 1.0).mean())
    print(f"  Fraction of objects whose frame error alone exceeds that "
          f"threshold: {frac * 100:.2f}%")
    print(f"  Median error / threshold ratio: {np.median(errors_km) / 1.0:,.0f}x")
    print()

    # Error scales with distance from the rotation axis, so report by altitude band.
    print("ERROR BY ALTITUDE BAND")
    print("-" * 74)
    print(f"{'band (km)':>18} {'n':>7} {'median err (km)':>18} {'max err (km)':>16}")
    for lo, hi in [(0, 1000), (1000, 5000), (5000, 20000), (20000, 40000), (40000, 1e9)]:
        m = (alts_km >= lo) & (alts_km < hi)
        if m.sum() == 0:
            continue
        label = f"{lo:,}-{hi:,}" if hi < 1e9 else f">{lo:,}"
        print(f"{label:>18} {int(m.sum()):>7} {np.median(errors_km[m]):>18,.1f} "
              f"{errors_km[m].max():>16,.1f}")

    print()
    print("VERDICT")
    print("-" * 74)
    print("  Every range SDARC computes carries a systematic error of order")
    print(f"  {np.median(errors_km):,.0f} km (median), against a 1 km detection")
    print("  threshold. The comparison is not physically meaningful.")
    print("=" * 74)


if __name__ == "__main__":
    main()
