"""NOACK Phase 1 — integration check of the foundation on the real catalogue.

Runs the new data + orbital layers over SDARC's own TLE corpus and reports the
same quantities SDARC reports, so the two can be compared directly.

This is NOT a claim that NOACK's conjunction screening is finished — Phase 1
deliberately stops at correct states with correct frames and honest provenance.
Screening geometry and TCA refinement are Phase 4 work.

Run:  python foundation_demo.py
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from noack.data import tle
from noack.orbital import frames
from noack.orbital.frames import Frame
from noack.orbital.propagation import Sgp4Propagator, ranges_to
from noack.orbital.timescales import gmst_at

SDARC = Path(r"C:\Users\Saimaithreya\gdg\sdarc")
TLE_PATH = SDARC / "data" / "tle_data.txt"
LAUNCH = datetime(2025, 1, 16, 21, 19, 17, tzinfo=timezone.utc)
# Rocket Lab LC-1, Mahia Peninsula — SDARC's default launch site.
SITE_LAT, SITE_LON = -39.261, 177.864

SEP = "=" * 78
RULE = "-" * 78


def main():
    print(SEP)
    print("NOACK PHASE 1 — FOUNDATION INTEGRATION CHECK")
    print(SEP)

    # ------------------------------------------------------------ ingest
    t0 = time.perf_counter()
    records, report = tle.load(TLE_PATH)
    t_load = time.perf_counter() - t0
    print(f"\n[1] INGEST  ({t_load:.2f} s)")
    print(RULE)
    for line in report.describe().splitlines():
        print("  " + line)

    # -------------------------------------------------- de-duplicate
    t0 = time.perf_counter()
    unique = tle.select_epoch(records, LAUNCH, report)
    t_dedup = time.perf_counter() - t0
    print(f"\n[2] DE-DUPLICATION  ({t_dedup:.2f} s)")
    print(RULE)
    print(f"  records in                : {len(records):>10,}")
    print(f"  distinct objects kept     : {len(unique):>10,}")
    print(f"  phantom duplicates removed: {len(records) - len(unique):>10,} "
          f"({(len(records) - len(unique)) / len(records) * 100:.1f}%)")
    print("  SDARC screens all 59,557 records as independent hazards.")

    # ------------------------------------------------- epoch validity
    ages = np.array(tle.propagation_ages_days(unique, LAUNCH))
    usable, stale = tle.filter_by_age(unique, LAUNCH, max_age_days=7.0)
    print(f"\n[3] EPOCH VALIDITY AT {LAUNCH:%Y-%m-%d %H:%M} UTC")
    print(RULE)
    print(f"  median propagation age    : {np.median(ages):>10.2f} days")
    print(f"  within +/-7 days          : {len(usable):>10,} "
          f"({len(usable) / len(unique) * 100:.2f}%)")
    print(f"  beyond +/-7 days          : {len(stale):>10,} "
          f"({len(stale) / len(unique) * 100:.2f}%)")
    print("  NOACK surfaces this split; SDARC propagates all of it silently.")

    # ------------------------------------------------------ propagate
    t0 = time.perf_counter()
    prop = Sgp4Propagator(unique, source=f"tle:{TLE_PATH.name}")
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = prop.propagate(LAUNCH)
    t_prop = time.perf_counter() - t0

    print(f"\n[4] PROPAGATION")
    print(RULE)
    print(f"  Satrec build (once)       : {t_build:>10.2f} s  [{len(prop):,} objects]")
    print(f"  vectorised propagate      : {t_prop:>10.3f} s")
    print(f"  rate                      : {len(prop) / t_prop:>10,.0f} prop/s")
    print(f"  valid states              : {result.n_valid:>10,} / {result.n_total:,}")
    for reason, n in result.failures_by_reason().items():
        print(f"    rejected[{reason[:44]:<44}] {n:>6,}")
    print("  SDARC accepts every state with error code 0, including the")
    print("  physically impossible ones counted above.")

    # ------------------------------------------- frame-correct ranging
    print(f"\n[5] RANGING — WITH AND WITHOUT THE FRAME CORRECTION")
    print(RULE)
    theta = gmst_at(LAUNCH)
    site_ecef = frames.geodetic_to_ecef(SITE_LAT, SITE_LON, 0.0)
    site_teme, _ = frames.ecef_to_teme(site_ecef, None, theta)
    print(f"  GMST at epoch             : {np.degrees(theta):>10.4f} deg")
    print(f"  launch site (ECEF)        : "
          f"({site_ecef[0]:9.2f}, {site_ecef[1]:9.2f}, {site_ecef[2]:9.2f}) km")
    print(f"  launch site (TEME)        : "
          f"({site_teme[0]:9.2f}, {site_teme[1]:9.2f}, {site_teme[2]:9.2f}) km")

    correct = ranges_to(result, site_teme, Frame.TEME)          # both TEME
    wrong = ranges_to(result, site_ecef, Frame.TEME)            # SDARC's mistake
    fin_c = correct[np.isfinite(correct)]
    fin_w = wrong[np.isfinite(wrong)]

    print()
    print(f"  {'':<26}{'correct (TEME/TEME)':>22}{'SDARC (ECEF vs TEME)':>24}")
    for lbl, f in [("minimum range (km)", np.min), ("median range (km)", np.median),
                   ("maximum range (km)", np.max)]:
        print(f"  {lbl:<26}{f(fin_c):>22,.1f}{f(fin_w):>24,.1f}")
    err = np.abs(fin_c - fin_w)
    print(f"  {'induced error (km)':<26}{'':>22}{np.median(err):>24,.1f}")
    print()
    print(f"  Objects within 1,000 km of the site:")
    print(f"    correct frame handling  : {(fin_c < 1000).sum():>10,}")
    print(f"    SDARC's frame mismatch  : {(fin_w < 1000).sum():>10,}")

    # ------------------------------------------------- the frame guard
    print(f"\n[6] FRAME GUARD")
    print(RULE)
    try:
        ranges_to(result, site_ecef, Frame.ECEF)
        print("  ERROR: guard did not fire")
    except frames.FrameMismatchError as exc:
        print(f"  FrameMismatchError raised as designed:")
        print(f"    {str(exc)[:150]}")

    # ------------------------------------------------------ provenance
    print(f"\n[7] PROVENANCE — a single object, fully traced")
    print(RULE)
    iss = prop.state_of(25544, LAUNCH)
    if iss is not None:
        print(f"  NORAD 25544 (ISS)")
        print(f"    position (km)  : ({iss.position_km[0]:10.3f}, "
              f"{iss.position_km[1]:10.3f}, {iss.position_km[2]:10.3f})")
        print(f"    speed (km/s)   : {iss.speed_km_s:.4f}")
        print(f"    altitude (km)  : {iss.radius_km - 6378.137:.1f}")
        print(f"    frame          : {iss.frame.value}")
        for part in iss.provenance.describe().split(" notes="):
            print(f"    {part}")
    else:
        print("  NORAD 25544 not present or state rejected at this epoch.")

    print(f"\n{SEP}")
    print("Phase 1 foundation: states are correct, framed, and traceable.")
    print("Conjunction geometry and TCA refinement are Phase 4 scope.")
    print(SEP)


if __name__ == "__main__":
    main()
