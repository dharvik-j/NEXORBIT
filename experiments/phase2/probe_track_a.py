"""
PHASE 2 / feasibility probe — can this catalogue support a real ML target?

METHOD (TLE-to-TLE consistency residual)
    For an object with successive TLEs at epochs t0 < t1:
        propagate the t0 element set forward to t1
        evaluate the t1 element set at its own epoch t1
        residual = |r_propagated(t1) - r_fresh(t1)|

    The t1 element set is fitted to observations near t1, so it is the best
    available estimate of the true state there. The residual therefore measures
    how far a propagated element set has drifted from a freshly-fitted one.

HONEST FRAMING — this is NOT ground truth.
    Both element sets carry their own fit error. The residual is a measure of
    TLE-to-TLE *consistency*, not of true position error against a precise
    ephemeris (which this repository does not contain). It bounds the true
    error only loosely and must never be called covariance.

WHY IT IS NOT CIRCULAR
    There is no closed-form expression for TLE error growth. The features are
    drawn ONLY from the earlier element set plus the propagation interval; the
    target is computed from a later element set never shown to the model.

Run:  python probe_track_a.py
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday

from noack.data.tle import load
from noack.orbital.timescales import julian_date

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEP = "=" * 76
RULE = "-" * 76


def main():
    print(SEP)
    print("PHASE 2 — TRACK A FEASIBILITY PROBE")
    print(SEP)

    records, report = load(SDARC_TLE)
    print(f"\nrecords parsed        : {len(records):,}")
    print(f"distinct objects      : {len({r.norad_id for r in records}):,}")

    by_obj = defaultdict(list)
    for r in records:
        by_obj[r.norad_id].append(r)

    multi = {k: sorted(v, key=lambda r: r.epoch) for k, v in by_obj.items() if len(v) > 1}
    n_pairs = sum(len(v) - 1 for v in multi.values())
    print(f"objects with >1 record: {len(multi):,}")
    print(f"consecutive TLE pairs : {n_pairs:,}   <- candidate sample count")

    print(f"\n{RULE}\nbuilding residuals (this is the target signal)\n{RULE}")

    dt_days, resid_km, alt_km, ecc, inc, bstar, ndot = [], [], [], [], [], [], []
    n_fail = 0
    for norad, recs in multi.items():
        for a, b in zip(recs[:-1], recs[1:]):
            dt = (b.epoch - a.epoch).total_seconds() / 86400.0
            if dt <= 0:
                continue
            try:
                sa = Satrec.twoline2rv(a.line1, a.line2)
                sb = Satrec.twoline2rv(b.line1, b.line2)
            except Exception:
                n_fail += 1
                continue
            jd, fr = julian_date(b.epoch)
            ea, ra, _ = sa.sgp4(jd, fr)      # old elements propagated forward
            eb, rb, _ = sb.sgp4(jd, fr)      # fresh elements at their own epoch
            if ea != 0 or eb != 0:
                n_fail += 1
                continue
            ra, rb = np.array(ra), np.array(rb)
            r_mag = np.linalg.norm(rb)
            if not (6500.0 < r_mag < 1e5):
                n_fail += 1
                continue
            dt_days.append(dt)
            resid_km.append(float(np.linalg.norm(ra - rb)))
            alt_km.append(float(r_mag - 6378.137))
            ecc.append(sa.ecco)
            inc.append(np.degrees(sa.inclo))
            bstar.append(sa.bstar)
            ndot.append(sa.ndot)

    dt_days = np.array(dt_days); resid_km = np.array(resid_km)
    alt_km = np.array(alt_km); ecc = np.array(ecc)
    inc = np.array(inc); bstar = np.array(bstar)

    print(f"usable samples        : {len(resid_km):,}")
    print(f"rejected              : {n_fail:,}")

    print(f"\n{RULE}\nTARGET DISTRIBUTION — residual (km)\n{RULE}")
    for q in [1, 5, 25, 50, 75, 95, 99]:
        print(f"  p{q:<3}: {np.percentile(resid_km, q):12,.3f}")
    print(f"  mean : {resid_km.mean():12,.3f}")
    print(f"  max  : {resid_km.max():12,.3f}")
    print(f"  zeros/near-zero (<1e-6 km): {(resid_km < 1e-6).sum():,}")

    print(f"\n{RULE}\nPROPAGATION INTERVAL (days)\n{RULE}")
    for q in [1, 25, 50, 75, 99]:
        print(f"  p{q:<3}: {np.percentile(dt_days, q):10.3f}")
    print(f"  max  : {dt_days.max():10.3f}")

    print(f"\n{RULE}\nDOES IT BEHAVE PHYSICALLY?\n{RULE}")
    print("  residual vs propagation interval, binned:")
    print(f"  {'Δt band (d)':>14} {'n':>8} {'median resid (km)':>20}")
    edges = [0, 0.25, 0.5, 1, 2, 3, 5, 10, 100]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dt_days >= lo) & (dt_days < hi)
        if m.sum() > 20:
            print(f"  {f'{lo}-{hi}':>14} {int(m.sum()):>8,} "
                  f"{np.median(resid_km[m]):>20,.3f}")

    lo_alt = alt_km < 600
    hi_alt = alt_km > 1200
    print(f"\n  residual by altitude (drag regime), Δt in [0.5, 1.5] d:")
    w = (dt_days > 0.5) & (dt_days < 1.5)
    for lbl, m in [("< 600 km", lo_alt & w), ("600-1200 km", ~lo_alt & ~hi_alt & w),
                   ("> 1200 km", hi_alt & w)]:
        if m.sum() > 20:
            print(f"    {lbl:<14} n={int(m.sum()):>6,}  "
                  f"median {np.median(resid_km[m]):>9,.3f} km")

    print(f"\n  correlation of log10(residual) with candidate features:")
    y = np.log10(np.clip(resid_km, 1e-6, None))
    feats = {"log10(Δt)": np.log10(np.clip(dt_days, 1e-6, None)),
             "altitude": alt_km, "eccentricity": ecc,
             "inclination": inc, "|B*|": np.abs(bstar)}
    for k, v in feats.items():
        ok = np.isfinite(v) & np.isfinite(y)
        print(f"    {k:<16}: r = {np.corrcoef(v[ok], y[ok])[0, 1]:+.3f}")

    print(f"\n{SEP}\nVERDICT\n{SEP}")
    usable = len(resid_km)
    spread = np.percentile(resid_km, 95) / max(np.percentile(resid_km, 5), 1e-9)
    print(f"  samples                 : {usable:,}")
    print(f"  target dynamic range    : {spread:,.0f}x (p95/p5)")
    print(f"  FEASIBLE" if usable > 5000 and spread > 10 else "  NOT FEASIBLE")
    print(SEP)


if __name__ == "__main__":
    main()
