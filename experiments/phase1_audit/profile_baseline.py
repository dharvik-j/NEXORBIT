"""
NOACK Phase 1 / Step 13 — performance profiling of the reference pipeline.

Measure before proposing acceleration. This script profiles the real hot paths
in SDARC's screening loop and extrapolates to the catalogue scale Phase 4 needs,
so that C++/native candidates are chosen from evidence rather than instinct.

Run:  python profile_baseline.py
"""
import cProfile
import io
import pstats
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sgp4.api import SatrecArray, Satrec, jday

SDARC = Path(r"C:\Users\Saimaithreya\gdg\sdarc")
TLE_PATH = SDARC / "data" / "tle_data.txt"
LAUNCH = datetime(2025, 1, 16, 21, 19, 17, tzinfo=timezone.utc)

SEP = "=" * 78
RULE = "-" * 78


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t0


def load_lines():
    return TLE_PATH.read_text().splitlines()


def build_satrecs(lines, limit=None):
    sats = []
    for i in range(0, len(lines) - 1, 2):
        l1, l2 = lines[i], lines[i + 1]
        if not (l1.startswith("1 ") and l2.startswith("2 ")):
            continue
        try:
            sats.append(Satrec.twoline2rv(l1, l2))
        except Exception:
            continue
        if limit and len(sats) >= limit:
            break
    return sats


def main():
    print(SEP)
    print("NOACK PHASE 1 / STEP 13 — PERFORMANCE PROFILE")
    print(SEP)

    # NOTE: tracemalloc is deliberately NOT running during the timing sections.
    # It instruments every allocation and inflated an earlier scalar-SGP4
    # measurement by ~16x. Memory is measured separately in section [7].

    # ---------------------------------------------------------------- I/O
    lines, t_read = timed(load_lines)
    n_rec = sum(1 for i in range(0, len(lines) - 1, 2) if lines[i].startswith("1 "))
    size_mb = TLE_PATH.stat().st_size / 1e6
    print(f"\n[1] CATALOGUE I/O")
    print(RULE)
    print(f"  file size                 : {size_mb:>10.2f} MB")
    print(f"  lines                     : {len(lines):>10,}")
    print(f"  TLE records               : {n_rec:>10,}")
    print(f"  read time                 : {t_read * 1000:>10.1f} ms")
    print(f"  throughput                : {size_mb / t_read:>10.1f} MB/s")

    # ------------------------------------------------------- TLE parsing
    sats, t_parse = timed(build_satrecs, lines)
    print(f"\n[2] TLE PARSING  (Satrec.twoline2rv)")
    print(RULE)
    print(f"  Satrec objects built      : {len(sats):>10,}")
    print(f"  parse time                : {t_parse:>10.2f} s")
    print(f"  rate                      : {len(sats) / t_parse:>10,.0f} TLE/s")
    print(f"  per record                : {t_parse / len(sats) * 1e6:>10.1f} us")
    print("  NOTE: SDARC re-parses the whole catalogue on EVERY detect_collisions()")
    print("        call (collision_detector.py:28 -> load_tle_data()).")

    jd, fr = jday(LAUNCH.year, LAUNCH.month, LAUNCH.day,
                  LAUNCH.hour, LAUNCH.minute, LAUNCH.second)

    # ------------------------------------------- SGP4: scalar (SDARC path)
    sample = sats
    for s in sample[:200]:                      # warm caches
        s.sgp4(jd, fr)
    t0 = time.perf_counter()
    for s in sample:
        s.sgp4(jd, fr)
    t_scalar = time.perf_counter() - t0
    rate_scalar = len(sample) / t_scalar

    # ---------------------------------------- SGP4: vectorised (SatrecArray)
    arr = SatrecArray(sats)
    jds = np.array([jd]); frs = np.array([fr])
    _, t_warm = timed(arr.sgp4, jds, frs)
    t0 = time.perf_counter()
    e_v, r_v, v_v = arr.sgp4(jds, frs)
    t_vec = time.perf_counter() - t0
    rate_vec = len(sats) / t_vec

    print(f"\n[3] SGP4 PROPAGATION THROUGHPUT  (single core)")
    print(RULE)
    print(f"  scalar .sgp4() loop  [SDARC's path]")
    print(f"    n                       : {len(sample):>10,}")
    print(f"    time                    : {t_scalar:>10.3f} s")
    print(f"    rate                    : {rate_scalar:>10,.0f} prop/s")
    print(f"    per propagation         : {t_scalar / len(sample) * 1e6:>10.2f} us")
    print(f"  vectorised SatrecArray.sgp4()  [available, unused by SDARC]")
    print(f"    n                       : {len(sats):>10,}")
    print(f"    time                    : {t_vec:>10.3f} s")
    print(f"    rate                    : {rate_vec:>10,.0f} prop/s")
    print(f"    speed-up                : {rate_vec / rate_scalar:>10.1f}x")

    # ------------------------------------------------ screening cost model
    print(f"\n[4] SCREENING COST — SDARC AS WRITTEN")
    print(RULE)
    steps = 10                      # observed: t_climb 90.96 s / 10 s step
    total = steps * len(sats)
    print(f"  time steps (LEO-500 run)  : {steps:>10,}")
    print(f"  records screened per step : {len(sats):>10,}")
    print(f"  SGP4 evaluations per run  : {total:>10,}")
    print(f"  measured cost @ scalar    : {total / rate_scalar:>10.1f} s")
    print(f"  + catalogue re-parse      : {t_parse:>10.1f} s")
    print(f"  = per screening call      : {total / rate_scalar + t_parse:>10.1f} s")
    print(f"  DDQL calls detect_collisions() once per step, 100 steps x 50 episodes")
    print(f"    => {100 * 50:,} screening calls "
          f"= {(total / rate_scalar + t_parse) * 5000 / 3600:,.0f} hours "
          f"if the optimizer ran at all.")

    # ------------------------------------- Phase 4 scale: all-on-all pairs
    print(f"\n[5] PHASE 4 SCALE — ALL-ON-ALL CONJUNCTION SCREENING")
    print(RULE)
    n_obj = 24_907                  # distinct objects in this catalogue
    pairs = n_obj * (n_obj - 1) // 2
    print(f"  distinct objects          : {n_obj:>14,}")
    print(f"  unique pairs              : {pairs:>14,}")
    for label, dt in [("1 s step, 1 day", 86_400), ("10 s step, 1 day", 8_640),
                      ("60 s step, 1 day", 1_440)]:
        evals = n_obj * dt
        print(f"  {label:<22}: {evals:>14,} propagations "
              f"= {evals / rate_vec:>8,.1f} s vectorised")
    print(f"  Naive pair distance checks (1 epoch): {pairs:,}")
    print(f"    -> O(N^2) is the binding constraint, NOT propagation.")
    print(f"    -> Phase 4 must pre-filter (apogee/perigee, orbit-path, time).")

    # ------------------------------- where does the inner loop actually go?
    print(f"\n[6] INNER-LOOP DECOMPOSITION  (uninstrumented A/B, {len(sats):,} objects)")
    print(RULE)
    rocket = np.array([-4.929e6, 1.839e5, -4.032e6])

    t0 = time.perf_counter()
    for s in sats:
        s.sgp4(jd, fr)
    t_a = time.perf_counter() - t0

    t0 = time.perf_counter()
    for s in sats:
        e, r, _v = s.sgp4(jd, fr)
        if e != 0:
            continue
        _d = np.linalg.norm(rocket - np.array(r) * 1000.0) / 1000.0
    t_b = time.perf_counter() - t0

    # Vectorised equivalent: propagate all, then one array distance computation.
    t0 = time.perf_counter()
    e_all, r_all, _ = arr.sgp4(jds, frs)
    pos = r_all[:, 0, :] * 1000.0
    _dist = np.linalg.norm(pos - rocket, axis=1) / 1000.0
    _hits = np.flatnonzero((e_all[:, 0] == 0) & (_dist < 1.0))
    t_c = time.perf_counter() - t0

    print(f"  (a) SGP4 only, scalar loop        : {t_a:>8.3f} s")
    print(f"  (b) SGP4 + per-object np.linalg   : {t_b:>8.3f} s")
    print(f"      distance overhead  (b - a)    : {t_b - t_a:>8.3f} s "
          f"({(t_b - t_a) / t_b * 100:.0f}% of the loop)")
    print(f"  (c) fully vectorised equivalent   : {t_c:>8.3f} s")
    print(f"      speed-up (b / c)              : {t_b / t_c:>8.1f}x")
    print()
    print("  FINDING: the physics is NOT the bottleneck. Per-object numpy calls")
    print("  in a Python loop cost more than SGP4 itself. Vectorising the")
    print("  distance computation is the single largest free win.")

    # ---------------------------------------------------------------- memory
    tracemalloc.start()
    sats2 = build_satrecs(lines)
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"\n[7] MEMORY  (measured separately; tracemalloc distorts timing)")
    print(RULE)
    print(f"  peak python heap          : {peak / 1e6:>10.1f} MB "
          f"for {len(sats2):,} Satrec objects")
    print(f"  per object                : {peak / len(sats2):>10.0f} bytes")
    print(f"  extrapolated to 100k obj  : {peak / len(sats2) * 100_000 / 1e6:>10.0f} MB")

    print(f"\n[8] ACCELERATION CANDIDATES — RANKED BY MEASURED EVIDENCE")
    print(RULE)
    print(f"  1. Pair pre-filtering       O(N^2) = {pairs:,} pairs at Phase 4 scale.")
    print(f"                              ALGORITHMIC. Fix before any language change.")
    print(f"  2. Vectorise the distance   {t_b / t_c:.0f}x measured, pure Python/numpy.")
    print(f"     computation + SGP4       Free.")
    print(f"  3. Cache the catalogue      {t_parse:.2f} s re-parsed on every call.")
    print(f"  4. TCA refinement           needs ~0.13 s steps; first genuine")
    print(f"                              native/C++ candidate.")
    print(f"  5. Monte-Carlo covariance   embarrassingly parallel; native or GPU.")
    print()
    print(f"  Scalar SGP4 already runs at {rate_scalar:,.0f} prop/s and vectorised at")
    print(f"  {rate_vec:,.0f} prop/s. Propagation is NOT the constraint at this scale.")
    print(f"  CONCLUSION: C++ is NOT justified by Phase 1 evidence. Items 1-3 are")
    print(f"  free in Python and dominate the cost.")
    print(SEP)


if __name__ == "__main__":
    main()
