"""
NOACK Phase 1 audit — A2/A3/A4: temporal sampling, TLE staleness, catalogue duplication.

A2  Is a 10 s sampling step adequate for a 1 km detection threshold?
      src/core/collision_detector.py:32   step_size = 10.0
      src/core/collision_detector.py:7    threshold_km = 1.0

A3  How far is each TLE propagated from its own epoch at SDARC's default
    launch timestamp (the earliest epoch in the catalogue)?
      src/core/timestamp_selector.py:10   epoch_end = epoch_start + 7 days

A4  How many physically distinct objects does the catalogue contain, versus
    how many records CollisionDetector.load_tle_data() treats as satellites?
      src/core/collision_detector.py:16-24  one Satrec per LINE PAIR, no dedup

Run:  python audit_sampling_and_data.py
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

TLE_PATH = r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt"
STEP_S = 10.0          # collision_detector.py:32
THRESHOLD_KM = 1.0     # collision_detector.py:7
LAUNCH_EPOCH = datetime(2025, 1, 16, 21, 19, 17, tzinfo=timezone.utc)

SEP = "=" * 74
RULE = "-" * 74


def parse_epoch(line1):
    """TLE epoch field (cols 19-32, YYDDD.DDDDDDDD) -> UTC datetime."""
    raw = float(line1[18:32])
    yy = int(raw // 1000)
    year = 2000 + yy if yy < 57 else 1900 + yy
    doy = raw % 1000
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1)


def audit_a2():
    print(SEP)
    print("AUDIT A2 — TEMPORAL SAMPLING ADEQUACY")
    print(SEP)
    print(f"  Sampling step          : {STEP_S:.0f} s   (collision_detector.py:32)")
    print(f"  Detection threshold    : {THRESHOLD_KM:.1f} km (collision_detector.py:7)")
    print()
    print(f"{'regime':>14} {'v_rel km/s':>12} {'travel/step km':>16} "
          f"{'window s':>11} {'duty cycle':>12} {'miss rate':>11}")
    print(RULE)
    # Representative closing speeds. Head-on LEO conjunctions approach ~15 km/s;
    # a single object crossing a fixed corridor moves at its own orbital speed.
    for label, v in [("LEO orbital", 7.6), ("LEO crossing", 10.7),
                     ("LEO head-on", 15.2), ("MEO orbital", 4.8),
                     ("GEO orbital", 3.1)]:
        travel = v * STEP_S
        window = 2.0 * THRESHOLD_KM / v      # time inside the detection sphere
        duty = window / STEP_S               # P(a sample lands inside it)
        print(f"{label:>14} {v:>12.1f} {travel:>16,.0f} {window:>11.3f} "
              f"{duty * 100:>11.2f}% {(1 - duty) * 100:>10.2f}%")
    print()
    print("  A conjunction is only detected if a sample instant happens to fall")
    print("  inside the 1 km sphere. At 10 s steps the sphere is sampled with a")
    print("  duty cycle of ~1-3%, so ~97-99% of true close approaches are missed.")
    print()
    print("  Required step for reliable detection (>=2 samples inside sphere):")
    for label, v in [("LEO orbital", 7.6), ("LEO head-on", 15.2)]:
        print(f"    {label:<14}: {2.0 * THRESHOLD_KM / v / 2.0:.4f} s "
              f"({STEP_S / (2.0 * THRESHOLD_KM / v / 2.0):,.0f}x finer than current)")
    print()


def audit_a3_a4():
    with open(TLE_PATH, "r") as fh:
        lines = [ln.rstrip("\n") for ln in fh]

    epochs, norads, per_object = [], [], defaultdict(list)
    for i in range(0, len(lines) - 1, 2):
        l1 = lines[i]
        if not l1.startswith("1 "):
            continue
        try:
            ep = parse_epoch(l1)
        except Exception:
            continue
        nid = l1[2:7].strip()
        epochs.append(ep)
        norads.append(nid)
        per_object[nid].append(ep)

    epochs = np.array(epochs)
    ages_days = np.array([(LAUNCH_EPOCH - e).total_seconds() / 86400.0 for e in epochs])

    print(SEP)
    print("AUDIT A3 — TLE EPOCH STALENESS AT SDARC'S DEFAULT LAUNCH TIME")
    print(SEP)
    print(f"  Default launch timestamp : {LAUNCH_EPOCH:%Y-%m-%d %H:%M:%S} UTC")
    print(f"    (timestamp_selector.py picks the EARLIEST epoch in the catalogue)")
    print(f"  Catalogue epoch range    : {epochs.min():%Y-%m-%d} .. {epochs.max():%Y-%m-%d}")
    print(f"  Epoch span               : {(epochs.max() - epochs.min()).days} days")
    print()
    print("  Propagation age at launch time (negative = TLE epoch is in the FUTURE,")
    print("  i.e. SGP4 is run BACKWARDS from epoch):")
    print(f"    median : {np.median(ages_days):8.2f} days")
    print(f"    mean   : {ages_days.mean():8.2f} days")
    print(f"    min    : {ages_days.min():8.2f} days")
    print(f"    max    : {ages_days.max():8.2f} days")
    print()
    beyond = {
        "within +/- 3 days  (nominal SGP4 validity)": (np.abs(ages_days) <= 3).mean(),
        "beyond +/- 7 days  (SDARC's own claimed window)": (np.abs(ages_days) > 7).mean(),
        "beyond +/- 14 days": (np.abs(ages_days) > 14).mean(),
        "beyond +/- 30 days": (np.abs(ages_days) > 30).mean(),
    }
    for k, v in beyond.items():
        print(f"    {k:<48}: {v * 100:6.2f}%")
    print()
    print("  SGP4 along-track error grows roughly 1-3 km/day for LEO objects.")
    med = abs(np.median(ages_days))
    print(f"  At the median age of {med:.0f} days that is ~{med * 1:.0f}-{med * 3:.0f} km")
    print(f"  of position error, versus a {THRESHOLD_KM:.0f} km detection threshold.")
    print()

    counts = Counter(norads)
    n_records, n_unique = len(norads), len(counts)
    print(SEP)
    print("AUDIT A4 — CATALOGUE DUPLICATION")
    print(SEP)
    print(f"  TLE records in file                 : {n_records:,}")
    print(f"  Unique NORAD IDs                    : {n_unique:,}")
    print(f"  Records per object (mean)           : {n_records / n_unique:.2f}")
    print(f"  Phantom objects introduced          : {n_records - n_unique:,} "
          f"({(n_records - n_unique) / n_records * 100:.1f}% of the 'debris field')")
    print()
    print("  CollisionDetector.load_tle_data() builds one Satrec per line pair with")
    print("  no de-duplication, so each physical object is screened multiple times")
    print("  at inconsistent epochs and counted as multiple independent hazards.")
    print()
    dist = Counter(counts.values())
    print(f"  {'records/object':>16} {'objects':>10}")
    for k in sorted(dist):
        print(f"  {k:>16} {dist[k]:>10,}")
    print()

    spreads = [ (max(v) - min(v)).total_seconds() / 86400.0
                for v in per_object.values() if len(v) > 1 ]
    if spreads:
        spreads = np.array(spreads)
        print(f"  For the {len(spreads):,} objects with >1 record, spread between")
        print(f"  their own earliest and latest epoch:")
        print(f"    median {np.median(spreads):.1f} d | mean {spreads.mean():.1f} d "
              f"| max {spreads.max():.1f} d")
    print()

    print(SEP)
    print("AUDIT A2/A3/A4 — COMBINED COST")
    print(SEP)
    steps_leo = 10   # observed for the LEO-500/Electron baseline run
    print(f"  Screening work per run  : {steps_leo} steps x {n_records:,} records")
    print(f"                          = {steps_leo * n_records:,} SGP4 evaluations")
    print(f"  Useful fraction of that work after de-duplication: "
          f"{n_unique / n_records * 100:.0f}%")
    print(SEP)


if __name__ == "__main__":
    audit_a2()
    audit_a3_a4()
