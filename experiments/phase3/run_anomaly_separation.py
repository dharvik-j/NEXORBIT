"""PHASE 3 / STEP 6 - separating data-quality anomalies from physical ones.

Phase 2 flagged 2.09% of element changes as "drag cannot explain this" using a
one-sided rule on the semi-major axis. That rule ignores the object's OWN
reported decay rate, so it cannot tell a manoeuvre from an object that is simply
decaying quickly.

Run:  python run_anomaly_separation.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from noack.data.tle import load
from noack.ml import anomaly as an

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEP = "=" * 78


def main() -> None:
    print(SEP); print("PHASE 3 / STEP 6 - ANOMALY vs DATA QUALITY"); print(SEP)

    records, _ = load(SDARC_TLE)
    deltas = an.build_deltas(records)
    flags = an.physics_flags(deltas)
    cls = an.classify(deltas)
    n = len(cls)

    print(f"\n  element changes analysed : {n:,}")
    print(f"  Phase 2 physics-rule flags: {flags.sum():,}  ({flags.mean():.2%})")

    summary = an.classification_summary(cls)
    print(f"\n{SEP}\nPHASE 3 CLASSIFICATION\n{SEP}\n")
    print(f"  {'label':<22} {'n':>8} {'share':>9}")
    for k, v in sorted(summary.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<22} {v:>8,} {v / n:>9.2%}")

    man = summary.get("possible_manoeuvre", 0)
    print(f"\n  Phase 2 flagged {flags.sum():,}; accounting for each object's own")
    print(f"  decay rate leaves {man:,} unexplained rises.")
    print(f"  The Phase 2 rule over-flagged by {flags.sum() / max(man, 1):.1f}x -")
    print(f"  roughly half its detections were objects decaying as their own")
    print(f"  elements said they would.")

    # ------------------------------------------------ what changed classification
    labels = np.array([c.label for c in cls])
    print(f"\n{SEP}\nCROSS-TABULATION vs THE PHASE 2 RULE\n{SEP}\n")
    print(f"  {'label':<22} {'flagged by P2':>14} {'not flagged':>13}")
    for lab in sorted(set(labels)):
        m = labels == lab
        print(f"  {lab:<22} {int((m & flags).sum()):>14,} "
              f"{int((m & ~flags).sum()):>13,}")

    print(f"\n  'nominal AND flagged by P2' is the over-flagging: element rises")
    print(f"  that the object's own ndot already predicted.")

    # --------------------------------------------------------------- examples
    print(f"\n{SEP}\nEXAMPLES\n{SEP}")
    for lab in ("possible_manoeuvre", "implausible_fit", "decay_regime"):
        sel = [c for c in cls if c.label == lab]
        if not sel:
            continue
        sel.sort(key=lambda c: -abs(c.unexplained_km))
        print(f"\n  {lab}  (n={len(sel):,}, largest unexplained change)")
        print(f"  {'NORAD':>7} {'regime':<9} {'label':<20} {'d_sma':>10} "
              f"{'expected':>10} {'unexpl':>10} {'perigee':>9}")
        for c in sel[:5]:
            print("  " + c.line())

    # ---------------------------------------------------------- regime split
    print(f"\n{SEP}\nWHERE THE UNEXPLAINED RISES LIVE\n{SEP}\n")
    regimes = np.array([c.regime for c in cls])
    print(f"  {'regime':<10} {'total':>8} {'possible_manoeuvre':>20} {'rate':>8}")
    for r in sorted(set(regimes)):
        m = regimes == r
        k = int(((labels == "possible_manoeuvre") & m).sum())
        print(f"  {r:<10} {int(m.sum()):>8,} {k:>20,} {k / max(int(m.sum()), 1):>8.2%}")
    print(f"\n  GEO station-keeps constantly, so a high rate there is expected")
    print(f"  and is consistent with Phase 2 limitation L-3 (manoeuvres")
    print(f"  contaminate the residual target, and GEO had the worst MAE).")

    print(f"\n{SEP}")
    print("  STILL NOT GROUND TRUTH. 'possible_manoeuvre' means the change")
    print("  exceeds what the element set's own decay rate explains. Confirming")
    print("  it needs operator ephemerides this repository does not have.")
    print(SEP)


if __name__ == "__main__":
    main()
