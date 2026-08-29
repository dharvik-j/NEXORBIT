"""PHASE 2 / TRACK B — orbital anomaly detection.

Ladder (brief §11):  physics rule -> statistical threshold -> Isolation Forest

Run:  python run_track_b.py
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np

from noack.data.tle import load
from noack.ml import anomaly as an
from noack.ml.registry import ExperimentRecord, experiment_id

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEED = 20260829
SEP = "=" * 78
RULE = "-" * 78

# Objects whose manoeuvring behaviour is publicly known — used as a spot-check,
# not as a training signal or an accuracy claim.
KNOWN = {25544: "ISS (ZARYA) — reboosts regularly",
         20580: "Hubble — no propulsion, drag decay only",
         48274: "Tianhe core module — station-keeping"}


def header(t: str) -> None:
    print(f"\n{SEP}\n{t}\n{SEP}")


def main() -> None:
    header("PHASE 2 / TRACK B — ORBITAL ANOMALY DETECTION")

    records, _ = load(SDARC_TLE)
    t0 = time.perf_counter()
    deltas = an.build_deltas(records)
    t_build = time.perf_counter() - t0
    X = an.delta_matrix(deltas)

    print(f"\nelement-change samples : {len(deltas):,}")
    print(f"distinct objects       : {len({d.norad_id for d in deltas}):,}")
    print(f"build time             : {t_build:.1f} s")
    print(f"feature matrix         : {X.shape}")

    regimes = Counter(d.regime for d in deltas)
    print("\nregime distribution:")
    for r, c in regimes.most_common():
        print(f"  {r:<10}: {c:>8,}  ({c / len(deltas):5.1%})")

    # ------------------------------------------------ detector 1: physics
    header("DETECTOR 1 — PHYSICS RULE (baseline)")
    print("\n  Rule: drag can only REMOVE energy, so a rise in semi-major axis")
    print("  beyond fit noise cannot be drag.")
    flags = an.physics_flags(deltas)
    d_sma = np.array([d.d_sma_km for d in deltas])
    print(f"\n  Δa distribution (km):")
    for q in [1, 5, 25, 50, 75, 95, 99]:
        print(f"    p{q:<3}: {np.percentile(d_sma, q):+10.4f}")
    print(f"\n  flagged (Δa > {an.DEFAULT_SMA_RISE_KM} km): "
          f"{flags.sum():,}  ({flags.mean():.2%} of samples)")
    print(f"  distinct objects flagged      : "
          f"{len({d.norad_id for d, f in zip(deltas, flags) if f}):,}")

    print("\n  sensitivity to the threshold:")
    print(f"    {'threshold (km)':>16} {'flagged':>10} {'rate':>9} {'objects':>10}")
    for thr in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
        f = an.physics_flags(deltas, thr)
        objs = len({d.norad_id for d, x in zip(deltas, f) if x})
        print(f"    {thr:>16.2f} {f.sum():>10,} {f.mean():>8.2%} {objs:>10,}")

    # -------------------------------------------- detector 2: statistical
    header("DETECTOR 2 — ROBUST Z-SCORE ON Δa RATE (per regime)")
    z = an.statistical_scores(deltas)
    print(f"\n  |z| > 3  : {(np.abs(z) > 3).sum():,}  ({(np.abs(z) > 3).mean():.2%})")
    print(f"  |z| > 5  : {(np.abs(z) > 5).sum():,}  ({(np.abs(z) > 5).mean():.2%})")
    stat_agree = an.ranking_agreement(z, flags)
    print(f"\n  agreement with the physics rule:")
    print(f"    base rate       : {stat_agree['base_rate']:.2%}")
    for k in (50, 100, 500, 1000):
        print(f"    precision@{k:<5}: {stat_agree[f'precision@{k}']:.2%}   "
              f"lift {stat_agree[f'lift@{k}']:.1f}x")

    # ------------------------------------------ detector 3: isolation forest
    header("DETECTOR 3 — ISOLATION FOREST (learned, unsupervised)")
    t0 = time.perf_counter()
    det = an.IsolationDetector(contamination=0.02, seed=SEED).fit(X)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    scores = det.score(X)
    t_inf = time.perf_counter() - t0
    print(f"\n  fit time       : {t_fit:.2f} s")
    print(f"  inference time : {t_inf:.2f} s for {len(X):,} samples")

    iso_agree = an.ranking_agreement(scores, flags)
    print(f"\n  agreement with the physics rule:")
    print(f"    base rate       : {iso_agree['base_rate']:.2%}")
    for k in (50, 100, 500, 1000):
        print(f"    precision@{k:<5}: {iso_agree[f'precision@{k}']:.2%}   "
              f"lift {iso_agree[f'lift@{k}']:.1f}x")

    # ------------------------------------------------------- comparison
    header("DOES THE LEARNED DETECTOR BEAT THE PHYSICS RULE? (brief §11, §31)")
    print(f"\n  {'detector':<28} {'P@100':>9} {'P@1000':>9} {'lift@100':>10}")
    print("  " + RULE[:60])
    print(f"  {'robust z-score (Δa rate)':<28} "
          f"{stat_agree['precision@100']:>8.1%} {stat_agree['precision@1000']:>9.1%} "
          f"{stat_agree['lift@100']:>9.1f}x")
    print(f"  {'isolation forest':<28} "
          f"{iso_agree['precision@100']:>8.1%} {iso_agree['precision@1000']:>9.1%} "
          f"{iso_agree['lift@100']:>9.1f}x")

    print("\n  NOTE: the physics rule IS the reference label here, so a detector")
    print("  scoring 100% would merely have rediscovered it. The question is")
    print("  whether the learned detector finds a DIFFERENT, additional signal.")

    top_iso = set(np.argsort(scores)[::-1][:500].tolist())
    top_z = set(np.argsort(z)[::-1][:500].tolist())
    phys_idx = set(np.flatnonzero(flags).tolist())
    print(f"\n  top-500 overlap, isolation vs z-score : "
          f"{len(top_iso & top_z)}/500")
    print(f"  isolation top-500 NOT flagged by physics: "
          f"{len(top_iso - phys_idx)}/500")
    print(f"  z-score  top-500 NOT flagged by physics: "
          f"{len(top_z - phys_idx)}/500")

    # ------------------------------------------------------- spot checks
    header("SPOT CHECK — publicly known behaviour")
    print("\n  Not ground truth. A sanity check that the ranking is not noise.\n")
    by_obj: dict[int, list[int]] = {}
    for i, d in enumerate(deltas):
        by_obj.setdefault(d.norad_id, []).append(i)

    pct = {i: p for i, p in zip(np.argsort(scores)[::-1],
                                np.linspace(100, 0, len(scores)))}
    for norad, desc in KNOWN.items():
        idx = by_obj.get(norad)
        if not idx:
            print(f"  {norad:>6}  {desc:<42} — not in catalogue")
            continue
        best = max(idx, key=lambda i: scores[i])
        d = deltas[best]
        print(f"  {norad:>6}  {desc}")
        print(f"          n={len(idx)}  max Δa = {d.d_sma_km:+8.4f} km over "
              f"{d.dt_days:.2f} d  |  isolation percentile "
              f"{pct[best]:5.1f}  |  physics-flagged: {flags[best]}")

    # ------------------------------------------------------- top findings
    header("HIGHEST-SCORING ELEMENT CHANGES (isolation forest)")
    print(f"\n  {'NORAD':>7} {'regime':<9} {'Δa (km)':>12} {'Δi (deg)':>10} "
          f"{'Δt (d)':>8} {'perigee':>10}")
    print("  " + RULE[:62])
    for i in np.argsort(scores)[::-1][:12]:
        d = deltas[i]
        print(f"  {d.norad_id:>7} {d.regime:<9} {d.d_sma_km:>+12.3f} "
              f"{d.d_inc_deg:>+10.4f} {d.dt_days:>8.2f} {d.perigee_alt_km:>10.1f}")

    print("\n  These are element changes drag cannot explain. Whether each is a")
    print("  manoeuvre, a fit error, or a catalogue mismatch is NOT determinable")
    print("  from two-line data alone.")

    ExperimentRecord(
        experiment_id=experiment_id("track_b", "isolation_forest", "unsupervised", SEED),
        task="track_b_anomaly_detection", model_type="isolation_forest",
        dataset_version="ds1-deltas", feature_version="fv1-deltas",
        split_kind="unsupervised_full", seed=SEED,
        hyperparameters={"n_estimators": 300, "contamination": 0.02},
        metrics={"isolation": iso_agree, "statistical": stat_agree,
                 "physics_flag_rate": float(flags.mean()),
                 "n_samples": len(deltas)},
        n_train=len(X), n_test=len(X),
        train_seconds=t_fit, inference_seconds=t_inf,
        notes=("Weak label is physics-derived (Δa rise), not ground truth. "
               "Precision@k measures agreement, not accuracy."),
    ).save()

    header("TRACK B COMPLETE")


if __name__ == "__main__":
    main()
