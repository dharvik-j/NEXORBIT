"""PHASE 3 / STEP 3 — uncertainty calibration by split conformal prediction.

Phase 2 measured 85.4% coverage against a nominal 90%. This fixes it by earning
the coverage rather than widening intervals to hit the target.

Protocol: train on train fold, calibrate on the val fold (disjoint), evaluate on
the test fold (never seen by either).

Run:  python run_calibration.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from noack.ml import calibration as cal
from noack.ml import dataset as ds_mod
from noack.ml import evaluation as ev
from noack.ml import models as mdl
from noack.ml import splits as sp

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEED = 20260829
SEP = "=" * 78
LEVELS = (0.80, 0.90, 0.95)


def main() -> None:
    print(SEP); print("PHASE 3 / STEP 3 — CONFORMAL CALIBRATION"); print(SEP)

    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    # Phase 3 Step 1-2 established the population split as the honest protocol.
    split = sp.population_split(data, seed=SEED)
    print(f"\n{split.describe()}")
    print("  train -> fit model + difficulty | val -> calibrate | test -> evaluate")

    Xtr, ytr = data.X[split.train], y[split.train]
    Xca, yca = data.X[split.val], y[split.val]
    Xte, yte = data.X[split.test], y[split.test]

    model = mdl.make_random_forest(SEED).fit(Xtr, ytr)
    base = ev.evaluate(yte, model.predict(Xte))
    print(f"\n  point estimate on test: {base.headline()}")

    # ------------------------------------------------- Phase 2 method, restated
    print(f"\n{SEP}\nBASELINE — Phase 2 quantile ensemble (uncalibrated)\n{SEP}")
    q = mdl.QuantileEnsemble(seed=SEED).fit(Xtr, ytr)
    lo_q, _, hi_q = q.predict_interval(Xte)
    r = cal.coverage(yte, lo_q, hi_q, 0.90)
    print(f"\n  {'nominal':>6} {'empirical':>11} {'gap':>8} {'median width':>12} "
          f"{'verdict':>16}")
    print(f"  {r.line()}")

    # ------------------------------------------------------------- conformal
    for normalise in (False, True):
        kind = "NORMALISED (adaptive width)" if normalise else "ABSOLUTE (constant width)"
        print(f"\n{SEP}\nSPLIT CONFORMAL — {kind}\n{SEP}")
        c = cal.SplitConformal(normalise=normalise)
        c.fit_difficulty(Xtr, ytr, model, seed=SEED)
        c.fit(Xca, yca, model, X_train=Xtr)
        print(f"\n  calibration points: {c.n_calibration:,}")
        print(f"\n  {'nominal':>6} {'empirical':>11} {'gap':>8} {'median width':>12} "
              f"{'verdict':>16}")
        results = {}
        for lvl in LEVELS:
            lo, _, hi = c.interval(Xte, model, nominal=lvl)
            res = cal.coverage(yte, lo, hi, lvl)
            results[lvl] = (res, lo, hi)
            print(f"  {res.line()}")

        if normalise:
            adaptive = results

    # --------------------------------------------- conditional coverage @ 90%
    res90, lo, hi = adaptive[0.90]
    print(f"\n{SEP}\nCONDITIONAL COVERAGE — normalised conformal @ nominal 90%\n{SEP}")
    print("\n  Conformal guarantees MARGINAL coverage. Conditional coverage is")
    print("  what an operator needs, and is not guaranteed. Measured:\n")

    print(f"  {'orbital regime':<16} {'n':>7} {'coverage':>10} {'median width':>13}")
    for g, r in sorted(cal.coverage_by_group(yte, lo, hi, data.regime[split.test],
                                             0.90).items(), key=lambda kv: -kv[1].n):
        print(f"  {g:<16} {r.n:>7,} {r.empirical:>10.1%} {r.median_width:>13.3f}")

    alt = data.X[split.test, data.feature_names.index("perigee_alt_km")]
    print(f"\n  {'perigee alt (km)':<16} {'n':>7} {'coverage':>10} {'median width':>13}")
    for k, r in cal.coverage_by_bins(yte, lo, hi, alt,
                                     [0, 400, 600, 1000, 2000, 1e9], 0.90).items():
        print(f"  {k:<16} {r.n:>7,} {r.empirical:>10.1%} {r.median_width:>13.3f}")

    dt = data.X[split.test, data.feature_names.index("dt_days")]
    print(f"\n  {'horizon (days)':<16} {'n':>7} {'coverage':>10} {'median width':>13}")
    for k, r in cal.coverage_by_bins(yte, lo, hi, dt,
                                     [0, 0.25, 0.5, 1.0, 7.0], 0.90).items():
        print(f"  {k:<16} {r.n:>7,} {r.empirical:>10.1%} {r.median_width:>13.3f}")

    # ------------------------------------------------------------ sharpness
    print(f"\n{SEP}\nSHARPNESS — does adaptivity buy anything?\n{SEP}")
    c_abs = cal.SplitConformal(normalise=False)
    c_abs.fit(Xca, yca, model, X_train=Xtr)
    lo_a, _, hi_a = c_abs.interval(Xte, model, nominal=0.90)
    ra = cal.coverage(yte, lo_a, hi_a, 0.90)
    print(f"\n  absolute   : coverage {ra.empirical:.1%}, median width "
          f"{ra.median_width:.3f} dex (constant)")
    print(f"  normalised : coverage {res90.empirical:.1%}, median width "
          f"{res90.median_width:.3f} dex")
    w = hi - lo
    print(f"               width range {w.min():.3f} to {w.max():.3f} dex "
          f"({w.max() / max(w.min(), 1e-9):.1f}x adaptive)")
    print(f"  narrower than the constant interval on "
          f"{(w < ra.median_width).mean():.0%} of predictions")

    print(f"\n{SEP}\nSTEP 3 COMPLETE\n{SEP}")




def exchangeability_diagnostic() -> None:
    """Is the over-coverage caused by non-exchangeable calibration data?

    Split conformal guarantees coverage only when calibration and test rows are
    exchangeable. Under a POPULATION split they are not: the calibration fold
    holds different orbital shells than the test fold, so the conformity scores
    are drawn from a different difficulty distribution.

    DECISIVE TEST — calibrate on half of the TEST fold and evaluate on the other
    half. Those halves contain the same populations, so they ARE exchangeable.
    If coverage snaps to nominal, the diagnosis is confirmed.
    """
    print(f"\n{SEP}\nDIAGNOSTIC — is the miscalibration an exchangeability failure?\n{SEP}")
    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    split = sp.population_split(data, seed=SEED)
    Xtr, ytr = data.X[split.train], y[split.train]
    model = mdl.make_random_forest(SEED).fit(Xtr, ytr)

    rng = np.random.default_rng(SEED)
    te = split.test.copy()
    rng.shuffle(te)
    half = len(te) // 2
    cal_idx, eval_idx = te[:half], te[half:]

    print(f"\n  A. calibrate on VAL fold (different shells — non-exchangeable)")
    print(f"  B. calibrate on half the TEST fold (same shells — exchangeable)")
    print(f"     both evaluated on held-out rows the model never trained on\n")
    print(f"  {'variant':<34} {'nominal':>8} {'empirical':>11} {'gap':>8}")

    for label, ci, ei in (
        ("A non-exchangeable (val fold)", split.val, split.test),
        ("B exchangeable (test half)", cal_idx, eval_idx),
    ):
        c = cal.SplitConformal(normalise=True)
        c.fit_difficulty(Xtr, ytr, model, seed=SEED)
        c.fit(data.X[ci], y[ci], model, X_train=Xtr)
        for lvl in LEVELS:
            lo, _, hi = c.interval(data.X[ei], model, nominal=lvl)
            r = cal.coverage(y[ei], lo, hi, lvl)
            print(f"  {label:<34} {lvl:>8.0%} {r.empirical:>11.1%} {r.gap:>+8.1%}")
        print()

    print("  If B is near-nominal and A is not, the conformal machinery is")
    print("  correct and the residual miscalibration is a distribution-shift")
    print("  property of holding out whole populations — which is a real")
    print("  operational condition, not an implementation defect.")
    print(SEP)


if __name__ == "__main__":
    main()
    exchangeability_diagnostic()
