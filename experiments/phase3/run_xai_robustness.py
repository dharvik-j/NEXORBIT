"""PHASE 3 / STEPS 4-5-7 — explainability, robustness, and model selection.

Run:  python run_xai_robustness.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from noack.ml import calibration as cal
from noack.ml import dataset as ds_mod
from noack.ml import evaluation as ev
from noack.ml import explain as xai
from noack.ml import models as mdl
from noack.ml import robustness as rb
from noack.ml import splits as sp

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEED = 20260829
SEP = "=" * 78


def main() -> None:
    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    split = sp.population_split(data, seed=SEED)
    Xtr, ytr = data.X[split.train], y[split.train]
    Xca, yca = data.X[split.val], y[split.val]
    Xte, yte = data.X[split.test], y[split.test]

    model = mdl.make_random_forest(SEED).fit(Xtr, ytr)
    conf = cal.SplitConformal(normalise=True)
    conf.fit_difficulty(Xtr, ytr, model, seed=SEED)
    conf.fit(Xca, yca, model, X_train=Xtr)

    # =================================================================== XAI
    print(SEP); print("PHASE 3 / STEP 4 — EXPLAINABILITY"); print(SEP)

    imps = ev.permutation_importance(model, Xte, yte, data.feature_names,
                                     n_repeats=5, seed=SEED)
    print(f"\n  permutation importance (population split, top 8)")
    print(f"  {'feature':<24} {'ΔMAE (dex)':>12} {'±sd':>8}")
    for n, d, s in imps[:8]:
        print(f"  {n:<24} {d:>+12.4f} {s:>8.4f}")

    print(f"\n  partial dependence — direction and effect size")
    print(f"  {'feature':<24} {'direction':>12} {'swing (dex)':>13}")
    pds = []
    for name, _, _ in imps[:6]:
        pd = xai.partial_dependence(model, Xte, data.feature_names.index(name),
                                    name, seed=SEED)
        pds.append(pd)
        print(f"  {name:<24} {pd.direction:>12} {pd.swing:>13.3f}")

    print(f"\n  GENERATED SUMMARY (from measured values only):")
    print(f"    {xai.summarise(imps, pds)}")

    print(f"\n  local explanation — highest-uncertainty prediction in the test set")
    k = int(np.argmax(model.predict(Xte)))
    pred = model.predict(Xte[k].reshape(1, -1))[0]
    lo, _, hi = conf.interval(Xte[k].reshape(1, -1), model, nominal=0.90)
    print(f"    object {data.norad_ids[split.test][k]}  regime "
          f"{data.regime[split.test][k]}")
    print(f"    predicted residual {10**pred:8.3f} km   "
          f"90% interval [{10**lo[0]:.3f}, {10**hi[0]:.3f}] km")
    print(f"    actual             {10**yte[k]:8.3f} km   "
          f"{'INSIDE' if lo[0] <= yte[k] <= hi[0] else 'OUTSIDE'}")
    print(f"    top contributions:")
    for n, c in xai.local_contributions(model, Xte[k], Xtr, data.feature_names,
                                        seed=SEED)[:5]:
        print(f"      {n:<24} {c:>+8.3f} dex")

    # ============================================================ ROBUSTNESS
    print(f"\n{SEP}"); print("PHASE 3 / STEP 5 — ROBUSTNESS"); print(SEP)
    medians = np.median(Xtr, axis=0)
    results = rb.run_matrix(model, Xte, yte, data.feature_names,
                            train_medians=medians, seed=SEED, conformal=conf)

    print(f"\n  {'condition':<34} {'baseline':>9} {'stressed':>9} "
          f"{'degradation':>11} {'cov@90%':>9}")
    print("  " + "-" * 76)
    for r in results:
        print("  " + r.line())

    worst = max(results[1:], key=lambda r: r.degradation)
    print(f"\n  worst condition: {worst.condition} ({worst.degradation:+.1%})")
    tolerant = [r for r in results[1:] if r.degradation < 0.05]
    print(f"  conditions degrading <5%: {len(tolerant)}/{len(results) - 1}")

    print(f"\n  MAE by propagation horizon (extrapolation check)")
    print(f"  {'band':<12} {'n':>7} {'MAE':>9}")
    for lab, n, m in rb.horizon_extrapolation(model, Xte, yte, data.feature_names):
        print(f"  {lab:<12} {n:>7,} {m:>9.4f}")

    # ======================================================= MODEL SELECTION
    print(f"\n{SEP}"); print("PHASE 3 / STEP 7 — MODEL SELECTION"); print(SEP)
    print("\n  All candidates on the population split, identical protocol.\n")

    from sklearn.ensemble import ExtraTreesRegressor
    cands = {
        "random_forest": mdl.make_random_forest(SEED),
        "gradient_boost": mdl.make_gradient_boost(SEED),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=4,
                                           max_features="sqrt", random_state=SEED,
                                           n_jobs=-1),
    }
    print(f"  {'model':<18} {'MAE':>8} {'R2':>8} {'rho':>8} {'fit(s)':>8} "
          f"{'infer(ms)':>10} {'cov@90%':>9} {'width':>8}")
    print("  " + "-" * 84)
    rows = {}
    for name, m in cands.items():
        t0 = time.perf_counter(); m.fit(Xtr, ytr); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); p = m.predict(Xte); t_inf = time.perf_counter() - t0
        met = ev.evaluate(yte, p)
        c = cal.SplitConformal(normalise=True)
        c.fit_difficulty(Xtr, ytr, m, seed=SEED); c.fit(Xca, yca, m, X_train=Xtr)
        lo_, _, hi_ = c.interval(Xte, m, nominal=0.90)
        cv = cal.coverage(yte, lo_, hi_, 0.90)
        rows[name] = (met, cv, t_fit, t_inf)
        print(f"  {name:<18} {met.mae_log:>8.4f} {met.r2_log:>+8.3f} "
              f"{met.spearman:>+8.3f} {t_fit:>8.2f} {t_inf*1000:>10.1f} "
              f"{cv.empirical:>9.1%} {cv.median_width:>8.3f}")

    best = min(rows, key=lambda k: rows[k][0].mae_log)
    print(f"\n  lowest MAE: {best}")
    print(f"\n  Selection is not on MAE alone (brief §9). Accuracy, calibration,")
    print(f"  robustness, interpretability, inference speed and reproducibility")
    print(f"  all weigh in — see docs/phase3_report.md.")

    print(f"\n{SEP}"); print("STEPS 4, 5, 7 COMPLETE"); print(SEP)


if __name__ == "__main__":
    main()
