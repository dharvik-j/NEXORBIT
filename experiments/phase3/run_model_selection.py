"""PHASE 3 / STEP 7 — head-to-head selection on all six criteria.

Phase 2 chose random forest on point accuracy alone. Phase 3 measured a genuine
trade-off: gradient boosting has worse MAE but better calibration, sharper
intervals, and faster inference. Selection must weigh all of it (brief §9).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from noack.ml import calibration as cal
from noack.ml import dataset as ds_mod
from noack.ml import evaluation as ev
from noack.ml import models as mdl
from noack.ml import robustness as rb
from noack.ml import splits as sp

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEED = 20260829
SEP = "=" * 78


def main() -> None:
    print(SEP); print("PHASE 3 / STEP 7 — MODEL SELECTION, ALL CRITERIA"); print(SEP)
    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    split = sp.population_split(data, seed=SEED)
    Xtr, ytr = data.X[split.train], y[split.train]
    Xca, yca = data.X[split.val], y[split.val]
    Xte, yte = data.X[split.test], y[split.test]
    medians = np.median(Xtr, axis=0)

    cands = {"random_forest": mdl.make_random_forest(SEED),
             "gradient_boost": mdl.make_gradient_boost(SEED)}

    print(f"\n{'criterion':<34} {'random_forest':>16} {'gradient_boost':>16}")
    print("-" * 68)
    rec = {}
    for name, m in cands.items():
        t0 = time.perf_counter(); m.fit(Xtr, ytr); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); p = m.predict(Xte); t_inf = time.perf_counter() - t0
        met = ev.evaluate(yte, p)
        c = cal.SplitConformal(normalise=True)
        c.fit_difficulty(Xtr, ytr, m, seed=SEED); c.fit(Xca, yca, m, X_train=Xtr)
        lo, _, hi = c.interval(Xte, m, nominal=0.90)
        cv = cal.coverage(yte, lo, hi, 0.90)
        stress = rb.run_matrix(m, Xte, yte, data.feature_names,
                               train_medians=medians, seed=SEED)
        worst = max(stress[1:], key=lambda r: r.degradation)
        median_deg = float(np.median([r.degradation for r in stress[1:]]))
        rec[name] = dict(met=met, cv=cv, t_fit=t_fit, t_inf=t_inf,
                         worst=worst, median_deg=median_deg, model=m, conf=c)

    def row(label, fn, fmt="{}"):
        a, b = fn(rec["random_forest"]), fn(rec["gradient_boost"])
        print(f"{label:<34} {fmt.format(a):>16} {fmt.format(b):>16}")

    row("MAE (dex), lower better", lambda r: r["met"].mae_log, "{:.4f}")
    row("R2", lambda r: r["met"].r2_log, "{:+.3f}")
    row("Spearman rho", lambda r: r["met"].spearman, "{:+.3f}")
    row("coverage @ nominal 90%", lambda r: r["cv"].empirical, "{:.1%}")
    row("calibration gap |.|", lambda r: abs(r["cv"].gap), "{:.1%}")
    row("median interval width (dex)", lambda r: r["cv"].median_width, "{:.3f}")
    row("fit time (s)", lambda r: r["t_fit"], "{:.2f}")
    row("inference (ms, 8.6k rows)", lambda r: r["t_inf"] * 1000, "{:.1f}")
    row("median stress degradation", lambda r: r["median_deg"], "{:+.1%}")
    row("worst-case degradation", lambda r: r["worst"].degradation, "{:+.1%}")

    print(f"\nworst condition:")
    for n in cands:
        print(f"  {n:<18} {rec[n]['worst'].condition}")

    print(f"\n{SEP}\nTRADE-OFF\n{SEP}")
    rf, gb = rec["random_forest"], rec["gradient_boost"]
    print(f"\n  gradient_boost MAE is {(gb['met'].mae_log - rf['met'].mae_log) / rf['met'].mae_log:+.1%} vs random_forest")
    print(f"  but calibration gap {abs(gb['cv'].gap):.1%} vs {abs(rf['cv'].gap):.1%}")
    print(f"  and intervals {(gb['cv'].median_width - rf['cv'].median_width) / rf['cv'].median_width:+.1%} width")
    print(f"  and inference {rf['t_inf'] / gb['t_inf']:.1f}x faster")
    print(f"\n  This model exists to estimate UNCERTAINTY. A point estimate that is")
    print(f"  4% more accurate but whose stated 90% interval actually covers 95%")
    print(f"  is less useful than a slightly weaker estimate whose interval means")
    print(f"  what it says. Calibration and sharpness are the operative criteria.")
    print(SEP)


if __name__ == "__main__":
    main()
