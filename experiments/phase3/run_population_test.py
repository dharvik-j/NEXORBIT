"""PHASE 3 / STEPS 1-2 — model audit and the population-identity test.

THE QUESTION
    Phase 2 measured inclination as the 2nd most important feature and recorded
    a hypothesis (L-5): the model may be learning *which satellite family this
    is* rather than propagation-error physics.

    Splitting by object does not test this. Two Starlink satellites in one shell
    are different objects, so one can train the model and the other can score it.
    Splitting by SHELL is the test.

DESIGN — 4 feature sets x 3 split regimes, identical protocol throughout.
    A  full          all 18 features (the Phase 2 model)
    B  no-population population-identifying features removed
    C  physics       drag/geometry/interval only
    D  population    ONLY the suspected proxies — if this scores well, the
                     signal really is population identity

Run:  python run_population_test.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from noack.ml import dataset as ds_mod
from noack.ml import evaluation as ev
from noack.ml import models as mdl
from noack.ml import splits as sp

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEED = 20260829
SEP = "=" * 78

# Features that encode *which family an object belongs to* rather than a
# physical driver of error growth. Inclination and RAAN define a shell;
# rev_number and element_set_number encode catalogue/mission history.
POPULATION = ("inclination_deg", "raan_deg", "argp_deg",
              "rev_number", "element_set_number")

# Features with a direct physical mechanism for propagation error: how long we
# propagated, how much atmosphere the object meets, how fast it is decaying.
PHYSICS = ("log10_dt_days", "dt_days", "perigee_alt_km", "apogee_alt_km",
           "eccentricity", "bstar", "log10_abs_bstar", "ndot")

FEATURE_SETS = {
    "A_full": None,
    "B_no_population": None,        # filled at runtime
    "C_physics_only": PHYSICS,
    "D_population_only": POPULATION,
}


def main() -> None:
    print(SEP); print("PHASE 3 / STEPS 1-2 — POPULATION-IDENTITY TEST"); print(SEP)

    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    FEATURE_SETS["A_full"] = data.feature_names
    FEATURE_SETS["B_no_population"] = tuple(
        f for f in data.feature_names if f not in POPULATION)

    print(f"\n{data.describe()}")
    for k, v in FEATURE_SETS.items():
        print(f"  {k:<20}: {len(v):>2} features")

    # ---------------------------------------------------- population structure
    keys = sp.population_key(data)
    uniq, counts = np.unique(keys, return_counts=True)
    print(f"\nOrbital shells (inclination 1 deg x sma 50 km bins)")
    print(f"  distinct shells        : {len(uniq):,}")
    print(f"  median rows per shell  : {np.median(counts):.0f}")
    print(f"  largest shell          : {counts.max():,} rows "
          f"({counts.max() / len(data):.1%} of the dataset)")
    top = np.argsort(counts)[::-1][:5]
    inc_i = data.feature_names.index("inclination_deg")
    sma_i = data.feature_names.index("sma_km")
    print(f"  five largest shells:")
    for i in top:
        m = keys == uniq[i]
        print(f"    inc {data.X[m, inc_i].mean():6.2f} deg  "
              f"sma {data.X[m, sma_i].mean():8.1f} km  "
              f"n={counts[i]:>5,}  objects={len(np.unique(data.norad_ids[m])):>4,}")

    splits = {
        "grouped_by_object": sp.grouped_split(data, seed=SEED),
        "grouped_by_population": sp.population_split(data, seed=SEED),
        "temporal": sp.temporal_split(data),
    }
    for s in splits.values():
        rep = sp.check_leakage(data, s)
        assert rep["index_overlap"] == 0 and rep["covers_all_rows"]
        assert not rep["features_above_0.95"]

    # population split must actually hold populations out
    ps = splits["grouped_by_population"]
    shared = set(keys[ps.train].tolist()) & set(keys[ps.test].tolist())
    print(f"\n  shells shared train/test (population split): {len(shared)}  "
          f"(must be 0)")
    assert len(shared) == 0

    # -------------------------------------------------------------- the matrix
    print(f"\n{SEP}\nRESULTS — MAE (dex), lower is better\n{SEP}")
    print(f"\n{'feature set':<20} " + " ".join(f"{k:>22}" for k in splits))
    print("-" * 92)

    results: dict[str, dict[str, ev.RegressionMetrics]] = {}
    for fs_name, names in FEATURE_SETS.items():
        cols = sp.feature_subset(data, names)
        row = {}
        cells = []
        for sname, split in splits.items():
            m = mdl.make_random_forest(SEED)
            m.fit(data.X[np.ix_(split.train, cols)], y[split.train])
            pred = m.predict(data.X[np.ix_(split.test, cols)])
            met = ev.evaluate(y[split.test], pred)
            row[sname] = met
            cells.append(f"{met.mae_log:>10.4f} ({met.r2_log:>+6.3f})")
        results[fs_name] = row
        print(f"{fs_name:<20} " + " ".join(f"{c:>22}" for c in cells))

    print(f"\n{'':<20} " + " ".join(f"{'MAE (R2)':>22}" for _ in splits))

    # --------------------------------------------------------------- verdict
    print(f"\n{SEP}\nVERDICT\n{SEP}")
    a_obj = results["A_full"]["grouped_by_object"].mae_log
    a_pop = results["A_full"]["grouped_by_population"].mae_log
    b_pop = results["B_no_population"]["grouped_by_population"].mae_log
    d_obj = results["D_population_only"]["grouped_by_object"].mae_log
    d_pop = results["D_population_only"]["grouped_by_population"].mae_log
    c_pop = results["C_physics_only"]["grouped_by_population"].mae_log
    physics_baseline = 0.7458      # Phase 2 measured power-law baseline

    print(f"\n  1. Does the full model survive holding out whole populations?")
    print(f"       object split     : {a_obj:.4f} dex")
    print(f"       population split : {a_pop:.4f} dex")
    print(f"       degradation      : {(a_pop - a_obj) / a_obj:+.1%}")

    print(f"\n  2. Can population features ALONE predict the residual?")
    print(f"       D, object split     : {d_obj:.4f} dex "
          f"(R2 {results['D_population_only']['grouped_by_object'].r2_log:+.3f})")
    print(f"       D, population split : {d_pop:.4f} dex "
          f"(R2 {results['D_population_only']['grouped_by_population'].r2_log:+.3f})")

    print(f"\n  3. Does removing population features cost anything?")
    print(f"       A (full)          : {a_pop:.4f} dex")
    print(f"       B (no population) : {b_pop:.4f} dex")
    print(f"       cost of removal   : {(b_pop - a_pop) / a_pop:+.1%}")

    print(f"\n  4. Do physics features alone beat the physics power-law baseline?")
    print(f"       C (physics only)  : {c_pop:.4f} dex")
    print(f"       power-law baseline: {physics_baseline:.4f} dex")
    print(f"       improvement       : {(physics_baseline - c_pop) / physics_baseline:+.1%}")

    print(f"\n{SEP}")
    if a_pop < physics_baseline * 0.75 and b_pop < physics_baseline * 0.75:
        print("  The signal SURVIVES population hold-out and survives removing")
        print("  the population features. It is not purely object identity.")
    else:
        print("  The signal DEGRADES badly under population hold-out.")
        print("  Phase 2 performance was substantially population identity.")
    print(SEP)

    # ------------------------------------------------- subgroup stability
    print(f"\n{SEP}\nSUBGROUP PERFORMANCE — full model, population split\n{SEP}")
    split = splits["grouped_by_population"]
    cols = sp.feature_subset(data, FEATURE_SETS["A_full"])
    m = mdl.make_random_forest(SEED).fit(data.X[np.ix_(split.train, cols)],
                                         y[split.train])
    pred = m.predict(data.X[np.ix_(split.test, cols)])
    yte = y[split.test]

    print(f"\n  {'regime':<12} {'n':>7} {'MAE':>9} {'R2':>8} {'median x':>10}")
    for g, met in sorted(ev.error_by_group(yte, pred, data.regime[split.test]).items(),
                         key=lambda kv: -kv[1].n):
        print(f"  {g:<12} {met.n:>7,} {met.mae_log:>9.4f} {met.r2_log:>+8.3f} "
              f"{met.factor_error_median:>9.2f}x")

    alt = data.X[split.test, data.feature_names.index("perigee_alt_km")]
    print(f"\n  {'perigee band':<14} {'n':>7} {'MAE':>9} {'median x':>10}")
    for lo, hi in [(0, 400), (400, 600), (600, 1000), (1000, 2000), (2000, 1e9)]:
        mask = (alt >= lo) & (alt < hi)
        if mask.sum() > 50:
            met = ev.evaluate(yte[mask], pred[mask])
            lab = f"{lo}-{hi:.0f}" if hi < 1e9 else f">{lo}"
            print(f"  {lab:<14} {met.n:>7,} {met.mae_log:>9.4f} "
                  f"{met.factor_error_median:>9.2f}x")

    print(f"\n  permutation importance (population split):")
    for name, d, sd in ev.permutation_importance(
            m, data.X[np.ix_(split.test, cols)], yte,
            FEATURE_SETS["A_full"], n_repeats=5, seed=SEED)[:8]:
        print(f"    {name:<22} {d:>+8.4f} ±{sd:.4f}")

    print(f"\n{SEP}\nSTEPS 1-2 COMPLETE\n{SEP}")


if __name__ == "__main__":
    main()
