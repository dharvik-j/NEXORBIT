"""PHASE 2 / TRACK A — propagation-residual prediction.

QUESTION -> DATA -> BASELINE -> MODEL -> MEASURE -> VALIDATE -> COMPARE

Runs the full ladder under both split regimes, checks leakage before training,
measures calibrated uncertainty, and writes one registry record per run.

Run:  python run_track_a.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from noack.ml import dataset as ds_mod
from noack.ml import evaluation as ev
from noack.ml import models as mdl
from noack.ml import splits as sp
from noack.ml.registry import ExperimentRecord, experiment_id

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
SEED = 20260829
SEP = "=" * 78
RULE = "-" * 78


def header(t: str) -> None:
    print(f"\n{SEP}\n{t}\n{SEP}")


def main() -> None:
    header("PHASE 2 / TRACK A — TLE PROPAGATION RESIDUAL PREDICTION")

    # ---------------------------------------------------------------- data
    t0 = time.perf_counter()
    data = ds_mod.load_from_tle_file(SDARC_TLE)
    t_build = time.perf_counter() - t0
    print(f"\n{data.describe()}")
    print(f"build time: {t_build:.1f} s")
    print("\nrejections:")
    for k, v in sorted(data.rejection_reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<28}: {v:>8,}")

    print(f"\nregime distribution:")
    reg, cnt = np.unique(data.regime, return_counts=True)
    for r, c in sorted(zip(reg, cnt), key=lambda t: -t[1]):
        print(f"  {r:<10}: {c:>8,}  ({c / len(data):5.1%})")

    y = data.y_log10

    # ------------------------------------------------------------ splits
    header("LEAKAGE ANALYSIS (brief §10) — run BEFORE any training")
    split_grouped = sp.grouped_split(data, seed=SEED)
    split_temporal = sp.temporal_split(data)

    for split in (split_grouped, split_temporal):
        print(f"\n{split.describe()}")
        rep = sp.check_leakage(data, split)
        print(sp.format_leakage_report(rep))
        assert rep["index_overlap"] == 0, "folds overlap"
        assert rep["covers_all_rows"], "partition does not cover all rows"
        assert not rep["features_above_0.95"], "target leakage detected"

    # ------------------------------------------------------------- ladder
    results: dict[str, dict[str, ev.RegressionMetrics]] = {}

    for split in (split_grouped, split_temporal):
        header(f"MODEL LADDER — split: {split.kind}")
        Xtr, ytr = data.X[split.train], y[split.train]
        Xte, yte = data.X[split.test], y[split.test]
        fold: dict[str, ev.RegressionMetrics] = {}

        print(f"\n{'model':<22} {'MAE(dex)':>10} {'median x':>10} "
              f"{'R2':>8} {'rho':>8} {'MAE(km)':>12} {'fit(s)':>8}")
        print("  " + RULE[:88])

        for name, model in mdl.build_registry(SEED).items():
            t0 = time.perf_counter()
            model.fit(Xtr, ytr)
            t_fit = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred = model.predict(Xte)
            t_inf = time.perf_counter() - t0

            m = ev.evaluate(yte, pred)
            fold[name] = m
            print(f"{name:<22} {m.mae_log:>10.4f} {m.factor_error_median:>9.2f}x "
                  f"{m.r2_log:>+8.3f} {m.spearman:>+8.3f} {m.mae_km:>12.2f} "
                  f"{t_fit:>8.2f}")

            ExperimentRecord(
                experiment_id=experiment_id("track_a", name, split.kind, SEED),
                task="track_a_propagation_residual",
                model_type=name,
                dataset_version=data.dataset_version,
                feature_version=data.feature_version,
                split_kind=split.kind,
                seed=SEED,
                hyperparameters=(model.get_params() if hasattr(model, "get_params")
                                 else {"note": "baseline, no hyperparameters"}),
                metrics=m.as_dict(),
                n_train=len(split.train), n_test=len(split.test),
                train_seconds=t_fit, inference_seconds=t_inf,
                notes="TLE-to-TLE consistency residual; target log10(km).",
            ).save()

        results[split.kind] = fold

        phys = mdl.PhysicalBaseline().fit(Xtr, ytr)
        print(f"\n  fitted power law: residual ∝ dt^{phys.exponent:.3f}")
        print(f"  (physical expectation for along-track growth: exponent 1–2)")

    # ------------------------------------------------- does complexity pay?
    header("DOES COMPLEXITY BUY ANYTHING? (brief §11)")
    for kind, fold in results.items():
        base = fold["physical_power_law"].mae_log
        best_name = min(fold, key=lambda k: fold[k].mae_log)
        best = fold[best_name].mae_log
        print(f"\n  {kind}")
        print(f"    physics-only baseline MAE : {base:.4f} dex "
              f"({fold['physical_power_law'].factor_error_median:.2f}x)")
        print(f"    best model ({best_name:<16}): {best:.4f} dex "
              f"({fold[best_name].factor_error_median:.2f}x)")
        print(f"    improvement               : {(base - best) / base:+.1%} MAE")
        print(f"    constant floor            : {fold['constant'].mae_log:.4f} dex")

    # ------------------------------------------------------- uncertainty
    header("UNCERTAINTY — quantile ensemble, 90% prediction interval (brief §13)")
    split = split_grouped
    Xtr, ytr = data.X[split.train], y[split.train]
    Xte, yte = data.X[split.test], y[split.test]

    t0 = time.perf_counter()
    qens = mdl.QuantileEnsemble(seed=SEED).fit(Xtr, ytr)
    t_fit = time.perf_counter() - t0
    lo, md, hi = qens.predict_interval(Xte)

    pm = ev.evaluate(yte, md)
    im = ev.evaluate_interval(yte, lo, hi, nominal=0.90)
    print(f"\n  point estimate (q50) : {pm.headline()}")
    print(f"  interval             : {im.headline()}")
    print(f"    below lower bound  : {im.below:.1%}")
    print(f"    above upper bound  : {im.above:.1%}")
    print(f"  fit time             : {t_fit:.1f} s")

    ExperimentRecord(
        experiment_id=experiment_id("track_a", "quantile_gbm", split.kind, SEED),
        task="track_a_propagation_residual",
        model_type="quantile_gbm", dataset_version=data.dataset_version,
        feature_version=data.feature_version, split_kind=split.kind, seed=SEED,
        hyperparameters={"quantiles": [0.05, 0.5, 0.95], "base": "HistGBR"},
        metrics={**pm.as_dict(), "interval": im.as_dict()},
        n_train=len(split.train), n_test=len(split.test),
        train_seconds=t_fit, inference_seconds=0.0,
        notes="90% prediction interval; coverage measured on held-out objects.",
    ).save()

    # --------------------------------------------------------- diagnostics
    header("ERROR ANALYSIS")
    best = mdl.make_gradient_boost(SEED).fit(Xtr, ytr)
    pred = best.predict(Xte)

    print("\n  by orbital regime:")
    print(f"  {'regime':<12} {'n':>8} {'MAE(dex)':>10} {'median x':>10}")
    for g, m in sorted(ev.error_by_group(yte, pred, data.regime[split.test]).items(),
                       key=lambda kv: -kv[1].n):
        print(f"  {g:<12} {m.n:>8,} {m.mae_log:>10.4f} {m.factor_error_median:>9.2f}x")

    dt = data.X[split.test, 1]
    print("\n  by propagation interval:")
    print(f"  {'Δt band (d)':<14} {'n':>8} {'MAE(dex)':>10} {'median resid(km)':>18}")
    for lo_d, hi_d in [(0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 7.0)]:
        m = (dt >= lo_d) & (dt < hi_d)
        if m.sum() > 30:
            mm = ev.evaluate(yte[m], pred[m])
            print(f"  {f'{lo_d}-{hi_d}':<14} {int(m.sum()):>8,} {mm.mae_log:>10.4f} "
                  f"{np.median(10 ** yte[m]):>18.3f}")

    print("\n  permutation importance (MAE degradation, dex):")
    for name, delta, sd in ev.permutation_importance(
            best, Xte, yte, data.feature_names, n_repeats=5, seed=SEED)[:10]:
        bar = "#" * max(0, int(delta * 200))
        print(f"    {name:<22} {delta:>+8.4f} ±{sd:.4f}  {bar}")

    header("TRACK A COMPLETE")


if __name__ == "__main__":
    main()
