"""PHASE 4 — end-to-end: live catalogue -> screening -> ML -> ranked threats.

Run:  python run_pipeline.py
"""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec

from noack.conjunction.pipeline import ConjunctionPipeline
from noack.data import catalog as C
from noack.data.providers import GP_GROUPS, CelesTrakProvider, SatcatProvider
from noack.ml import calibration as cal
from noack.ml import dataset as ds_mod
from noack.ml import models as mdl
from noack.ml import splits as sp
from noack.ml.features import build_features, elements_from_satrec
from noack.orbital import regimes as rg
from noack.threat import ranking as tr

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
OUT = Path(__file__).resolve().parents[2] / "outputs"
SEED = 20260829
SEP = "=" * 78


def header(t: str) -> None:
    print(f"\n{SEP}\n{t}\n{SEP}")


def ingest() -> list[C.SpaceObject]:
    header("STEP 1 — LIVE CATALOGUE INGESTION")
    prov = CelesTrakProvider()
    t0 = time.perf_counter()
    fetched = prov.fetch_many(GP_GROUPS)
    try:
        sc = SatcatProvider().fetch()
        satcat = C.build_satcat_index(sc.records)
        print(f"  SATCAT: {len(satcat):,} rows "
              f"({'cache' if sc.from_cache else 'live'})")
    except Exception as e:                                   # noqa: BLE001
        satcat = {}
        print(f"  SATCAT unavailable ({type(e).__name__}) — types will be UNKNOWN")

    now = datetime.now(timezone.utc)
    report = C.CatalogReport()
    objects: list[C.SpaceObject] = []
    for group, res in fetched.items():
        p = C.Provenance(res.source, res.source_url, res.fetched_utc, now,
                         res.data_format, res.from_cache, (f"group={group}",))
        objects += C.from_omm(res.records, p, satcat, report, now)
    dt = time.perf_counter() - t0

    objects = C.deduplicate(objects, report)
    print(f"  groups fetched: {len(fetched)}/{len(GP_GROUPS)} in {dt:.1f}s")
    print(f"  {report.describe()}")
    print(f"  after de-duplication: {len(objects):,} distinct objects")
    return objects


def build_uncertainty_fn():
    header("STEP 2 — PHASE 3 CALIBRATED ML")
    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    split = sp.population_split(data, seed=SEED)
    Xtr, ytr = data.X[split.train], y[split.train]
    model = mdl.make_gradient_boost(SEED).fit(Xtr, ytr)
    conf = cal.SplitConformal(normalise=True)
    conf.fit_difficulty(Xtr, ytr, model, seed=SEED)
    conf.fit(data.X[split.val], y[split.val], model, X_train=Xtr)
    print(f"  gradient boosting + normalised conformal")
    print(f"  trained on {len(split.train):,} pairs, "
          f"calibrated on {conf.n_calibration:,} held-out pairs")

    def uncertainty_fn(obj: C.SpaceObject, horizon_days: float):
        sat = Satrec.twoline2rv(obj.line1, obj.line2)
        X = build_features(elements_from_satrec(sat), horizon_days, True).reshape(1, -1)
        lo, pt, hi = conf.interval(X, model, nominal=0.90)
        return (float(10 ** pt[0]), float(10 ** lo[0]), float(10 ** hi[0]))

    return uncertainty_fn


def main() -> None:
    header("PHASE 4 — REAL ORBITAL INTELLIGENCE PIPELINE")
    objects = ingest()
    now = datetime.now(timezone.utc)

    header("STEP 3 — ORBITAL REGIME CLASSIFICATION")
    shapes, reg_count, sub_count = {}, Counter(), Counter()
    for o in objects:
        try:
            sat = Satrec.twoline2rv(o.line1, o.line2)
            s = rg.shape_from_mean_motion(sat.no_kozai * 1440.0 / (2 * np.pi),
                                          sat.ecco, float(np.degrees(sat.inclo)))
        except Exception:                                    # noqa: BLE001
            continue
        shapes[o.norad_id] = s
        reg_count[rg.classify(s).value] += 1
        for x in rg.sub_classes(s):
            sub_count[x.value] += 1
    print(f"  {'regime':<10} {'n':>8}")
    for k, v in reg_count.most_common():
        print(f"  {k:<10} {v:>8,}")
    print(f"\n  {'sub-class':<24} {'n':>8}")
    for k, v in sub_count.most_common():
        print(f"  {k:<24} {v:>8,}")

    print(f"\n  major-object check (position always derived, never stored):")
    for nid in (25544, 20580, 48274, 43013):
        o = next((x for x in objects if x.norad_id == nid), None)
        if o is None or nid not in shapes:
            print(f"    {nid:>6} not in fetched groups")
            continue
        s = shapes[nid]
        print(f"    {nid:>6} {(o.name or '?')[:24]:<24} {rg.classify(s).value:<5} "
              f"alt {s.perigee_alt_km:7.1f}-{s.apogee_alt_km:7.1f} km  "
              f"inc {s.inclination_deg:5.1f}  {o.object_type.value:<11} "
              f"{o.freshness(now).value}")

    unc_fn = build_uncertainty_fn()

    header("STEP 4 — CONJUNCTION SCREENING")
    pipe = ConjunctionPipeline(threshold_km=5.0, window_hours=2.0,
                               coarse_step_s=10.0)
    events, stats = pipe.run(objects, uncertainty_fn=unc_fn)
    print(f"\n  {stats.describe()}")

    header("STEP 5 — THREAT PRIORITISATION")
    ranked = tr.rank(events)
    print(f"\n  {len(ranked):,} events ranked\n")
    if ranked:
        print(f"  {'#':>3} {'objects':<15} {'miss km':>9} {'v_rel':>8} "
              f"{'unc km':>8} {'risk':>9}  regimes")
        for k, e in enumerate(ranked[:12], 1):
            print(f"  {k:>3} {e.object_a.norad_id:>6}/{e.object_b.norad_id:<8}"
                  f"{e.miss_distance_km:>9.3f} {e.relative_velocity_km_s:>8.3f} "
                  f"{(e.ml_uncertainty_km or float('nan')):>8.2f} "
                  f"{(e.screening_risk or 0):>9.5f}  "
                  f"{e.object_a.orbital_regime}/{e.object_b.orbital_regime}")
        top = ranked[0]
        print(f"\n  WHY the top event ranks first:")
        print(f"    {tr.explain(top)}")
        print(f"    {top.summary()}")
        print(f"    a: {top.object_a.name} ({top.object_a.object_type}, "
              f"{top.object_a.freshness}, age {top.object_a.data_age_days:.2f} d)")
        print(f"    b: {top.object_b.name} ({top.object_b.object_type}, "
              f"{top.object_b.freshness}, age {top.object_b.data_age_days:.2f} d)")
        print(f"    encounter angle {top.encounter_angle_deg:.1f} deg, "
              f"TCA refined in {top.refine_evaluations} evaluations "
              f"from a {top.coarse_step_s:.3f} s coarse step")

        d = np.array([e.miss_distance_km for e in ranked])
        v = np.array([e.relative_velocity_km_s for e in ranked])
        u = np.array([e.ml_uncertainty_km for e in ranked
                      if e.ml_uncertainty_km is not None])
        print(f"\n  miss distance km : p5 {np.percentile(d,5):.3f} "
              f"p50 {np.percentile(d,50):.3f} p95 {np.percentile(d,95):.3f}")
        print(f"  rel velocity km/s: p5 {np.percentile(v,5):.3f} "
              f"p50 {np.percentile(v,50):.3f} p95 {np.percentile(v,95):.3f}")
        if len(u):
            print(f"  ML uncertainty km: p5 {np.percentile(u,5):.3f} "
                  f"p50 {np.percentile(u,50):.3f} p95 {np.percentile(u,95):.3f}")
            print(f"\n  NOTE: median predicted propagation uncertainty "
                  f"({np.percentile(u,50):.2f} km) versus median miss distance "
                  f"({np.percentile(d,50):.2f} km) — this ratio is exactly why the "
                  f"output is called screening risk, not collision probability.")

        OUT.mkdir(parents=True, exist_ok=True)
        out = OUT / "conjunction_events.json"
        out.write_text(json.dumps([e.to_dict() for e in ranked[:500]], indent=1),
                       encoding="utf-8")
        print(f"\n  serialised top {min(500, len(ranked))} events -> {out.name}")

    header("PHASE 4 PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
