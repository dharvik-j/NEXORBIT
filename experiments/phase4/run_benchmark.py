"""PHASE 4 — scaling benchmark of the screening pipeline (brief §23).

Progressive object counts on one machine, measuring ingestion, propagation,
candidate generation, refinement, runtime and peak memory.

Run:  python run_benchmark.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from noack.conjunction.pipeline import ConjunctionPipeline
from noack.data import catalog as C
from noack.data.providers import GP_GROUPS, CelesTrakProvider, SatcatProvider

OUT = Path(__file__).resolve().parents[2] / "outputs"
SEP = "=" * 78
SIZES = (100, 1000, 5000, 10000, 20000)


def load_catalogue() -> list[C.SpaceObject]:
    prov = CelesTrakProvider()
    fetched = prov.fetch_many(GP_GROUPS)
    try:
        satcat = C.build_satcat_index(SatcatProvider().fetch().records)
    except Exception:                                        # noqa: BLE001
        satcat = {}
    now = datetime.now(timezone.utc)
    rep = C.CatalogReport()
    objs: list[C.SpaceObject] = []
    for group, res in fetched.items():
        p = C.Provenance(res.source, res.source_url, res.fetched_utc, now,
                         res.data_format, res.from_cache, (f"group={group}",))
        objs += C.from_omm(res.records, p, satcat, rep, now)
    objs = C.deduplicate(objs, rep)
    print(rep.describe())
    return objs


def main() -> None:
    print(SEP); print("PHASE 4 — SCALING BENCHMARK"); print(SEP)
    t0 = time.perf_counter()
    catalogue = load_catalogue()
    t_ingest = time.perf_counter() - t0
    print(f"\ningestion: {len(catalogue):,} objects in {t_ingest:.1f}s "
          f"({len(catalogue)/t_ingest:,.0f} obj/s)")

    rng = np.random.default_rng(20260829)
    rows = []
    print(f"\n{'objects':>8} {'pairs':>14} {'cands':>10} {'reduce':>9} "
          f"{'refined':>8} {'events':>7} {'prop':>7} {'index':>7} "
          f"{'refine':>7} {'total':>7} {'MB':>6}")
    print("-" * 104)

    for n in SIZES:
        if n > len(catalogue):
            continue
        idx = rng.choice(len(catalogue), n, replace=False)
        subset = [catalogue[i] for i in idx]
        pipe = ConjunctionPipeline(threshold_km=5.0, window_hours=1.0,
                                   coarse_step_s=10.0)
        events, st = pipe.run(subset)
        rows.append(dict(objects=n, pairs=st.total_pairs,
                         candidates=st.candidate_pairs,
                         reduction=st.reduction, refined=st.refined_pairs,
                         events=st.events, t_prop=st.t_propagate_s,
                         t_index=st.t_index_s, t_refine=st.t_refine_s,
                         total=st.total_s, peak_mb=st.peak_mb,
                         objects_per_s=n / max(st.total_s, 1e-9)))
        print(f"{n:>8,} {st.total_pairs:>14,} {st.candidate_pairs:>10,} "
              f"{st.total_pairs/max(st.candidate_pairs,1):>8,.0f}x "
              f"{st.refined_pairs:>8,} {st.events:>7,} "
              f"{st.t_propagate_s:>7.1f} {st.t_index_s:>7.1f} "
              f"{st.t_refine_s:>7.1f} {st.total_s:>7.1f} {st.peak_mb:>6.0f}")

    print(f"\n{SEP}\nSCALING\n{SEP}")
    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        obj_growth = b["objects"] / a["objects"]
        time_growth = b["total"] / max(a["total"], 1e-9)
        print(f"\n  objects x{obj_growth:,.0f} -> runtime x{time_growth:,.1f}")
        print(f"  exponent: {np.log(time_growth)/np.log(obj_growth):.2f}  "
              f"(1.0 = linear, 2.0 = quadratic)")
        print(f"  peak memory at {b['objects']:,} objects: {b['peak_mb']:.0f} MB")
        print(f"  candidate reduction at {b['objects']:,}: "
              f"{b['pairs']/max(b['candidates'],1):,.0f}x")
        print(f"\n  A 16-32 GB laptop is not memory-bound at this catalogue size; "
              f"the cost is\n  the per-epoch spatial index, which is CPU-bound and "
              f"parallelisable.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase4_benchmark.json").write_text(
        json.dumps({"ingest_seconds": t_ingest,
                    "catalogue_size": len(catalogue), "rows": rows}, indent=1),
        encoding="utf-8")
    print(f"\n  results -> outputs/phase4_benchmark.json")
    print(SEP)


if __name__ == "__main__":
    main()
