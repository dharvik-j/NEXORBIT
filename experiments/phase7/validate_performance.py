"""PHASE 7 — end-to-end performance validation.

Measures the pipeline as it actually runs, not as isolated micro-benchmarks.
Phase 1 recorded a correction worth remembering here: `tracemalloc` instruments
every allocation and inflated a timing section by 16x, which changed a
conclusion. So memory is measured in a SEPARATE pass from every timing, and
nothing below is extrapolated.

Run:  python validate_performance.py
Writes: outputs/experiments/phase7_performance.json
"""
from __future__ import annotations

import gc
import json
import os
import statistics
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec

from noack.data import catalog as C
from noack.data.providers import GP_GROUPS, CelesTrakProvider, SatcatProvider
from noack.export import failure as FAIL
from noack.export import launch as LAUNCH
from noack.export import scenario as EX
from noack.ml import calibration as CAL
from noack.ml import dataset as MLDS
from noack.ml import models as MLMOD
from noack.ml import splits as MLSPLIT
from noack.ml.features import build_features, elements_from_satrec
from noack.mitigation import evaluate as EV
from noack.mitigation import optimize as OPT
from noack.mitigation.maneuver import candidate_grid
from noack.mitigation.scenarios import make_object
from noack.orbital import regimes as rg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "experiments"
WEB = ROOT / "web" / "public" / "data"
TLE_FILE = ROOT.parent / "sdarc" / "data" / "tle_data.txt"

# Same switch the builder uses, and for the same reason: a performance figure
# that includes a slow CDN measures the CDN, not this system.
OFFLINE = os.environ.get("NOACK_OFFLINE", "").strip() not in ("", "0", "false")

T0 = datetime(2026, 8, 29, tzinfo=timezone.utc)
SEED = 20260829
SEP = "=" * 74
results: dict[str, object] = {}


def log(m: str = "") -> None:
    print(m, flush=True)


def timed(fn, repeats: int = 1):
    """Best-of-n wall time in seconds, plus the last return value.

    Best-of rather than mean: on a laptop the distribution is dominated by
    scheduling noise on the slow side, and the fastest run is the closest
    estimate of the actual cost.
    """
    best, out = float("inf"), None
    for _ in range(repeats):
        gc.collect()
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


# --------------------------------------------------------------- 1. ingest
def section_ingest() -> list[C.SpaceObject]:
    log(SEP); log("1. CATALOGUE INGESTION"); log(SEP)

    prov = CelesTrakProvider(offline=OFFLINE)
    dt, fetched = timed(lambda: prov.fetch_many(GP_GROUPS))
    n_raw = sum(len(r.records) for r in fetched.values())
    cached = all(r.from_cache for r in fetched.values())

    def parse():
        try:
            satcat = C.build_satcat_index(
                SatcatProvider(offline=OFFLINE).fetch().records)
        except Exception:                                    # noqa: BLE001
            satcat = {}
        rep = C.CatalogReport()
        objs: list[C.SpaceObject] = []
        for g, res in fetched.items():
            p = C.Provenance(res.source, res.source_url, res.fetched_utc,
                             datetime.now(timezone.utc), res.data_format,
                             res.from_cache, (f"group={g}",))
            objs += C.from_omm(res.records, p, satcat, rep, T0)
        return C.deduplicate(objs, rep)

    dt_parse, objs = timed(parse)
    log(f"  fetch          {dt:8.3f} s   {n_raw:,} records "
        f"({'cache' if cached else 'network'})")
    log(f"  parse + dedup  {dt_parse:8.3f} s   {len(objs):,} distinct objects")
    log(f"                 {len(objs)/dt_parse:,.0f} objects/s")
    results["ingest"] = {
        "fetchS": round(dt, 4), "fromCache": cached, "rawRecords": n_raw,
        "parseDedupS": round(dt_parse, 4), "distinctObjects": len(objs),
        "objectsPerSecond": round(len(objs) / dt_parse),
    }
    return objs


# ---------------------------------------------------------- 2. propagation
def section_propagation(objs: list[C.SpaceObject]) -> None:
    log(); log(SEP); log("2. PROPAGATION THROUGHPUT"); log(SEP)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(objs), min(2000, len(objs)), replace=False)
    sats, ok = [], 0
    for i in idx:
        try:
            sats.append(Satrec.twoline2rv(objs[int(i)].line1, objs[int(i)].line2))
            ok += 1
        except Exception:                                    # noqa: BLE001
            continue

    for step_s, dur_s in ((30.0, 3 * 3600.0), (60.0, 6 * 3600.0)):
        n_epoch = int(dur_s / step_s) + 1
        dt, tracks = timed(
            lambda: EX.sample_states(sats, T0, dur_s, step_s), repeats=2)
        states = len(sats) * n_epoch
        valid = int(tracks.valid.sum())
        log(f"  {len(sats):,} objects x {n_epoch:>3} epochs @ {step_s:>4.0f}s: "
            f"{dt:6.3f} s   {states/dt:>12,.0f} states/s   "
            f"{valid:,} valid ({100*valid/states:.2f}%)")
        results.setdefault("propagation", []).append({
            "objects": len(sats), "epochs": n_epoch, "stepS": step_s,
            "seconds": round(dt, 4), "states": states,
            "statesPerSecond": round(states / dt), "validStates": valid,
        })


# ------------------------------------------------------------ 3. screening
def section_screening(objs: list[C.SpaceObject]) -> tuple[Satrec, Satrec, tuple]:
    log(); log(SEP); log("3. CONJUNCTION SCREENING AND TCA REFINEMENT"); log(SEP)

    now = datetime.now(timezone.utc)
    leo = []
    for o in objs:
        try:
            s = Satrec.twoline2rv(o.line1, o.line2)
            sh = rg.shape_from_mean_motion(s.no_kozai * 1440.0 / (2 * np.pi),
                                           s.ecco, float(np.degrees(s.inclo)))
        except Exception:                                    # noqa: BLE001
            continue
        if (rg.classify(sh) is rg.Regime.LEO and 450 < sh.perigee_alt_km < 900
                and sh.eccentricity < 0.01 and o.freshness(now).value == "FRESH"):
            leo.append((o, sh))
    threat = sorted(leo, key=lambda t: (t[0].object_type.value != "DEBRIS",
                                        t[0].norad_id))[0][0]
    threat_sat = Satrec.twoline2rv(threat.line1, threat.line2)

    cache = json.loads((WEB / "_demo_cache.json").read_text(encoding="utf-8"))
    demo_sat = Satrec.twoline2rv(cache["line1"], cache["line2"])

    ev = EV.ManeuverEvaluator(epoch=T0, window_s=3 * 3600.0, coarse_step_s=10.0,
                              primary_threshold_km=50.0,
                              secondary_threshold_km=5.0)
    dt, base = timed(lambda: ev.baseline(demo_sat, threat_sat), repeats=3)
    log(f"  refined baseline TCA      {dt*1000:8.2f} ms  -> "
        f"{base[0]:.4f} km at T+{base[1]/3600:.3f} h, {base[2]:.3f} km/s")
    results["screening"] = {
        "refinedTcaMs": round(dt * 1000, 3),
        "missKm": round(base[0], 5), "tcaS": round(base[1], 2),
        "relativeSpeedKmS": round(base[2], 4),
        "windowS": 3 * 3600.0, "coarseStepS": 10.0,
    }
    return demo_sat, threat_sat, base


# ------------------------------------------------------------ 4. mitigation
def section_mitigation(demo_sat, threat_sat, base) -> None:
    log(); log(SEP); log("4. MITIGATION SEARCH AND RE-SCREENING"); log(SEP)

    ev = EV.ManeuverEvaluator(epoch=T0, window_s=3 * 3600.0, coarse_step_s=10.0,
                              primary_threshold_km=50.0,
                              secondary_threshold_km=5.0)
    t_burn = max(base[1] - 2 * 3600.0, 300.0)
    grid = candidate_grid(t_burn, delta_v_m_s=(0.005, 0.02, 0.05, 0.1, 0.25,
                                               0.5, 1.0, 2.0, 5.0, 10.0, 20.0))
    dt, evals = timed(
        lambda: [ev.evaluate(m, demo_sat, threat_sat, baseline=base)
                 for m in grid])
    dt_rank, ranked = timed(
        lambda: OPT.rank(evals, target_miss_km=max(3.0 * base[0], 15.0)),
        repeats=5)
    viable = sum(1 for r in ranked if r.viable)
    log(f"  {len(grid)} candidates evaluated  {dt:8.3f} s  "
        f"({dt/len(grid)*1000:.1f} ms each, each a full re-screen)")
    log(f"  ranking                   {dt_rank*1000:8.3f} ms  "
        f"{viable} viable")
    results["mitigation"] = {
        "candidates": len(grid), "evaluateS": round(dt, 4),
        "msPerCandidate": round(dt / len(grid) * 1000, 3),
        "rankMs": round(dt_rank * 1000, 4), "viable": viable,
    }


# ------------------------------------------------------- 5. ML train/infer
def section_ml(demo_sat, base) -> None:
    log(); log(SEP); log("5. ML TRAINING AND INFERENCE LATENCY"); log(SEP)

    if not TLE_FILE.exists():
        log(f"  SKIPPED: {TLE_FILE} not present")
        results["ml"] = {"skipped": str(TLE_FILE)}
        return

    dt_load, data = timed(lambda: MLDS.load_from_tle_file(TLE_FILE))
    y = data.y_log10
    split = MLSPLIT.population_split(data, seed=SEED)
    Xtr, ytr = data.X[split.train], y[split.train]

    dt_fit, model = timed(lambda: MLMOD.make_gradient_boost(SEED).fit(Xtr, ytr))

    conf = CAL.SplitConformal(normalise=True)
    dt_cal, _ = timed(lambda: (conf.fit_difficulty(Xtr, ytr, model, seed=SEED),
                               conf.fit(data.X[split.val], y[split.val], model,
                                        X_train=Xtr)))

    horizon = max(base[1] / 86400.0, 1e-3)
    X1 = build_features(elements_from_satrec(demo_sat), horizon,
                        True).reshape(1, -1)

    # Single-object latency is the number that matters operationally: it is what
    # an analyst waits for. Batch throughput is reported alongside because the
    # difference between them is almost entirely fixed overhead.
    lat = []
    for _ in range(50):
        t = time.perf_counter()
        conf.interval(X1, model, nominal=0.90)
        lat.append((time.perf_counter() - t) * 1000)
    Xb = np.repeat(X1, 2000, axis=0)
    dt_batch, _ = timed(lambda: conf.interval(Xb, model, nominal=0.90),
                        repeats=3)

    log(f"  dataset build       {dt_load:8.3f} s   {len(data):,} rows")
    log(f"  model fit           {dt_fit:8.3f} s   {len(split.train):,} train")
    log(f"  conformal calibrate {dt_cal:8.3f} s   {conf.n_calibration:,} cal")
    log(f"  single inference    {statistics.median(lat):8.3f} ms  "
        f"(p95 {sorted(lat)[int(0.95*len(lat))]:.3f} ms)")
    log(f"  batch of 2,000      {dt_batch*1000:8.2f} ms  "
        f"{2000/dt_batch:,.0f} predictions/s")
    results["ml"] = {
        "datasetRows": len(data), "datasetBuildS": round(dt_load, 4),
        "trainRows": int(len(split.train)), "fitS": round(dt_fit, 4),
        "calibrationRows": conf.n_calibration, "calibrateS": round(dt_cal, 4),
        "singleInferenceMedianMs": round(statistics.median(lat), 4),
        "singleInferenceP95Ms": round(sorted(lat)[int(0.95 * len(lat))], 4),
        "batch2000Ms": round(dt_batch * 1000, 3),
        "predictionsPerSecond": round(2000 / dt_batch),
    }


# ------------------------------------------- 6. failure solve and cascade
def section_failure(demo_sat, threat_sat, base) -> None:
    log(); log(SEP); log("6. FAILURE SOLVE AND CASCADE"); log(SEP)

    ev = EV.ManeuverEvaluator(epoch=T0, window_s=3 * 3600.0, coarse_step_s=10.0,
                              primary_threshold_km=50.0)
    t_err = FAIL.best_error_epoch_s(demo_sat, T0, base[1])
    dt, sol = timed(lambda: FAIL.solve_impact_delta_v(
        ev, demo_sat, threat_sat, t_err, base[1], baseline=base,
        dv_range_m_s=12.0, coarse_samples=25, refine_passes=4))
    log(f"  solve                {dt:8.3f} s   {sol.searched} evaluations "
        f"({dt/sol.searched*1000:.2f} ms each)")
    log(f"    {sol.describe()}")

    from noack.simulation.scenarios import FragmentationModel, generate_fragments
    fm = FragmentationModel(fragment_count=120, velocity_sigma_km_s=0.08,
                            seed=SEED)
    _p, vel = generate_fragments(sol.position_km, sol.velocity_km_s, fm)
    dt_c, casc = timed(lambda: FAIL.propagate_fragments(
        sol.position_km, vel, 3600.0, step_s=60.0, integrator_step_s=15.0))
    n_states = casc.fragment_count * len(casc.times_s)
    log(f"  fragment propagation {dt_c:8.3f} s   {n_states:,} states  "
        f"{n_states/dt_c:,.0f} states/s")
    results["failure"] = {
        "solveS": round(dt, 4), "evaluations": sol.searched,
        "msPerEvaluation": round(dt / sol.searched * 1000, 3),
        "deltaVMs": round(sol.delta_v_m_s, 5),
        "minMissKm": round(sol.min_miss_km, 5), "impact": bool(sol.impact),
        "cascadeS": round(dt_c, 4), "cascadeStates": n_states,
        "cascadeStatesPerSecond": round(n_states / dt_c),
    }


# ------------------------------------------------------- 7. bundle + memory
def section_bundle_and_memory(objs: list[C.SpaceObject]) -> None:
    log(); log(SEP); log("7. BUNDLE SIZE AND MEMORY"); log(SEP)

    sizes = {p.name: p.stat().st_size for p in sorted(WEB.glob("*"))
             if p.is_file() and not p.name.startswith("_")}
    for k, v in sizes.items():
        log(f"  {k:<20} {v/1024:>10,.1f} KB")
    total = sum(sizes.values())
    log(f"  {'TOTAL':<20} {total/1e6:>10.2f} MB")

    # SEPARATE PASS. tracemalloc instruments every allocation; running it during
    # a timing section is what produced Phase 1's 16x-inflated benchmark.
    gc.collect()
    tracemalloc.start()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(objs), min(2000, len(objs)), replace=False)
    sats = []
    for i in idx:
        try:
            sats.append(Satrec.twoline2rv(objs[int(i)].line1, objs[int(i)].line2))
        except Exception:                                    # noqa: BLE001
            continue
    tracks = EX.sample_states(sats, T0, 3 * 3600.0, 30.0)
    _cur, peak = _tracemalloc_peak()
    arr_mb = tracks.positions_km.nbytes / 1e6
    log(f"  peak python heap for a full sample pass: {peak/1e6:>8.1f} MB")
    log(f"  position array (float64)               : {arr_mb:>8.1f} MB")
    log(f"  exported as float32                    : {arr_mb/2:>8.1f} MB")
    results["bundle"] = {
        "files": {k: v for k, v in sizes.items()},
        "totalBytes": total,
        "peakHeapMb": round(peak / 1e6, 2),
        "positionArrayMb": round(arr_mb, 2),
    }


def _tracemalloc_peak() -> tuple[int, int]:
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return cur, peak


def main() -> None:
    t0 = time.perf_counter()
    objs = section_ingest()
    section_propagation(objs)
    demo, threat, base = section_screening(objs)
    section_mitigation(demo, threat, base)
    section_ml(demo, base)
    section_failure(demo, threat, base)
    section_bundle_and_memory(objs)

    results["totalWallS"] = round(time.perf_counter() - t0, 2)
    results["generatedUtc"] = datetime.now(timezone.utc).isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase7_performance.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    log(); log(SEP)
    log(f"TOTAL {results['totalWallS']} s  -> "
        f"{OUT / 'phase7_performance.json'}")
    log(SEP)


if __name__ == "__main__":
    main()
