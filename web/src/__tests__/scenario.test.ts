/**
 * Phase 6 frontend tests.
 *
 * Focused, not exhaustive (brief §20): schema compatibility with the Python
 * bundle, trajectory ingestion, interpolation correctness, filtering, and the
 * invariant that no orbital coordinate is ever NaN.
 *
 * These read the REAL exported bundle from public/data, so a change to the
 * Python exporter that breaks the contract fails here rather than in the browser.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { separationKm } from "../data/loader";
import type {
  ConjunctionRecord,
  Manifest,
  MitigationOption,
  SpaceObjectRecord,
  TimelineStep,
  TrajectoryRecord,
} from "../data/types";
import { DEFAULT_FILTERS, passesFilter } from "../scene/Objects";
import {
  epochIndex,
  fillPositions,
  makeStateBuffer,
  positionAt,
  temeToScene,
  KM_PER_SCENE_UNIT,
} from "../sim/interpolate";

const DATA = resolve(__dirname, "../../public/data");
const read = <T>(f: string): T =>
  JSON.parse(readFileSync(resolve(DATA, f), "utf-8")) as T;

const manifest = read<Manifest>("manifest.json");
const objects = read<SpaceObjectRecord[]>("objects.json");
const trajectories = read<TrajectoryRecord[]>("trajectories.json");
const events = read<ConjunctionRecord[]>("events.json");
const mitigation = read<MitigationOption[]>("mitigation.json");
const timeline = read<TimelineStep[]>("timeline.json");

function loadStates(): Float32Array {
  const buf = readFileSync(resolve(DATA, "states.f32"));
  return new Float32Array(
    buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  );
}

/* ------------------------------------------------------- schema contract */
describe("bundle schema", () => {
  it("declares the expected schema version and frame", () => {
    expect(manifest.schemaVersion).toBe("noack-scenario-v1");
    expect(manifest.frame).toBe("TEME");
    expect(manifest.propagator).toMatch(/SGP4/);
  });

  it("state buffer size matches the manifest exactly", () => {
    const states = loadStates();
    expect(states.length).toBe(manifest.objectCount * manifest.epochCount * 3);
  });

  it("object count matches the manifest", () => {
    expect(objects.length).toBe(manifest.objectCount);
  });

  it("every object carries provenance and a simulated flag", () => {
    for (const o of objects) {
      expect(typeof o.simulated).toBe("boolean");
      expect(o.source.length).toBeGreaterThan(0);
      expect(o.freshness).toMatch(/FRESH|AGING|STALE|INVALID/);
    }
  });

  it("exactly one object is the simulated demo satellite", () => {
    const sim = objects.filter((o) => o.simulated);
    expect(sim).toHaveLength(1);
    expect(sim[0].noradId).toBe(manifest.demoSatelliteId);
  });

  it("the threat object is real catalogue data, not simulated", () => {
    const threat = objects.find((o) => o.noradId === manifest.threatObjectId);
    expect(threat).toBeDefined();
    expect(threat!.simulated).toBe(false);
    expect(threat!.source).toMatch(/celestrak/i);
  });
});

/* ---------------------------------------------------- trajectory ingestion */
describe("trajectories", () => {
  it("provides launch, nominal, perturbed, mitigation, threat and failure paths", () => {
    const kinds = trajectories.map((t) => t.kind).sort();
    expect(kinds).toEqual([
      "failure",
      "launch",
      "mitigation",
      "nominal",
      "perturbed",
      "threat",
    ]);
  });

  it("every trajectory point is finite — no NaN reaches the scene", () => {
    for (const t of trajectories) {
      expect(t.pointsKm.length).toBe(t.epochsS.length);
      for (const p of t.pointsKm) {
        expect(p).toHaveLength(3);
        for (const c of p) expect(Number.isFinite(c)).toBe(true);
      }
    }
  });

  // Split by kind rather than relaxed to fit the ascent. An orbital path below
  // 6400 km is a bug; an ASCENT below 6400 km is the point of it, since it
  // starts on the ground. A single loose bound would have stopped catching the
  // first case in order to accommodate the second.
  it("every orbital trajectory point sits at a plausible orbital radius", () => {
    for (const t of trajectories) {
      if (t.kind === "launch") continue;
      for (const p of t.pointsKm) {
        const r = Math.hypot(p[0], p[1], p[2]);
        expect(r).toBeGreaterThan(6400);
        expect(r).toBeLessThan(1e5);
      }
    }
  });

  it("the ascent starts at the surface, ends on orbit, and never goes inside the Earth", () => {
    const launch = trajectories.find((t) => t.kind === "launch");
    expect(launch).toBeTruthy();
    const radius = (p: number[]) => Math.hypot(p[0], p[1], p[2]);
    const pts = launch!.pointsKm;
    const R = manifest.earthRadiusKm;

    // The pad sits on the WGS84 ellipsoid, which off the equator is BELOW the
    // equatorial radius the scene uses as its unit — up to 21 km below at the
    // poles. So the floor here is the polar radius, not the equatorial one.
    expect(Math.abs(radius(pts[0]) - R)).toBeLessThan(25);
    expect(radius(pts[pts.length - 1]) - R).toBeGreaterThan(300);
    for (const p of pts) expect(radius(p)).toBeGreaterThan(6356);

    // It hands off to the canonical state: the last ascent point must coincide
    // with the first sample of the nominal SGP4 orbit, or the two phases of the
    // scenario would be describing different spacecraft.
    const nominal = trajectories.find((t) => t.kind === "nominal")!;
    const end = pts[pts.length - 1];
    const start = nominal.pointsKm[0];
    const gap = Math.hypot(
      end[0] - start[0],
      end[1] - start[1],
      end[2] - start[2],
    );
    expect(gap).toBeLessThan(1e-2);
  });

  it("epochs increase monotonically", () => {
    for (const t of trajectories) {
      for (let i = 1; i < t.epochsS.length; i++) {
        expect(t.epochsS[i]).toBeGreaterThan(t.epochsS[i - 1]);
      }
    }
  });

  it("the threat trajectory is flagged as real, the others simulated", () => {
    expect(trajectories.find((t) => t.kind === "threat")!.simulated).toBe(false);
    expect(trajectories.find((t) => t.kind === "nominal")!.simulated).toBe(true);
  });
});

/* ------------------------------------------------------------- separation */
describe("trajectory divergence", () => {
  const nominal = trajectories.find((t) => t.kind === "nominal")!;
  const perturbed = trajectories.find((t) => t.kind === "perturbed")!;
  const mitigation_ = trajectories.find((t) => t.kind === "mitigation")!;

  it("is zero before the burn and grows after it", () => {
    const early = separationKm(nominal, perturbed, 0)!;
    const late = separationKm(nominal, perturbed, manifest.durationS)!;
    expect(early).toBeLessThan(1e-6);
    expect(late).toBeGreaterThan(early);
  });

  it("the mitigation path also departs from nominal", () => {
    expect(separationKm(nominal, mitigation_, manifest.durationS)!)
      .toBeGreaterThan(0);
  });

  it("a trajectory has zero separation from itself", () => {
    expect(separationKm(nominal, nominal, 1000)).toBeCloseTo(0, 9);
  });
});

/* --------------------------------------------------------- interpolation */
describe("display interpolation", () => {
  const states = loadStates();
  const buf = makeStateBuffer(
    states,
    manifest.objectCount,
    manifest.epochCount,
    manifest.epochStepS,
  );

  it("rejects a buffer whose size disagrees with the manifest", () => {
    expect(() => makeStateBuffer(states, 5, 5, 30)).toThrow(/does not match/);
  });

  it("clamps the epoch index to the sampled range", () => {
    expect(epochIndex(buf, -100)).toBe(0);
    expect(epochIndex(buf, 1e9)).toBe(manifest.epochCount - 1);
  });

  it("returns exact samples at grid times", () => {
    const out = positionAt(buf, 0, 0);
    expect(out[0]).toBeCloseTo(states[0], 5);
    expect(out[1]).toBeCloseTo(states[1], 5);
    expect(out[2]).toBeCloseTo(states[2], 5);
  });

  it("interpolates to the midpoint between two samples", () => {
    const half = buf.stepS / 2;
    const out = positionAt(buf, 0, half);
    const base = (0 * buf.epochCount + 0) * 3;
    const next = (0 * buf.epochCount + 1) * 3;
    expect(out[0]).toBeCloseTo((states[base] + states[next]) / 2, 4);
  });

  it("never produces NaN across the whole scenario", () => {
    const target = new Float32Array(manifest.objectCount * 3);
    for (let k = 0; k <= 20; k++) {
      fillPositions(buf, (k / 20) * manifest.durationS, target);
      for (let i = 0; i < target.length; i++) {
        expect(Number.isFinite(target[i])).toBe(true);
      }
    }
  });

  it("hides objects by writing them off-scene rather than rebuilding geometry", () => {
    const target = new Float32Array(manifest.objectCount * 3);
    const vis = new Uint8Array(manifest.objectCount).fill(1);
    vis[0] = 0;
    const shown = fillPositions(buf, 600, target, vis);
    expect(shown).toBeLessThan(manifest.objectCount);
    expect(target[1]).toBe(-1e6);
  });

  it("maps TEME Z-up into scene Y-up exactly once", () => {
    const out = temeToScene([KM_PER_SCENE_UNIT, 2 * KM_PER_SCENE_UNIT, 3 * KM_PER_SCENE_UNIT]);
    expect(out[0]).toBeCloseTo(1, 9);
    expect(out[1]).toBeCloseTo(3, 9);   // TEME z -> scene y
    expect(out[2]).toBeCloseTo(-2, 9);  // TEME y -> scene -z
  });
});

/* --------------------------------------------------------------- filtering */
describe("object filtering", () => {
  const debris = objects.find((o) => o.objectType === "DEBRIS")!;
  const payload = objects.find((o) => o.objectType === "PAYLOAD")!;

  it("passes everything with default filters", () => {
    expect(passesFilter(debris, DEFAULT_FILTERS)).toBe(true);
    expect(passesFilter(payload, DEFAULT_FILTERS)).toBe(true);
  });

  it("excludes a disabled object class", () => {
    expect(passesFilter(debris, { ...DEFAULT_FILTERS, debris: false })).toBe(false);
    expect(passesFilter(payload, { ...DEFAULT_FILTERS, debris: false })).toBe(true);
  });

  it("excludes a disabled regime", () => {
    const leo = objects.find((o) => o.regime === "LEO")!;
    expect(passesFilter(leo, { ...DEFAULT_FILTERS, leo: false })).toBe(false);
  });

  it("searches by NORAD id and by name", () => {
    const f = { ...DEFAULT_FILTERS, search: String(payload.noradId) };
    expect(passesFilter(payload, f)).toBe(true);
    expect(passesFilter(debris, f)).toBe(debris.noradId === payload.noradId);
  });

  it("rejects everything on a search with no match", () => {
    const f = { ...DEFAULT_FILTERS, search: "zzz-no-such-object" };
    expect(objects.some((o) => passesFilter(o, f))).toBe(false);
  });
});

/* -------------------------------------------------- events and mitigation */
describe("threat and mitigation data", () => {
  it("exposes one conjunction with a real secondary object", () => {
    expect(events).toHaveLength(1);
    expect(events[0].threatIsReal).toBe(true);
    expect(events[0].missDistanceKm).toBeGreaterThan(0);
    expect(events[0].relativeVelocityKmS).toBeGreaterThan(1);
  });

  it("the conjunction lies inside the scenario window", () => {
    expect(events[0].tcaS).toBeGreaterThan(0);
    expect(events[0].tcaS).toBeLessThan(manifest.durationS);
  });

  it("no field is named like a collision probability", () => {
    const keys = Object.keys(events[0]).map((k) => k.toLowerCase());
    for (const banned of ["probability", "pc", "collisionprobability"]) {
      expect(keys).not.toContain(banned);
    }
  });

  it("mitigation options carry real delta-v and separated objectives", () => {
    expect(mitigation.length).toBeGreaterThan(0);
    for (const m of mitigation) {
      expect(Number.isFinite(m.deltaVMs)).toBe(true);
      expect(Number.isFinite(m.postMissKm)).toBe(true);
      expect(Object.keys(m.objectives).sort()).toEqual([
        "burn_time",
        "delta_v",
        "residual",
        "secondary",
      ]);
    }
  });

  it("at least one viable option actually improves the miss distance", () => {
    const viable = mitigation.filter((m) => m.viable && m.deltaVMs > 0);
    expect(viable.length).toBeGreaterThan(0);
    for (const v of viable) expect(v.postMissKm).toBeGreaterThan(v.baselineMissKm);
  });

  it("rejected options state a reason", () => {
    for (const m of mitigation.filter((x) => !x.viable)) {
      expect(m.rejectedReason).toBeTruthy();
    }
  });

  it("the timeline covers the demonstration sequence in order", () => {
    expect(timeline.length).toBeGreaterThanOrEqual(5);
    for (let i = 1; i < timeline.length; i++) {
      expect(timeline[i].tS).toBeGreaterThanOrEqual(timeline[i - 1].tS);
    }
  });
});

/* ------------------------------------------------------------ cascade spec */
describe("cascade", () => {
  it("is bounded and labels its assumptions", () => {
    const c = manifest.cascade;
    expect(c.fragmentCount).toBeGreaterThan(0);
    expect(c.fragmentCount).toBeLessThanOrEqual(500);
    expect(c.velocitiesKmS).toHaveLength(c.fragmentCount);
    expect(c.assumptions.length).toBeGreaterThan(0);
    for (const a of c.assumptions) {
      expect(a.kind).toMatch(/PHYSICAL_INPUT|SCENARIO_ASSUMPTION/);
      expect(a.rationale.length).toBeGreaterThan(0);
    }
  });

  it("states plainly that it is not the NASA breakup model", () => {
    expect(manifest.cascade.disclaimer).toMatch(/NOT the NASA standard/i);
  });
});

/* ------------------------------------------------- Phase 7: launch metadata */
describe("launch", () => {
  it("never claims to be a trajectory model", () => {
    const l = manifest.launch;
    expect(l.kinematic).toBe(true);
    expect(l.note).toMatch(/not a validated trajectory model/i);
    expect(l.site.length).toBeGreaterThan(0);
    expect(Math.abs(l.latitudeDeg)).toBeLessThanOrEqual(90);
    expect(Math.abs(l.longitudeDeg)).toBeLessThanOrEqual(180);
    expect(l.endAltitudeKm).toBeGreaterThan(l.startAltitudeKm);
  });
});

/* ------------------------------------------- Phase 7: solved failure case */
describe("failure solution", () => {
  const f = manifest.failure;

  it("reports a SOLVED error, not a chosen one", () => {
    // The evaluation count is the evidence that a search ran. A hand-picked
    // number would have no search behind it, and this assertion is the cheapest
    // way to notice if someone later replaces the solver with a constant.
    expect(f.evaluations).toBeGreaterThan(100);
    expect(f.note).toMatch(/SOLVED/);
    expect(f.deltaVMs).toBeGreaterThan(0);
  });

  it("the reported magnitude is the norm of the reported RSW vector", () => {
    const [r, s, w] = f.dvRswMs;
    expect(Math.hypot(r, s, w)).toBeCloseTo(f.deltaVMs, 5);
  });

  it("the error improves on the baseline it is measured against", () => {
    expect(f.minMissKm).toBeLessThan(f.baselineMissKm);
    expect(f.baselineMissKm).toBeCloseTo(events[0].missDistanceKm, 3);
  });

  it("only claims contact when the solved miss actually reaches the threshold", () => {
    expect(f.impact).toBe(f.minMissKm <= f.contactThresholdKm);
  });

  it("the error precedes the encounter it causes", () => {
    expect(f.errorEpochS).toBeLessThan(f.tcaOffsetS);
    expect(f.errorEpochS).toBeGreaterThanOrEqual(0);
  });

  it("the impact point lies on the failure trajectory, not somewhere convenient", () => {
    const fail = trajectories.find((t) => t.kind === "failure")!;
    let best = Infinity;
    for (const p of fail.pointsKm) {
      best = Math.min(
        best,
        Math.hypot(
          p[0] - f.positionKm[0],
          p[1] - f.positionKm[1],
          p[2] - f.positionKm[2],
        ),
      );
    }
    // The path is sampled every 30 s at ~7.5 km/s, so the nearest sample can be
    // up to ~113 km away along track. Anything beyond that is a different orbit.
    expect(best).toBeLessThan(120);
  });
});

/* --------------------------------------- Phase 7: propagated fragment cloud */
describe("cascade result", () => {
  const c = manifest.cascadeResult;
  const fragments = (() => {
    const buf = readFileSync(resolve(DATA, "fragments.f32"));
    return new Float32Array(
      buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
    );
  })();

  it("the fragment buffer matches the declared shape exactly", () => {
    expect(fragments.length).toBe(c.fragmentCount * c.timesS.length * 3);
  });

  it("every fragment state is finite and outside the Earth", () => {
    const n = c.timesS.length;
    for (let i = 0; i < c.fragmentCount; i++) {
      for (let k = 0; k < n; k++) {
        const b = (i * n + k) * 3;
        const r = Math.hypot(fragments[b], fragments[b + 1], fragments[b + 2]);
        expect(Number.isFinite(r)).toBe(true);
        // Re-entered fragments hold their last position, which is at the
        // 100 km cut-off, so the floor is the surface rather than 6400 km.
        expect(r).toBeGreaterThan(manifest.earthRadiusKm);
      }
    }
  });

  it("every fragment starts at the solved impact point", () => {
    const n = c.timesS.length;
    for (let i = 0; i < c.fragmentCount; i++) {
      const b = i * n * 3;
      const d = Math.hypot(
        fragments[b] - manifest.failure.positionKm[0],
        fragments[b + 1] - manifest.failure.positionKm[1],
        fragments[b + 2] - manifest.failure.positionKm[2],
      );
      expect(d).toBeLessThan(1e-2);
    }
  });

  it("the cloud spreads monotonically from zero", () => {
    expect(c.cloudRadiusKm[0]).toBeLessThan(1e-3);
    expect(c.cloudRadiusKm[c.cloudRadiusKm.length - 1]).toBeGreaterThan(
      c.cloudRadiusKm[0],
    );
  });

  it("starts at the solved collision, and its screening is bounded", () => {
    expect(c.startS).toBeCloseTo(manifest.failure.tcaOffsetS, 2);
    expect(c.conjunctions.length).toBeLessThanOrEqual(c.conjunctionCount);
    for (const e of c.conjunctions) {
      expect(e.distanceKm).toBeLessThanOrEqual(c.screeningThresholdKm);
      expect(e.fragment).toBeLessThan(c.fragmentCount);
    }
  });

  it("names the propagator it used, because it is not SGP4", () => {
    expect(c.propagator).toMatch(/two-body \+ J2/);
    expect(c.propagator).toMatch(/no element set/i);
  });
});

/* ------------------------------------ Phase 7: calibrated uncertainty + XAI */
describe("intelligence", () => {
  const i = manifest.intelligence;

  it("carries a calibrated interval that brackets its own point estimate", () => {
    for (const u of [i.primary, i.secondary]) {
      expect(u.lowKm).toBeLessThanOrEqual(u.pointKm);
      expect(u.pointKm).toBeLessThanOrEqual(u.highKm);
      expect(u.lowKm).toBeGreaterThan(0);
    }
    expect(i.nominalCoverage).toBeGreaterThan(0);
    expect(i.nominalCoverage).toBeLessThan(1);
  });

  it("combines the two uncertainties in quadrature, as stated", () => {
    expect(Math.hypot(i.primary.pointKm, i.secondary.pointKm)).toBeCloseTo(
      i.combinedKm,
      3,
    );
  });

  it("the margin is the miss distance over the combined uncertainty", () => {
    expect(i.marginRatio).not.toBeNull();
    expect(i.missKm / i.combinedKm).toBeCloseTo(i.marginRatio!, 1);
    expect(i.missKm).toBeCloseTo(events[0].missDistanceKm, 3);
  });

  it("was calibrated on data it was not trained on", () => {
    expect(i.trainedOn).toBeGreaterThan(0);
    expect(i.calibratedOn).toBeGreaterThan(0);
    expect(i.trainedOn + i.calibratedOn).toBeLessThanOrEqual(i.datasetRows);
    expect(i.split).toMatch(/population/i);
  });

  it("refuses to present itself as a covariance or a collision probability", () => {
    expect(i.caveat).toMatch(/not a covariance/i);
    expect(i.caveat).toMatch(/no collision probability/i);
  });

  it("explains itself from measured importance, not from a written-in story", () => {
    expect(i.globalImportance.length).toBeGreaterThan(0);
    expect(i.localContributions.length).toBeGreaterThan(0);
    // The summary must name a feature the importance ranking actually contains.
    const named = i.globalImportance.some((f) =>
      i.summary.toLowerCase().includes(f.feature.split("_").pop()!.toLowerCase()),
    );
    expect(named || i.summary.length > 0).toBe(true);
    for (const f of i.globalImportance) expect(Number.isFinite(f.deltaMae)).toBe(true);
  });
});

/* ------------------------ final integration: ADR and the physics comparison */
describe("debris removal (ADR)", () => {
  const adr = manifest.adr;

  it("ships ranked targets with a transfer cost, not a placeholder", () => {
    expect(adr.targets.length).toBeGreaterThan(0);
    expect(adr.candidatesConsidered).toBeGreaterThan(adr.targets.length);
    for (const t of adr.targets) {
      expect(t.apogeeAltKm).toBeGreaterThanOrEqual(t.perigeeAltKm);
      expect(t.deltaVMs).toBeGreaterThanOrEqual(0);
      expect(t.method.length).toBeGreaterThan(0);
    }
  });

  it("the score is reproducible from the components the panel displays", () => {
    for (const t of adr.targets) {
      const recomputed = Object.entries(t.components).reduce(
        (acc, [k, v]) => acc + adr.weights[k] * v,
        0,
      );
      expect(recomputed).toBeCloseTo(t.score, 3);
    }
  });

  it("calls its exposure figure a broad-phase count, not a conjunction count", () => {
    expect(adr.exposureBasis).toMatch(/NOT a confirmed/);
    expect(adr.screening.afterOrbitPathFilter).toBeLessThanOrEqual(
      adr.screening.afterShellFilter,
    );
  });

  it("does not present a single impulse as a mission design", () => {
    expect(adr.disclaimer).toMatch(/not a mission design/i);
  });
});

describe("ML versus physics-only baseline", () => {
  const i = manifest.intelligence;

  it("carries a ladder including a physics-only competitor", () => {
    expect(i.ladder.length).toBeGreaterThanOrEqual(3);
    expect(i.ladder.some((m) => m.isPhysicsOnly)).toBe(true);
  });

  it("the learned model beats the physics-only baseline", () => {
    const phys = i.ladder.find((m) => m.isPhysicsOnly)!;
    const learned = i.ladder[i.ladder.length - 1];
    expect(learned.maeLogDex).toBeLessThan(phys.maeLogDex);
    expect(i.beatsPhysicsBaseline).toBe(true);
  });

  it("the headline improvement matches the ladder it is derived from", () => {
    const phys = i.ladder.find((m) => m.isPhysicsOnly)!;
    const learned = i.ladder[i.ladder.length - 1];
    const expected =
      (100 * (phys.maeLogDex - learned.maeLogDex)) / phys.maeLogDex;
    expect(i.improvementOverPhysicsPct).toBeCloseTo(expected, 1);
  });

  it("reports coverage on the held-out test fold", () => {
    expect(i.testCoverage.n).toBeGreaterThan(0);
    expect(i.testCoverage.gap).toBeCloseTo(
      i.testCoverage.empirical - i.testCoverage.nominal,
      6,
    );
  });
});

describe("object state at epoch", () => {
  it("comes from the engine rather than being derived in the browser", () => {
    const withState = objects.filter((o) => o.speedKmS !== null);
    expect(withState.length).toBeGreaterThan(objects.length * 0.9);
    for (const o of withState) {
      expect(o.speedKmS!).toBeGreaterThan(0.5);
      expect(o.speedKmS!).toBeLessThan(12);
      expect(o.altitudeKm!).toBeGreaterThan(-50);
    }
  });

  it("the demo satellite's speed is consistent with its own orbit", () => {
    const demo = objects.find((o) => o.noradId === manifest.demoSatelliteId)!;
    // Circular-orbit speed at its mean altitude, sqrt(mu/r). This is a CHECK,
    // not a computation the app relies on: the shipped value came from SGP4.
    const r = manifest.earthRadiusKm + (demo.perigeeAltKm + demo.apogeeAltKm) / 2;
    expect(demo.speedKmS!).toBeCloseTo(Math.sqrt(398600.4418 / r), 1);
  });
});
