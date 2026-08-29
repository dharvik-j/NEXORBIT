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
  it("provides nominal, perturbed, mitigation and threat paths", () => {
    const kinds = trajectories.map((t) => t.kind).sort();
    expect(kinds).toEqual(["mitigation", "nominal", "perturbed", "threat"]);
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

  it("every trajectory point sits at a plausible orbital radius", () => {
    for (const t of trajectories) {
      for (const p of t.pointsKm) {
        const r = Math.hypot(p[0], p[1], p[2]);
        expect(r).toBeGreaterThan(6400);
        expect(r).toBeLessThan(1e5);
      }
    }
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
