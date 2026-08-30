/**
 * Mission Demo — state machine, determinism, and the no-fake-AI contract.
 *
 * The demo's whole claim is that it is a PRESENTATION layer: it shows numbers
 * the engine produced and computes none of its own. That claim is only worth
 * anything if something checks it, so most of what follows compares what the
 * script would put on screen against the bundle it came from.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import {
  buildMission,
  indexOf,
  missionDurationMs,
  ML_STAGES,
  rateFor,
  requiresJump,
  scenarioTimeAt,
  togglesFor,
  type DemoStateId,
} from "../demo/mission";
import { routeFromHash, ROUTES } from "../routes";
import type { ScenarioBundle } from "../data/types";

const DATA = resolve(__dirname, "../../public/data");
const read = <T>(f: string): T =>
  JSON.parse(readFileSync(resolve(DATA, f), "utf-8")) as T;

function loadBundle(): ScenarioBundle {
  const states = readFileSync(resolve(DATA, "states.f32"));
  const fragments = readFileSync(resolve(DATA, "fragments.f32"));
  return {
    manifest: read("manifest.json"),
    objects: read("objects.json"),
    trajectories: read("trajectories.json"),
    events: read("events.json"),
    mitigation: read("mitigation.json"),
    timeline: read("timeline.json"),
    states: new Float32Array(
      states.buffer.slice(states.byteOffset, states.byteOffset + states.byteLength),
    ),
    fragments: new Float32Array(
      fragments.buffer.slice(
        fragments.byteOffset,
        fragments.byteOffset + fragments.byteLength,
      ),
    ),
  } as ScenarioBundle;
}

const bundle = loadBundle();
const mission = buildMission(bundle);

/* ------------------------------------------------------------------ routing */
describe("routing", () => {
  it("resolves the two modes and defaults to Engineering", () => {
    expect(routeFromHash("#/demo")).toBe("demo");
    expect(routeFromHash("#/demo/")).toBe("demo");
    expect(routeFromHash("#/")).toBe("engineering");
    expect(routeFromHash("")).toBe("engineering");
    expect(routeFromHash("#/anything-else")).toBe("engineering");
  });

  it("Engineering Mode is reachable, so the demo never traps the user", () => {
    expect(ROUTES.engineering).toBe("#/");
    expect(ROUTES.demo).toBe("#/demo");
  });
});

/* ----------------------------------------------------------- state machine */
describe("demo state machine", () => {
  // Running order, not the order the beats are written in. LAUNCH moved to the
  // front when the clock became rate-driven: the ascent occupies T-600..T+0, so
  // opening with observation meant running the clock backwards to reach the pad
  // and teleporting every object on that transition. The monotonicity tests
  // below are what actually pin this; this list just records the result.
  const EXPECTED: DemoStateId[] = [
    "LAUNCH",
    "OBSERVE",
    "ML_ANALYSIS",
    "CRUISE",
    "ERROR_INJECTION",
    "DIVERGENCE",
    "CONJUNCTION",
    "COLLISION",
    "CASCADE",
    "REWIND",
    "CORRECTED_ANALYSIS",
    "MITIGATION",
    "SAFE_ORBIT",
    "COMPLETE",
  ];

  it("runs the full mission arc in order", () => {
    expect(mission.map((s) => s.id)).toEqual(EXPECTED);
  });

  it("every state links to the next, and only the last terminates", () => {
    for (let i = 0; i < mission.length - 1; i++) {
      expect(mission[i].next).toBe(mission[i + 1].id);
    }
    expect(mission[mission.length - 1].next).toBeNull();
  });

  it("terminates — the cascade does not run forever", () => {
    // Following `next` from the start must reach a null in at most one pass.
    let seen = 0;
    let cur = mission[0];
    const visited = new Set<DemoStateId>();
    while (cur.next && seen < 100) {
      expect(visited.has(cur.id)).toBe(false); // no cycles
      visited.add(cur.id);
      cur = mission[indexOf(mission, cur.next)];
      seen++;
    }
    expect(cur.next).toBeNull();
    expect(seen).toBe(mission.length - 1);
  });

  it("has a bounded total runtime", () => {
    const ms = missionDurationMs(mission);
    expect(ms).toBeGreaterThan(60_000);
    expect(ms).toBeLessThan(300_000);
  });

  it("every beat carries all three narrative layers", () => {
    for (const s of mission) {
      expect(s.narrative.what.length).toBeGreaterThan(0);
      expect(s.narrative.why.length).toBeGreaterThan(0);
      expect(Array.isArray(s.narrative.how)).toBe(true);
    }
  });
});

/* ------------------------------------------------------------- determinism */
describe("deterministic reset", () => {
  it("scenario time at a given progress is a pure function of the state", () => {
    for (const s of mission) {
      expect(scenarioTimeAt(s, 0)).toBe(s.from);
      expect(scenarioTimeAt(s, 1)).toBe(s.to);
      // Called twice, same answer. No hidden clock, no randomness.
      expect(scenarioTimeAt(s, 0.37)).toBe(scenarioTimeAt(s, 0.37));
    }
  });

  it("progress is clamped, so a late frame cannot overshoot the beat", () => {
    const s = mission[0];
    expect(scenarioTimeAt(s, -5)).toBe(s.from);
    expect(scenarioTimeAt(s, 99)).toBe(s.to);
  });

  it("rebuilding the mission from the same bundle gives an identical script", () => {
    const again = buildMission(bundle);
    expect(JSON.stringify(again)).toBe(JSON.stringify(mission));
  });

  it("REWIND returns to a clean pre-error state", () => {
    const rewind = mission[indexOf(mission, "REWIND")];
    const error = mission[indexOf(mission, "ERROR_INJECTION")];
    expect(rewind.from).toBeLessThan(error.from);
    expect(rewind.from).toBe(0);
    // And it must not leave the failure path or the debris on screen.
    const t = togglesFor(rewind);
    expect(t.failure).toBe(false);
    expect(t.cascade).toBe(false);
  });
});

/* -------------------------------------------- no fake AI, no fake anything */
describe("every displayed number comes from the bundle", () => {
  const m = bundle.manifest;

  it("the ML beat quotes the actual model output", () => {
    const s = mission[indexOf(mission, "ML_ANALYSIS")];
    const how = Object.fromEntries(s.narrative.how.map((r) => [r.k, r.v]));
    expect(how["Predicted residual"]).toBe(
      `${m.intelligence.primary.pointKm.toFixed(4)} km`,
    );
    expect(how["Target"]).toBe(m.intelligence.target);
    expect(how["Model"]).toBe(m.intelligence.model);
    expect(how["Trained on"]).toContain(
      m.intelligence.trainedOn.toLocaleString(),
    );
  });

  it("the error beat quotes the SOLVED delta-v, component by component", () => {
    const s = mission[indexOf(mission, "ERROR_INJECTION")];
    const how = Object.fromEntries(s.narrative.how.map((r) => [r.k, r.v]));
    expect(how["Magnitude"]).toBe(`${m.failure.deltaVMs.toFixed(4)} m/s`);
    expect(how["Search"]).toContain(m.failure.evaluations.toLocaleString());
    expect(s.from).toBe(m.failure.errorEpochS);
  });

  it("the conjunction beat quotes the real threat factors", () => {
    const s = mission[indexOf(mission, "CONJUNCTION")];
    const how = Object.fromEntries(s.narrative.how.map((r) => [r.k, r.v]));
    expect(how["Screening risk"]).toBe(m.threat.screeningRisk.toFixed(5));
    expect(how["  proximity"]).toBe(m.threat.factors.proximity.toFixed(3));
    expect(how["  uncertainty"]).toBe(m.threat.factors.uncertainty.toFixed(3));
    expect(how["Miss distance"]).toBe(
      `${m.threat.inputs.missDistanceKm.toFixed(3)} km`,
    );
  });

  it("the collision beat only claims contact when the engine did", () => {
    const s = mission[indexOf(mission, "COLLISION")];
    const how = Object.fromEntries(s.narrative.how.map((r) => [r.k, r.v]));
    expect(how["Verdict"]).toBe(m.failure.impact ? "IMPACT" : "NEAR MISS");
    expect(how["Miss with error"]).toBe(`${m.failure.minMissKm.toFixed(4)} km`);
    if (!m.failure.impact) {
      expect(s.narrative.what).toMatch(/no collision is claimed/i);
    }
  });

  it("the mitigation beat quotes the selected option and says it was re-screened", () => {
    const s = mission[indexOf(mission, "MITIGATION")];
    const chosen =
      bundle.mitigation.find((o) => o.selected) ??
      bundle.mitigation.find((o) => o.viable && o.deltaVMs > 0);
    expect(chosen).toBeTruthy();
    const how = Object.fromEntries(s.narrative.how.map((r) => [r.k, r.v]));
    expect(how["Delta-v"]).toBe(`${chosen!.deltaVMs.toFixed(4)} m/s`);
    expect(how["Miss after"]).toBe(`${chosen!.postMissKm.toFixed(3)} km`);
    expect(how["Secondary risk"]).toMatch(/RE-SCREENED/);
  });

  it("the cascade beat quotes the real fragment count and screening result", () => {
    const s = mission[indexOf(mission, "CASCADE")];
    const how = Object.fromEntries(s.narrative.how.map((r) => [r.k, r.v]));
    expect(how["Fragments"]).toBe(String(m.cascadeResult.fragmentCount));
    expect(how["New approaches"]).toContain(
      String(m.cascadeResult.conjunctionCount),
    );
    expect(how["Propagator"]).toBe(m.cascadeResult.propagator);
  });

  it("the ML stage list matches the pipeline the backend actually runs", () => {
    const ids = ML_STAGES.map((s) => s.id);
    expect(ids).toContain("FEATURES");
    expect(ids).toContain("MODEL");
    expect(ids).toContain("CALIBRATION");
    expect(ids).toContain("THREAT");
    // Physics must appear BEFORE the model: the ordering is the claim.
    expect(ids.indexOf("PROPAGATION")).toBeLessThan(ids.indexOf("MODEL"));
  });

  it("the feature vector shown is the real one, in model input order", () => {
    const i = bundle.manifest.intelligence;
    expect(i.featureVector.map((f) => f.name)).toEqual(i.featureNames);
    expect(i.featureVector.length).toBe(i.featureNames.length);
    for (const f of i.featureVector) expect(Number.isFinite(f.value)).toBe(true);
  });
});

/* ------------------------------------------------------- synthetic labelling */
describe("synthetic labelling", () => {
  it("every invented beat is flagged synthetic", () => {
    const mustBeSynthetic: DemoStateId[] = [
      "LAUNCH",
      "CRUISE",
      "ERROR_INJECTION",
      "DIVERGENCE",
      "CONJUNCTION",
      "COLLISION",
      "CASCADE",
      "MITIGATION",
      "SAFE_ORBIT",
    ];
    for (const id of mustBeSynthetic) {
      expect(mission[indexOf(mission, id)].synthetic).toBe(true);
    }
  });

  it("beats that only describe real catalogue work are not flagged synthetic", () => {
    expect(mission[indexOf(mission, "OBSERVE")].synthetic).toBe(false);
    expect(mission[indexOf(mission, "ML_ANALYSIS")].synthetic).toBe(false);
  });

  it("the collision beat says outright that it did not happen in space", () => {
    const s = mission[indexOf(mission, "COLLISION")];
    const joined = s.narrative.how.map((r) => r.v).join(" ");
    expect(joined).toMatch(/did not happen in space/i);
  });

  it("the launch beat refuses to call itself a trajectory model", () => {
    const s = mission[indexOf(mission, "LAUNCH")];
    expect(s.narrative.why).toMatch(/not a trajectory model/i);
    const joined = s.narrative.how.map((r) => r.v).join(" ");
    expect(joined).toMatch(/no thrust/i);
  });

  it("the cascade beat disclaims the NASA breakup model", () => {
    const s = mission[indexOf(mission, "CASCADE")];
    const joined = s.narrative.how.map((r) => `${r.k} ${r.v}`).join(" ");
    expect(joined).toMatch(/NASA standard breakup model/i);
  });

  it("no beat claims a collision probability", () => {
    const all = mission
      .map((s) => `${s.narrative.what} ${s.narrative.why}`)
      .join(" ")
      .toLowerCase();
    expect(all).not.toContain("collision probability");
    expect(all).not.toContain("probability of collision");
  });
});

/* ------------------------------------------------ scene layers per beat */
describe("scene composition", () => {
  it("the nominal path is visible whenever divergence is being shown", () => {
    for (const id of ["DIVERGENCE", "CONJUNCTION"] as DemoStateId[]) {
      const t = togglesFor(mission[indexOf(mission, id)]);
      expect(t.nominal || t.failure).toBe(true);
    }
  });

  it("debris only appears after the collision", () => {
    const cascadeAt = indexOf(mission, "CASCADE");
    mission.forEach((s, i) => {
      if (i < cascadeAt) expect(togglesFor(s).cascade).toBe(false);
    });
    expect(togglesFor(mission[cascadeAt]).cascade).toBe(true);
  });

  it("the corrected run shows the mitigation path, not the failure path", () => {
    const t = togglesFor(mission[indexOf(mission, "SAFE_ORBIT")]);
    expect(t.mitigation).toBe(true);
    expect(t.failure).toBe(false);
  });

  it("togglesFor is total — every layer is explicitly on or off", () => {
    for (const s of mission) {
      const t = togglesFor(s);
      for (const v of Object.values(t)) expect(typeof v).toBe("boolean");
      expect(Object.keys(t).sort()).toEqual([
        "cascade",
        "conjunction",
        "failure",
        "launch",
        "mitigation",
        "nominal",
        "perturbed",
        "threatOrbit",
      ]);
    }
  });
});

/* ----------------------------------- no duplicate engine, no duplicate model */
describe("the demo duplicates nothing", () => {
  const sources = ["mission.ts", "MissionDemo.tsx", "ImpactFlash.tsx"].map((f) =>
    readFileSync(resolve(__dirname, "../demo", f), "utf-8"),
  );
  const joined = sources.join("\n");

  // Naming SGP4 in a caption is required — the audience has to be told what
  // produced the positions. IMPLEMENTING it here would be the violation. So
  // these assertions look for imports and physical constants, not for the word:
  // an earlier version banned the string and failed on its own narration.
  const code = joined
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/\/\/.*$/gm, "")
    .replace(/"[^"]*"|'[^']*'|`[^`]*`/g, '""');

  it("imports no propagator and implements none", () => {
    expect(joined).not.toMatch(/from ["']sgp4["']/);
    expect(joined).not.toMatch(/import .*satellite\.js/);
    for (const banned of ["twoline2rv", "keplerian", "solveKepler", "meanAnomaly"]) {
      expect(code).not.toContain(banned);
    }
  });

  it("hard-codes no physical constants — it has no physics to do", () => {
    // mu, Earth radius, J2, sidereal rate. Any of these here would mean a
    // calculation had migrated out of the engine and into the slideshow.
    for (const constant of ["398600", "6378.137", "1.0826", "7.2921"]) {
      expect(code).not.toContain(constant);
    }
  });

  it("contains no model, training or inference code", () => {
    for (const banned of ["predict(", "fit(", "GradientBoost", "RandomForest"]) {
      expect(joined).not.toContain(banned);
    }
  });

  it("reuses the existing scene rather than a second renderer", () => {
    const page = sources[1];
    expect(page).toContain('from "../scene/Scene"');
    expect(page).toContain('from "../sim/interpolate"');
    // and does not construct its own Earth or object field
    expect(page).not.toContain("sphereGeometry");
    expect(page).not.toContain("BufferAttribute");
  });

  it("the impact flash is the only invented visual, and says so", () => {
    expect(sources[2]).toMatch(/purely visual/i);
    expect(sources[2]).toMatch(/represents nothing physical/i);
  });
});

/* ============================ real-time behaviour ========================= */

describe("the clock runs, it does not step", () => {
  it("only REWIND ever moves scenario time backwards", () => {
    // This is THE property that separates a simulation from a slideshow. Any
    // other backwards transition teleports every object in the scene.
    const jumps: string[] = [];
    for (let i = 1; i < mission.length; i++) {
      if (requiresJump(mission[i - 1], mission[i])) jumps.push(mission[i].id);
    }
    expect(jumps).toEqual(["REWIND"]);
  });

  it("beats hand over continuously — each starts where the last ended", () => {
    for (let i = 1; i < mission.length; i++) {
      if (mission[i].id === "REWIND") continue;
      expect(mission[i].from).toBeCloseTo(mission[i - 1].to, 6);
    }
  });

  it("every beat advances the world — none freezes the clock", () => {
    for (const s of mission) {
      expect(rateFor(s)).toBeGreaterThan(0);
    }
  });

  it("the final beat keeps running rather than ending on a still image", () => {
    const last = mission[mission.length - 1];
    expect(last.to).toBeGreaterThan(last.from);
    expect(last.durationMs).toBeGreaterThan(0);
  });

  it("rates are watchable, not blurs", () => {
    for (const s of mission) {
      // Anything past a few hundred x and objects jump visibly between frames.
      expect(rateFor(s)).toBeLessThan(400);
    }
  });

  it("the launch happens first, so the clock never runs backwards into it", () => {
    expect(mission[0].id).toBe("LAUNCH");
    expect(mission[0].from).toBeLessThan(0);
    expect(mission[0].to).toBe(0);
  });
});

describe("nothing is drawn over the Earth until it is asked for", () => {
  it("the opening beats carry no trajectory layers at all", () => {
    for (const id of ["OBSERVE", "ML_ANALYSIS"] as DemoStateId[]) {
      const t = togglesFor(mission[indexOf(mission, id)]);
      expect(Object.values(t).every((v) => v === false)).toBe(true);
    }
  });

  it("the predicted path appears only after the model has run", () => {
    const ml = indexOf(mission, "ML_ANALYSIS");
    const cruise = indexOf(mission, "CRUISE");
    expect(cruise).toBeGreaterThan(ml);
    expect(togglesFor(mission[ml]).nominal).toBe(false);
    expect(togglesFor(mission[cruise]).nominal).toBe(true);
  });
});

describe("lighting comes from a solar model, not from a filter", () => {
  it("the manifest carries a real unit sun vector", () => {
    const s = bundle.manifest.sunDirTeme;
    expect(s).toHaveLength(3);
    expect(Math.hypot(s[0], s[1], s[2])).toBeCloseTo(1, 9);
  });

  it("the sub-solar point is physically possible for the scenario date", () => {
    const [lat, lon] = bundle.manifest.subsolarPointDeg;
    // Late August: the Sun is north of the equator but past the solstice.
    expect(lat).toBeGreaterThan(0);
    expect(lat).toBeLessThan(23.44);
    expect(Math.abs(lon)).toBeLessThanOrEqual(180);
  });

  it("the sub-solar latitude agrees with the exported vector", () => {
    const [x, y, z] = bundle.manifest.sunDirTeme;
    const lat = (Math.asin(z / Math.hypot(x, y, z)) * 180) / Math.PI;
    expect(lat).toBeCloseTo(bundle.manifest.subsolarPointDeg[0], 3);
  });
});
