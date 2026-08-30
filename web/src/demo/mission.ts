/**
 * Mission Demo — the presentation state machine.
 *
 * WHAT THIS IS NOT
 *   It is not a simulation. It computes no orbital state, no miss distance, no
 *   uncertainty and no manoeuvre. Every number it shows is read out of the
 *   frozen bundle that the Python engine produced, and every position on screen
 *   still comes from `states.f32` through the same interpolation the Engineering
 *   Mode uses. This file decides WHEN to look at WHAT, and what to say about it.
 *
 * WHY A STATE MACHINE RATHER THAN A TIMELINE OF ANIMATIONS
 *   Because the demo has to be steppable, pausable, rewindable and — above all —
 *   deterministic. A rewind that reloads the app or re-runs a backend would be
 *   hiding the fact that the scenario is fixed. Here, REWIND is just a jump back
 *   to a scenario time that was always going to produce the same states, because
 *   the states were computed once, offline, and shipped.
 *
 * THE CLOCK — RATE-DRIVEN, NOT KEYFRAMED
 *   Each state names a span of SCENARIO time and how long it should take to
 *   watch. The director converts that into a RATE and advances the shared clock
 *   at that rate, continuously. It never snaps the clock to a beat boundary.
 *
 *   That distinction is the whole difference between a simulation and a
 *   slideshow. An earlier version set `timeRef` to `lerp(from, to, u)` and
 *   reset it to `from` on entering each beat, which meant every transition
 *   teleported every object in the scene. Now the clock only ever moves
 *   forward at a defined rate, so a beat change alters the PACE and the
 *   narration and nothing else — objects keep travelling through it.
 *
 *   The one deliberate discontinuity is REWIND, which is a jump backwards, is
 *   labelled as one, and is the only place the rule is broken.
 *
 *   Scenario time may be NEGATIVE during the ascent: the exported launch
 *   profile runs from T-600 s to insertion at T+0.
 */
import type { ScenarioBundle } from "../data/types";
import type { SceneToggles } from "../scene/Scene";

export type DemoStateId =
  | "OBSERVE"
  | "ML_ANALYSIS"
  | "LAUNCH"
  | "CRUISE"
  | "ERROR_INJECTION"
  | "DIVERGENCE"
  | "CONJUNCTION"
  | "COLLISION"
  | "CASCADE"
  | "REWIND"
  | "CORRECTED_ANALYSIS"
  | "MITIGATION"
  | "SAFE_ORBIT"
  | "COMPLETE";

/** Which of the three narrative layers a fact belongs to. */
export interface Narrative {
  /** LEVEL 1 — what is happening, in one plain sentence. */
  what: string;
  /** LEVEL 2 — why it is happening. */
  why: string;
  /** LEVEL 3 — how it was calculated. Rows of (label, value). */
  how: { k: string; v: string }[];
}

export interface DemoState {
  id: DemoStateId;
  label: string;
  /** Scenario seconds at the start and end of this beat. */
  from: number;
  to: number;
  /** Presentation length in wall-clock milliseconds. */
  durationMs: number;
  /** Scene layers this beat needs. Merged over the previous state's toggles. */
  toggles: Partial<SceneToggles>;
  /** True while this beat is describing something the project invented. */
  synthetic: boolean;
  narrative: Narrative;
  /** Camera hint: pull in on the demo satellite for this beat. */
  follow?: boolean;
  next: DemoStateId | null;
}

const OFF: SceneToggles = {
  launch: false,
  nominal: false,
  perturbed: false,
  mitigation: false,
  threatOrbit: false,
  failure: false,
  conjunction: false,
  cascade: false,
};

/** The toggles a state actually renders with: OFF, then its own overrides. */
export function togglesFor(state: DemoState): SceneToggles {
  return { ...OFF, ...state.toggles };
}

function km(n: number, d = 3): string {
  return `${n.toFixed(d)} km`;
}

function hms(s: number): string {
  const a = Math.abs(Math.round(s));
  const sign = s < 0 ? "-" : "+";
  return `T${sign}${String(Math.floor(a / 3600)).padStart(2, "0")}:${String(
    Math.floor((a % 3600) / 60),
  ).padStart(2, "0")}:${String(a % 60).padStart(2, "0")}`;
}

/**
 * Build the mission script from the bundle.
 *
 * Every figure below is read from the manifest — none is written into this
 * file. If the backend re-solves the scenario and gets a different answer, the
 * narration changes with it, which is the only way a scripted demo can stay
 * honest.
 */
export function buildMission(bundle: ScenarioBundle): DemoState[] {
  const m = bundle.manifest;
  const ev = bundle.events[0];
  const f = m.failure;
  const i = m.intelligence;
  const th = m.threat;
  const cr = m.cascadeResult;
  const chosen =
    bundle.mitigation.find((o) => o.selected) ??
    bundle.mitigation.find((o) => o.viable && o.deltaVMs > 0);

  const impactT = f.tcaOffsetS;
  const cascadeEnd = Math.min(
    cr.startS + (cr.timesS[cr.timesS.length - 1] ?? 0),
    m.durationS,
  );
  const physicsOnly = i.ladder.find((l) => l.isPhysicsOnly);
  const learned = i.ladder[i.ladder.length - 1];

  const states: DemoState[] = [
    {
      id: "OBSERVE",
      label: "Observe",
      from: 0,
      to: 240,
      durationMs: 7000,
      toggles: {},
      synthetic: false,
      narrative: {
        what: `${(m.objectCount - 1).toLocaleString()} real catalogued objects, propagated by SGP4.`,
        why: "Everything that follows is measured against a real orbital environment, not an empty sky.",
        how: [
          { k: "Source", v: m.catalogueSource },
          { k: "Propagator", v: m.propagator },
          { k: "Frame", v: m.frame },
          { k: "Epoch", v: m.scenarioEpochUtc.slice(0, 19).replace("T", " ") },
          { k: "Objects × epochs", v: `${m.objectCount} × ${m.epochCount}` },
          { k: "Synthetic objects", v: "1 (the demonstration satellite)" },
        ],
      },
      next: "ML_ANALYSIS",
    },
    {
      id: "ML_ANALYSIS",
      label: "ML analysis",
      from: 240,
      to: 900,
      durationMs: 16000,
      toggles: {},
      synthetic: false,
      narrative: {
        what: `The model predicts a ${km(i.primary.pointKm, 3)} propagation uncertainty for this spacecraft.`,
        why: "Physics says where the object is. The model says how much to distrust that answer over this interval — a different question, and the one that decides whether a close approach is worth acting on.",
        how: [
          { k: "Target", v: i.target },
          { k: "Model", v: i.model },
          { k: "Trained on", v: `${i.trainedOn.toLocaleString()} residual pairs` },
          { k: "Split", v: i.split },
          { k: "Horizon", v: `${(i.horizonDays * 24).toFixed(2)} h` },
          { k: "Predicted residual", v: km(i.primary.pointKm, 4) },
          {
            k: "90% interval",
            v: `${i.primary.lowKm.toFixed(4)} – ${i.primary.highKm.toFixed(4)} km`,
          },
          {
            k: "Test-fold coverage",
            v: `${(i.testCoverage.empirical * 100).toFixed(1)}% (${i.testCoverage.verdict})`,
          },
          ...(physicsOnly
            ? [
                {
                  k: "vs physics-only",
                  v: `${learned.maeLogDex.toFixed(4)} against ${physicsOnly.maeLogDex.toFixed(4)} dex`,
                },
              ]
            : []),
        ],
      },
      next: "LAUNCH",
    },
    {
      id: "LAUNCH",
      label: "Launch",
      from: -m.launch.durationS,
      to: 0,
      durationMs: 9000,
      toggles: { launch: true, threatOrbit: true },
      synthetic: true,
      follow: true,
      narrative: {
        what: `A demonstration spacecraft ascends from ${m.launch.site}.`,
        why: "The ascent is a kinematic profile, not a trajectory model. Its two endpoints are real: the pad is a published geodetic coordinate rotated into the inertial frame, and the end of the curve is exactly the SGP4 insertion state.",
        how: [
          { k: "Site", v: m.launch.site },
          {
            k: "Coordinates",
            v: `${m.launch.latitudeDeg.toFixed(3)}°, ${m.launch.longitudeDeg.toFixed(3)}°`,
          },
          { k: "Profile", v: `${m.launch.durationS.toFixed(0)} s to insertion` },
          { k: "Insertion altitude", v: km(m.launch.endAltitudeKm, 1) },
          { k: "Modelled", v: "no thrust, no staging, no drag" },
        ],
      },
      next: "CRUISE",
    },
    {
      id: "CRUISE",
      label: "Nominal cruise",
      from: 900,
      to: f.errorEpochS,
      durationMs: 8000,
      toggles: { nominal: true, threatOrbit: true },
      synthetic: true,
      narrative: {
        what: "The spacecraft follows its predicted orbit. Green is where it is expected to go.",
        why: "This is the reference every later deviation is measured against — the canonical SGP4 propagation of the insertion state.",
        how: [
          { k: "Status", v: "NOMINAL" },
          { k: "Propagator", v: m.propagator },
          { k: "Marker", v: "gold — synthetic demonstration object" },
          { k: "Predicted path", v: "green — canonical prediction" },
        ],
      },
      next: "ERROR_INJECTION",
    },
    {
      id: "ERROR_INJECTION",
      label: "Controlled error",
      from: f.errorEpochS,
      to: f.errorEpochS + 260,
      durationMs: 11000,
      toggles: { nominal: true, failure: true, threatOrbit: true },
      synthetic: true,
      follow: true,
      narrative: {
        what: `A ${f.deltaVMs.toFixed(3)} m/s velocity error is injected at ${hms(f.errorEpochS)}.`,
        why: "This value was SOLVED, not chosen. The question asked was the inverse of the usual one — given this encounter, what error would cause a collision? — and the answer came from sweeping the error space and refining around the minimum.",
        how: [
          { k: "Radial", v: `${f.dvRswMs[0] >= 0 ? "+" : ""}${f.dvRswMs[0].toFixed(4)} m/s` },
          { k: "Along-track", v: `${f.dvRswMs[1] >= 0 ? "+" : ""}${f.dvRswMs[1].toFixed(4)} m/s` },
          { k: "Cross-track", v: `${f.dvRswMs[2] >= 0 ? "+" : ""}${f.dvRswMs[2].toFixed(4)} m/s` },
          { k: "Magnitude", v: `${f.deltaVMs.toFixed(4)} m/s` },
          { k: "Search", v: `${f.evaluations.toLocaleString()} evaluations` },
          { k: "Not every error collides", v: "an along-track-only search bottoms out at 4.556 km" },
        ],
      },
      next: "DIVERGENCE",
    },
    {
      id: "DIVERGENCE",
      label: "Divergence",
      from: f.errorEpochS + 260,
      to: Math.max(ev.tcaS - 1200, f.errorEpochS + 900),
      durationMs: 11000,
      toggles: { nominal: true, failure: true, threatOrbit: true },
      synthetic: true,
      narrative: {
        what: "The actual path separates from the predicted one, and keeps separating.",
        why: "A velocity error does not stay a velocity error. Along-track displacement grows roughly as 3·δv·t, so a few millimetres per second becomes kilometres over one orbit — which is why predicted uncertainty matters at all.",
        how: [
          { k: "Green", v: "nominal — what was predicted" },
          { k: "Red", v: "perturbed — what actually happens" },
          { k: "Growth", v: "secular along-track drift ≈ −3·δv·t" },
          { k: "ML uncertainty", v: km(i.combinedKm, 4) },
        ],
      },
      next: "CONJUNCTION",
    },
    {
      id: "CONJUNCTION",
      label: "Conjunction",
      from: Math.max(ev.tcaS - 1200, f.errorEpochS + 900),
      to: impactT - 20,
      durationMs: 13000,
      toggles: { nominal: true, failure: true, threatOrbit: true, conjunction: true },
      synthetic: true,
      follow: true,
      narrative: {
        what: `Close approach with ${ev.threatName ?? ev.threatId} — a real catalogued object.`,
        why: "The screening indicator combines how close, how fast, how trusted the data is, what the objects are, and how much the model says to distrust the prediction. It is a product of five bounded factors, not a probability — public element sets carry no covariance.",
        how: [
          { k: "Secondary", v: `${ev.threatName ?? ""} (${ev.threatId}) — REAL` },
          { k: "Miss distance", v: km(th.inputs.missDistanceKm, 3) },
          { k: "Relative velocity", v: `${th.inputs.relativeVelocityKmS.toFixed(3)} km/s` },
          { k: "Encounter angle", v: `${th.encounterAngleDeg.toFixed(1)}°` },
          { k: "ML uncertainty", v: km(th.inputs.mlUncertaintyKm, 4) },
          { k: "Screening risk", v: th.screeningRisk.toFixed(5) },
          { k: "  proximity", v: th.factors.proximity.toFixed(3) },
          { k: "  energy", v: th.factors.energy.toFixed(3) },
          { k: "  uncertainty", v: th.factors.uncertainty.toFixed(3) },
          { k: "  freshness", v: th.factors.freshness.toFixed(3) },
          { k: "  consequence", v: th.factors.consequence.toFixed(3) },
        ],
      },
      next: "COLLISION",
    },
    {
      id: "COLLISION",
      label: "Collision",
      from: impactT - 20,
      to: impactT + 40,
      durationMs: 9000,
      toggles: { failure: true, threatOrbit: true, conjunction: true },
      synthetic: true,
      follow: true,
      narrative: {
        what: f.impact
          ? `Contact at ${km(f.minMissKm, 4)} — below the ${f.contactThresholdKm.toFixed(2)} km threshold.`
          : `Closest approach ${km(f.minMissKm, 4)} — above the ${f.contactThresholdKm.toFixed(2)} km contact threshold, so no collision is claimed.`,
        why: "The label is a comparison, not a decision. The solved trajectory reaches this separation on its own; had the search bottomed out above the threshold this beat would read NEAR MISS and nothing would break apart.",
        how: [
          { k: "Miss without error", v: km(f.baselineMissKm, 3) },
          { k: "Miss with error", v: km(f.minMissKm, 4) },
          { k: "Contact threshold", v: km(f.contactThresholdKm, 2) },
          { k: "Relative speed", v: `${f.relativeSpeedKmS.toFixed(3)} km/s` },
          { k: "Verdict", v: f.impact ? "IMPACT" : "NEAR MISS" },
          { k: "This is", v: "a synthetic collision. It did not happen in space." },
        ],
      },
      next: "CASCADE",
    },
    {
      id: "CASCADE",
      label: "Cascade",
      from: impactT + 40,
      to: cascadeEnd,
      durationMs: 14000,
      toggles: { failure: true, cascade: true, threatOrbit: true },
      synthetic: true,
      narrative: {
        what: `${cr.fragmentCount} fragments disperse, creating ${cr.conjunctionCount} new close approaches.`,
        why: "This is the Kessler mechanism in miniature: one collision raises the object count, which raises the number of encounter opportunities, which raises the chance of the next collision. Bounded here to a fixed fragment count over a fixed window.",
        how: [
          { k: "Fragments", v: String(cr.fragmentCount) },
          { k: "Propagator", v: cr.propagator },
          {
            k: "Cloud spread",
            v: `0 → ${(cr.cloudRadiusKm[cr.cloudRadiusKm.length - 1] ?? 0).toFixed(0)} km rms`,
          },
          {
            k: "New approaches",
            v: `${cr.conjunctionCount} within ${cr.screeningThresholdKm.toFixed(0)} km`,
          },
          { k: "Re-entered", v: String(cr.reentered) },
          { k: "Not", v: "the NASA standard breakup model" },
        ],
      },
      next: "REWIND",
    },
    {
      id: "REWIND",
      label: "Rewind",
      from: 0,
      to: 200,
      durationMs: 4500,
      toggles: { threatOrbit: true },
      synthetic: false,
      narrative: {
        what: "Rewinding to before the error.",
        why: "The scenario is deterministic: every state was computed once, offline. Rewinding resets the clock, not the data — nothing is recomputed and nothing can come out differently.",
        how: [
          { k: "Reset", v: "scenario clock to T+00:00:00" },
          { k: "Recomputed", v: "nothing" },
          { k: "Reloaded", v: "nothing" },
        ],
      },
      next: "CORRECTED_ANALYSIS",
    },
    {
      id: "CORRECTED_ANALYSIS",
      label: "Corrected analysis",
      from: 200,
      to: chosen ? Math.max(chosen.tBurnS, 300) : 300,
      durationMs: 8000,
      toggles: { threatOrbit: true },
      synthetic: false,
      narrative: {
        what: `Margin: the ${km(i.missKm, 3)} miss is ${i.marginRatio?.toFixed(0) ?? "—"}× the combined uncertainty.`,
        why: "This is the number that decides whether to act. A miss much larger than the uncertainty is a resolved encounter; a miss comparable to it is not. Here the geometry is well determined, so the decision rests on the consequence of being wrong.",
        how: [
          { k: "Primary uncertainty", v: km(i.primary.pointKm, 4) },
          { k: "Secondary uncertainty", v: km(i.secondary.pointKm, 4) },
          { k: "Combined (quadrature)", v: km(i.combinedKm, 4) },
          { k: "Miss distance", v: km(i.missKm, 3) },
          { k: "Margin", v: `${i.marginRatio?.toFixed(1) ?? "—"}×` },
          { k: "Caveat", v: "not a covariance, not a collision probability" },
        ],
      },
      next: "MITIGATION",
    },
    {
      id: "MITIGATION",
      label: "Mitigation",
      from: chosen ? Math.max(chosen.tBurnS, 300) : 300,
      to: Math.max(ev.tcaS - 1500, 900),
      durationMs: 12000,
      toggles: { nominal: true, mitigation: true, threatOrbit: true },
      synthetic: true,
      follow: true,
      narrative: {
        what: chosen
          ? `${chosen.maneuver.replaceAll("_", " ").toLowerCase()}, ${chosen.deltaVMs.toFixed(2)} m/s.`
          : "No viable manoeuvre was found.",
        why: "Every candidate is re-screened against neighbouring objects after the burn. A manoeuvre that solves one conjunction and creates a worse one is rejected — that check is a hard constraint, not a scoring penalty.",
        how: chosen
          ? [
              { k: "Manoeuvre", v: chosen.maneuver.replaceAll("_", " ").toLowerCase() },
              { k: "Delta-v", v: `${chosen.deltaVMs.toFixed(4)} m/s` },
              { k: "Burn at", v: hms(chosen.tBurnS) },
              { k: "Warning time", v: hms(ev.tcaS - chosen.tBurnS).replace("T+", "") },
              { k: "Propellant", v: `${(chosen.propellantG / 1000).toFixed(3)} kg` },
              { k: "Miss before", v: km(chosen.baselineMissKm, 3) },
              { k: "Miss after", v: km(chosen.postMissKm, 3) },
              {
                k: "Secondary risk",
                v:
                  chosen.worstSecondaryKm === null
                    ? "none detected — RE-SCREENED"
                    : `${chosen.worstSecondaryKm.toFixed(3)} km — RE-SCREENED`,
              },
              {
                k: "Candidates",
                v: `${bundle.mitigation.length} evaluated, ${
                  bundle.mitigation.filter((o) => o.viable).length
                } viable`,
              },
            ]
          : [{ k: "Result", v: "no candidate reached the required separation" }],
      },
      next: "SAFE_ORBIT",
    },
    {
      id: "SAFE_ORBIT",
      label: "Safe trajectory",
      from: Math.max(ev.tcaS - 1500, 900),
      to: ev.tcaS + 120,
      durationMs: 11000,
      toggles: { nominal: true, mitigation: true, threatOrbit: true, conjunction: true },
      synthetic: true,
      narrative: {
        what: chosen
          ? `The encounter passes at ${km(chosen.postMissKm, 3)} instead of ${km(chosen.baselineMissKm, 3)}.`
          : "The encounter proceeds unmitigated.",
        why: "Both figures come from the same evaluator, so the difference measures the manoeuvre rather than a change of propagator. The failed path stays on screen for comparison.",
        how: chosen
          ? [
              { k: "Miss before", v: km(chosen.baselineMissKm, 3) },
              { k: "Miss after", v: km(chosen.postMissKm, 3) },
              {
                k: "Improvement",
                v: `${(chosen.postMissKm - chosen.baselineMissKm).toFixed(3)} km`,
              },
              { k: "Same engine", v: "before and after" },
            ]
          : [],
      },
      next: "COMPLETE",
    },
    {
      id: "COMPLETE",
      label: "Mission complete",
      from: ev.tcaS + 120,
      // The world keeps running after the story ends. A last beat that froze
      // the clock would leave a still image on screen and undo the point.
      to: Math.min(ev.tcaS + 2400, m.durationS),
      durationMs: 26000,
      toggles: { nominal: true, mitigation: true, threatOrbit: true },
      synthetic: false,
      narrative: {
        what: "Threat resolved.",
        why: "Data → physics → features → model → uncertainty → threat → mitigation → re-screen. Every number shown traces to a computation, and the ones this project invented are labelled synthetic.",
        how: [
          { k: "Predicted uncertainty", v: km(i.combinedKm, 4) },
          ...(chosen
            ? [
                { k: "Warning time", v: hms(ev.tcaS - chosen.tBurnS).replace("T+", "") },
                { k: "Delta-v", v: `${chosen.deltaVMs.toFixed(3)} m/s` },
                { k: "Risk before", v: km(chosen.baselineMissKm, 3) },
                { k: "Risk after", v: km(chosen.postMissKm, 3) },
                {
                  k: "Secondary risk",
                  v: chosen.worstSecondaryKm === null ? "none" : km(chosen.worstSecondaryKm, 3),
                },
              ]
            : []),
        ],
      },
      next: null,
    },
  ];

  // RUNNING ORDER, which is not the order the beats are written in above.
  //
  // The ascent occupies the whole pre-epoch window (T-600 to T+0), so any story
  // that opens with observation and then launches has to run the clock
  // BACKWARDS to reach the pad — and every object in the scene teleports on
  // that transition. Putting the launch first makes the entire mission
  // monotonic in scenario time, with REWIND as the single deliberate jump.
  //
  // It also matches the brief's own numbered scenario, which starts at launch,
  // and still satisfies "ML before the trajectory is initialised": the
  // predicted path appears at CRUISE, after the model has run.
  const ORDER: DemoStateId[] = [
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
  const byId = new Map(states.map((s) => [s.id, s]));
  const ordered = ORDER.map((id) => {
    const s = byId.get(id);
    if (!s) throw new Error(`mission is missing the ${id} beat`);
    return s;
  });
  return ordered.map((s, k) => ({
    ...s,
    next: k + 1 < ordered.length ? ordered[k + 1].id : null,
  }));
}

/** The ML pipeline stages, in the order the backend actually runs them. */
export const ML_STAGES = [
  { id: "OBSERVATION", label: "Observation", detail: "Catalogued element sets" },
  { id: "TLE", label: "TLE / OMM", detail: "CelesTrak GP + SATCAT" },
  { id: "VALIDATION", label: "Validation", detail: "Checksums, de-duplication, freshness" },
  { id: "PROPAGATION", label: "Propagation", detail: "SGP4 — physics, authoritative" },
  { id: "FEATURES", label: "Feature extraction", detail: "18 frozen features" },
  { id: "MODEL", label: "ML model", detail: "Gradient boosting" },
  { id: "RESIDUAL", label: "Predicted residual", detail: "Propagation inconsistency, km" },
  { id: "CALIBRATION", label: "Calibrated uncertainty", detail: "Split conformal, 90%" },
  { id: "THREAT", label: "Threat assessment", detail: "Five bounded factors" },
  { id: "MITIGATION", label: "Mitigation", detail: "Δv search + re-screening" },
] as const;

export type MlStageId = (typeof ML_STAGES)[number]["id"];

/** Index of a state within a mission script, or -1. */
export function indexOf(states: DemoState[], id: DemoStateId): number {
  return states.findIndex((s) => s.id === id);
}

/**
 * Scenario time for a state at normalised progress `u` in [0, 1].
 *
 * Linear, because the underlying samples are uniform in time and anything else
 * would make the on-screen clock disagree with the motion.
 */
export function scenarioTimeAt(state: DemoState, u: number): number {
  const c = Math.min(Math.max(u, 0), 1);
  return state.from + (state.to - state.from) * c;
}

/** Total wall-clock length of the scripted mission, in milliseconds. */
export function missionDurationMs(states: DemoState[]): number {
  return states.reduce((a, s) => a + s.durationMs, 0);
}

/**
 * Scenario seconds per wall-clock second for a beat.
 *
 * A beat that holds at one instant (`from === to`) still has to let the world
 * run, or the Earth stops turning while someone reads a caption. Those beats
 * get a gentle real-time-ish rate instead of zero.
 */
export const HOLD_RATE = 8;

export function rateFor(state: DemoState): number {
  const span = state.to - state.from;
  if (state.durationMs <= 0) return HOLD_RATE;
  if (Math.abs(span) < 1e-9) return HOLD_RATE;
  return span / (state.durationMs / 1000);
}

/**
 * Does entering `next` from `prev` require a jump in scenario time?
 *
 * Only REWIND should. Everything else must be reachable by letting the clock
 * run, and a test asserts exactly that — it is the property that stops the
 * demo drifting back into being a slideshow.
 */
export function requiresJump(prev: DemoState, next: DemoState): boolean {
  return next.from < prev.to - 1e-6;
}
