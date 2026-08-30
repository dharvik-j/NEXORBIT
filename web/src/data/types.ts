/**
 * Schema of the frozen scenario bundle exported by the Python backend.
 *
 * These types mirror `noack.export.scenario` exactly. The frontend never
 * invents a field and never computes an orbital state — it reads what the
 * canonical engine produced and interpolates between samples for display.
 */

export interface Manifest {
  schemaVersion: string;
  generatedUtc: string;
  scenarioEpochUtc: string;
  frame: "TEME";
  propagator: string;
  earthRadiusKm: number;
  /** GMST at the scenario epoch (rad), from the Phase 1 time-system module. */
  gmstRad: number;
  /** Earth sidereal rotation rate (rad/s). */
  earthRotationRateRadS: number;
  /**
   * Real Earth-to-Sun unit vector in TEME at the scenario epoch, from the
   * low-precision solar model in `orbital/sun.py`. Fixed across the window: the
   * Sun moves ~1 deg/day, so 0.13 deg over three hours. The terminator sweeps
   * because the EARTH turns, which is already driven by GMST.
   */
  sunDirTeme: [number, number, number];
  /** Sub-solar (latitude, longitude) in degrees — a check on the vector above. */
  subsolarPointDeg: [number, number];
  demoSatelliteId: number;
  threatObjectId: number;
  catalogueSource: string;
  objectCount: number;
  epochCount: number;
  stateLayout: string;
  epochStepS: number;
  durationS: number;
  phaseProvenance: Record<string, string>;
  cascade: CascadeSpec;
  /** Phase 7: kinematic ascent metadata. Not a trajectory model — see `note`. */
  launch: LaunchSpec;
  /** Phase 7: the SOLVED velocity error and what it does to the miss distance. */
  failure: FailureSolution;
  /** Phase 7: propagated fragment cloud and the approaches it creates. */
  cascadeResult: CascadeResult;
  /** Phase 7: Phase 2/3 calibrated uncertainty and explanation for this encounter. */
  intelligence: Intelligence;
  /** Phase 5 debris-removal prioritisation, surfaced in the final integration. */
  adr: AdrPlan;
  /** Phase 4 screening-risk indicator for the flagship conjunction. */
  threat: ThreatAssessment;
  notes: string;
}

export interface ThreatAssessment {
  eventId: string;
  /** Product of the five factors below. An INDICATOR, never a probability. */
  screeningRisk: number;
  factors: {
    proximity: number;
    energy: number;
    uncertainty: number;
    freshness: number;
    consequence: number;
  };
  explanation: string;
  encounterAngleDeg: number;
  inputs: {
    missDistanceKm: number;
    relativeVelocityKmS: number;
    timeToTcaS: number;
    mlUncertaintyKm: number;
    dataAgeDaysA: number;
    dataAgeDaysB: number;
    objectTypeA: string;
    objectTypeB: string;
  };
  note: string;
}

export interface AdrPlan {
  targets: AdrTarget[];
  candidatesConsidered: number;
  weights: Record<string, number>;
  /** How `screeningExposure` was obtained, and what it is not. */
  exposureBasis: string;
  screening: {
    objects: number;
    possiblePairs: number;
    afterShellFilter: number;
    afterOrbitPathFilter: number;
    seconds: number;
  };
  disclaimer: string;
}

export interface AdrTarget {
  noradId: number;
  name: string | null;
  score: number;
  components: Record<string, number>;
  perigeeAltKm: number;
  apogeeAltKm: number;
  targetPerigeeKm: number;
  deltaVMs: number;
  transferHours: number;
  method: string;
  feasible: boolean;
  lifetimeYears: number;
  /** Pairs surviving the Phase 4 broad phase — NOT confirmed conjunctions. */
  screeningExposure: number;
  notes: string[];
}

export interface LaunchSpec {
  site: string;
  latitudeDeg: number;
  longitudeDeg: number;
  durationS: number;
  kinematic: boolean;
  startAltitudeKm: number;
  endAltitudeKm: number;
  note: string;
}

export interface FailureSolution {
  /** Magnitude of the solved error, m/s. */
  deltaVMs: number;
  /** The solved error as an RSW vector (radial, along-track, cross-track), m/s. */
  dvRswMs: [number, number, number];
  /** When the error occurs, seconds from the scenario epoch. */
  errorEpochS: number;
  minMissKm: number;
  baselineMissKm: number;
  tcaOffsetS: number;
  relativeSpeedKmS: number;
  /** True only when the solved miss reaches `contactThresholdKm`. */
  impact: boolean;
  contactThresholdKm: number;
  evaluations: number;
  positionKm: [number, number, number];
  note: string;
}

export interface CascadeResult {
  fragmentCount: number;
  /** Collision time on the scenario clock; `timesS` are relative to it. */
  startS: number;
  reentered: number;
  timesS: number[];
  cloudRadiusKm: number[];
  conjunctionCount: number;
  conjunctions: {
    tS: number;
    fragment: number;
    noradId: number;
    distanceKm: number;
  }[];
  screeningThresholdKm: number;
  propagator: string;
  stateLayout: string;
}

export interface Intelligence {
  model: string;
  datasetRows: number;
  trainedOn: number;
  calibratedOn: number;
  split: string;
  nominalCoverage: number;
  horizonDays: number;
  primary: UncertaintyInterval;
  secondary: UncertaintyInterval;
  combinedKm: number;
  missKm: number;
  /** miss / combined uncertainty. Large means the encounter is well resolved. */
  marginRatio: number | null;
  globalImportance: { feature: string; deltaMae: number; sd: number }[];
  localContributions: { feature: string; contributionDex: number }[];
  /** The frozen feature vector's names, in model input order. */
  featureNames: string[];
  /** The ACTUAL vector fed to the model for the demo satellite. */
  featureVector: FeatureValue[];
  /** The same, for the threat object. */
  featureVectorThreat: FeatureValue[];
  /** What the model predicts — stated so it cannot be mistaken for a Pc. */
  target: string;
  /** Model ladder on the held-out test fold, worst first. */
  ladder: LadderEntry[];
  /** True only if the learned model beat the physics-only power law. */
  beatsPhysicsBaseline: boolean;
  improvementOverPhysicsPct: number | null;
  /** Coverage on the TEST fold — neither fitted nor calibrated on. */
  testCoverage: {
    nominal: number;
    empirical: number;
    gap: number;
    n: number;
    medianWidthDex: number;
    verdict: string;
  };
  summary: string;
  caveat: string;
}

export interface FeatureValue {
  name: string;
  value: number;
  unit: string;
}

export interface LadderEntry {
  name: string;
  maeLogDex: number;
  r2: number;
  spearman: number;
  /** 10 ** median|error| — "typically wrong by this factor". */
  medianFactorError: number;
  isPhysicsOnly: boolean;
  /** Only on the physics baseline: fitted growth exponent, error ∝ dt**n. */
  fittedExponent?: number;
}

export interface UncertaintyInterval {
  pointKm: number;
  lowKm: number;
  highKm: number;
}

export interface CascadeSpec {
  fragmentCount: number;
  velocitySigmaKmS: number;
  originKm: [number, number, number];
  originVelocityKmS: [number, number, number];
  velocitiesKmS: [number, number, number][];
  assumptions: {
    name: string;
    value: number;
    unit: string;
    kind: "PHYSICAL_INPUT" | "SCENARIO_ASSUMPTION";
    rationale: string;
  }[];
  disclaimer: string;
}

export type ObjectType = "PAYLOAD" | "ROCKET_BODY" | "DEBRIS" | "UNKNOWN";
export type Regime = "LEO" | "MEO" | "GEO" | "HEO" | "OTHER";
export type Freshness = "FRESH" | "AGING" | "STALE" | "INVALID";

export interface SpaceObjectRecord {
  noradId: number;
  name: string | null;
  objectType: ObjectType;
  opsStatus: string;
  regime: Regime;
  subClasses: string[];
  perigeeAltKm: number;
  apogeeAltKm: number;
  /** Altitude at the scenario epoch, from the engine. Null if propagation failed. */
  altitudeKm: number | null;
  /** Speed at the scenario epoch, from the engine. Never derived in the browser. */
  speedKmS: number | null;
  inclinationDeg: number;
  eccentricity: number;
  periodMin: number;
  epoch: string;
  ageDays: number;
  freshness: Freshness;
  source: string;
  sourceUrl: string;
  dataFormat: string;
  /** True only for objects this project generated. Never shown as real data. */
  simulated: boolean;
}

export type TrajectoryKind =
  | "launch"
  | "nominal"
  | "perturbed"
  | "mitigation"
  | "threat"
  | "failure";

export interface TrajectoryRecord {
  name: string;
  kind: TrajectoryKind;
  colour: string;
  simulated: boolean;
  note: string;
  frame: "TEME";
  count: number;
  epochsS: number[];
  pointsKm: [number, number, number][];
}

export interface ConjunctionRecord {
  id: string;
  kind: "conjunction";
  simulated: boolean;
  primaryId: number;
  threatId: number;
  primaryName: string;
  threatName: string | null;
  threatIsReal: boolean;
  tcaS: number;
  tcaUtc: string;
  missDistanceKm: number;
  relativeVelocityKmS: number;
  positionKm: [number, number, number];
  frame: "TEME";
  note: string;
}

export interface MitigationOption {
  maneuver: string;
  label: string;
  deltaVMs: number;
  tBurnS: number;
  propellantG: number;
  burnDurationS: number;
  baselineMissKm: number;
  postMissKm: number;
  improvementKm: number;
  worstSecondaryKm: number | null;
  objectives: {
    residual: number;
    secondary: number;
    delta_v: number;
    burn_time: number;
  };
  composite: number;
  onParetoFront: boolean;
  viable: boolean;
  rejectedReason: string | null;
  selected: boolean;
}

export interface TimelineStep {
  key: string;
  label: string;
  tS: number;
  text: string;
}

export interface ScenarioBundle {
  manifest: Manifest;
  objects: SpaceObjectRecord[];
  trajectories: TrajectoryRecord[];
  events: ConjunctionRecord[];
  mitigation: MitigationOption[];
  timeline: TimelineStep[];
  /** [object][epoch][xyz] float32, km, TEME. Flat, object-major. */
  states: Float32Array;
  /**
   * [fragment][epoch][xyz] float32, km, TEME. Flat, fragment-major.
   *
   * These are INTEGRATED states from `export.failure.propagate_fragments`, not
   * a straight-line extrapolation. Phase 7 requires every rendered object to
   * correspond to a calculated state, and the earlier display approximation
   * (constant velocity from the impact point) did not.
   */
  fragments: Float32Array;
}
