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
  notes: string;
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

export type TrajectoryKind = "nominal" | "perturbed" | "mitigation" | "threat";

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
}
