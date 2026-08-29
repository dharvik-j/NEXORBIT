import type {
  ConjunctionRecord,
  Manifest,
  MitigationOption,
  ScenarioBundle,
  SpaceObjectRecord,
  TimelineStep,
  TrajectoryRecord,
} from "./types";

const BASE = "/data";

async function json<T>(name: string): Promise<T> {
  const r = await fetch(`${BASE}/${name}`);
  if (!r.ok) throw new Error(`failed to load ${name}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

/**
 * Load the frozen scenario bundle.
 *
 * Everything is local (Phase 6 brief §17): no external API is a dependency.
 * The adapter boundary is here, so a live source can later replace these fetches
 * without touching the visualisation layer.
 */
export async function loadScenario(): Promise<ScenarioBundle> {
  const [manifest, objects, trajectories, events, mitigation, timeline] =
    await Promise.all([
      json<Manifest>("manifest.json"),
      json<SpaceObjectRecord[]>("objects.json"),
      json<TrajectoryRecord[]>("trajectories.json"),
      json<ConjunctionRecord[]>("events.json"),
      json<MitigationOption[]>("mitigation.json"),
      json<TimelineStep[]>("timeline.json"),
    ]);

  const res = await fetch(`${BASE}/states.f32`);
  if (!res.ok) throw new Error(`failed to load states.f32: HTTP ${res.status}`);
  const states = new Float32Array(await res.arrayBuffer());

  const expected = manifest.objectCount * manifest.epochCount * 3;
  if (states.length !== expected) {
    throw new Error(
      `states.f32 has ${states.length} floats, manifest declares ${expected}`,
    );
  }
  if (objects.length !== manifest.objectCount) {
    throw new Error(
      `objects.json has ${objects.length} records, manifest declares ` +
        `${manifest.objectCount}`,
    );
  }
  return { manifest, objects, trajectories, events, mitigation, timeline, states };
}

/** Index of an object by NORAD id, or -1. Object order matches the state buffer. */
export function indexOfNorad(objects: SpaceObjectRecord[], norad: number): number {
  return objects.findIndex((o) => o.noradId === norad);
}

export function formatDuration(s: number): string {
  const sign = s < 0 ? "-" : "+";
  const a = Math.abs(s);
  const h = Math.floor(a / 3600);
  const m = Math.floor((a % 3600) / 60);
  const sec = Math.floor(a % 60);
  return `T${sign}${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(
    sec,
  ).padStart(2, "0")}`;
}

export function scenarioUtc(manifest: Manifest, tS: number): string {
  const t0 = new Date(manifest.scenarioEpochUtc).getTime();
  return new Date(t0 + tS * 1000).toISOString().replace("T", " ").slice(0, 19);
}


/**
 * Separation between two trajectories at a scenario time, in kilometres.
 *
 * Exists because the honest answer to "show the divergence" is a NUMBER. A
 * 20 m/s burn separates the paths by tens of kilometres, which is under
 * 0.006 Earth radii and therefore sub-pixel at the presentation camera. The
 * brief forbids exaggerating physics to make a demo look dramatic, so the
 * divergence is reported rather than inflated.
 */
export function separationKm(
  a: TrajectoryRecord,
  b: TrajectoryRecord,
  tS: number,
): number | null {
  const sample = (t: TrajectoryRecord): [number, number, number] | null => {
    const e = t.epochsS;
    if (e.length === 0) return null;
    let i = 0;
    while (i < e.length - 1 && e[i + 1] <= tS) i++;
    const j = Math.min(i + 1, e.length - 1);
    const span = e[j] - e[i];
    const f = span > 0 ? Math.min(Math.max((tS - e[i]) / span, 0), 1) : 0;
    const p = t.pointsKm[i];
    const q = t.pointsKm[j];
    if (!p || !q) return null;
    return [
      p[0] + (q[0] - p[0]) * f,
      p[1] + (q[1] - p[1]) * f,
      p[2] + (q[2] - p[2]) * f,
    ];
  };
  const pa = sample(a);
  const pb = sample(b);
  if (!pa || !pb) return null;
  return Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
}
