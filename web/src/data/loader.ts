import type {
  ConjunctionRecord,
  Manifest,
  MitigationOption,
  ScenarioBundle,
  SpaceObjectRecord,
  TimelineStep,
  TrajectoryRecord,
} from "./types";

/** The frozen bundle shipped with the build. Always present, never optional. */
const LOCAL = "/data";

/**
 * Optional live source.
 *
 * Set `VITE_NOACK_API` to point at a server that serves the same six JSON
 * documents and two binaries under one prefix. Nothing is hard-coded and no
 * credential is read here: if a deployment needs one it belongs in the server
 * in front of this, not in a bundle that ships to the browser. See
 * `web/.env.example`.
 */
const REMOTE = (import.meta.env?.VITE_NOACK_API as string | undefined)?.replace(
  /\/+$/,
  "",
);

/** How long a live source gets before the local bundle is used instead. */
const REMOTE_TIMEOUT_MS = Number(
  import.meta.env?.VITE_NOACK_API_TIMEOUT_MS ?? 4000,
);

export type ScenarioSource = "local" | "remote";

export interface LoadResult {
  bundle: ScenarioBundle;
  source: ScenarioSource;
  /** Why the live source was not used, when it was configured but not used. */
  fallbackReason: string | null;
}

async function fetchWithin(url: string, ms: number): Promise<Response> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try {
    return await fetch(url, { signal: ctl.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function json<T>(base: string, name: string, timeoutMs: number): Promise<T> {
  const r = await fetchWithin(`${base}/${name}`, timeoutMs);
  if (!r.ok) throw new Error(`failed to load ${name}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

async function binary(
  base: string,
  name: string,
  timeoutMs: number,
): Promise<Float32Array> {
  const r = await fetchWithin(`${base}/${name}`, timeoutMs);
  if (!r.ok) throw new Error(`failed to load ${name}: HTTP ${r.status}`);
  return new Float32Array(await r.arrayBuffer());
}

/** Fetch and validate one complete bundle from a single prefix. */
async function loadFrom(base: string, timeoutMs: number): Promise<ScenarioBundle> {
  const [manifest, objects, trajectories, events, mitigation, timeline] =
    await Promise.all([
      json<Manifest>(base, "manifest.json", timeoutMs),
      json<SpaceObjectRecord[]>(base, "objects.json", timeoutMs),
      json<TrajectoryRecord[]>(base, "trajectories.json", timeoutMs),
      json<ConjunctionRecord[]>(base, "events.json", timeoutMs),
      json<MitigationOption[]>(base, "mitigation.json", timeoutMs),
      json<TimelineStep[]>(base, "timeline.json", timeoutMs),
    ]);

  const [states, fragments] = await Promise.all([
    binary(base, "states.f32", timeoutMs),
    binary(base, "fragments.f32", timeoutMs),
  ]);

  // Validation is not defensive noise. A truncated or mismatched buffer would
  // otherwise render as objects sitting at the origin — inside the Earth —
  // which looks like a physics bug rather than a transport failure.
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
  const cr = manifest.cascadeResult;
  const expectedFrag = cr.fragmentCount * cr.timesS.length * 3;
  if (fragments.length !== expectedFrag) {
    throw new Error(
      `fragments.f32 has ${fragments.length} floats, manifest declares ` +
        `${expectedFrag}`,
    );
  }
  return {
    manifest,
    objects,
    trajectories,
    events,
    mitigation,
    timeline,
    states,
    fragments,
  };
}

/**
 * Load the scenario bundle, preferring a configured live source.
 *
 * THE LIVE SOURCE IS NEVER A DEPENDENCY. Phase 6 fixed the frozen local bundle
 * as the contract and Phase 7 keeps it: if `VITE_NOACK_API` is unset, times out,
 * errors, or returns something that fails validation, the local bundle loads and
 * the reason is reported in the HUD. A demo that goes blank because a network
 * call failed is not a demo.
 */
export async function loadScenarioWithSource(): Promise<LoadResult> {
  if (REMOTE) {
    try {
      const bundle = await loadFrom(REMOTE, REMOTE_TIMEOUT_MS);
      return { bundle, source: "remote", fallbackReason: null };
    } catch (e) {
      const reason = e instanceof Error ? e.message : String(e);
      // Deliberately not rethrown: the local bundle is the contract.
      console.warn(`live source ${REMOTE} unavailable, using local bundle`, e);
      return {
        bundle: await loadFrom(LOCAL, REMOTE_TIMEOUT_MS),
        source: "local",
        fallbackReason: reason,
      };
    }
  }
  return {
    bundle: await loadFrom(LOCAL, REMOTE_TIMEOUT_MS),
    source: "local",
    fallbackReason: null,
  };
}

export async function loadScenario(): Promise<ScenarioBundle> {
  return (await loadScenarioWithSource()).bundle;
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
