/**
 * DISPLAY INTERPOLATION ONLY — this is not orbital mechanics.
 *
 * The canonical SGP4 engine produced every sample in the bundle. This module
 * exists solely to smooth playback between them, and it is deliberately kept
 * separate from anything that could be mistaken for propagation (Phase 6 brief
 * §23).
 *
 * Linear interpolation across a 30 s step introduces a sagitta error of about
 * 1 km at LEO radius — roughly 0.015% of the orbit radius, invisible at the
 * presentation camera scale. It is display smoothing, not a physical claim.
 */

/** Scene units are Earth radii, so the globe sits at radius 1. */
export const KM_PER_SCENE_UNIT = 6378.137;

export interface StateBuffer {
  data: Float32Array;
  objectCount: number;
  epochCount: number;
  stepS: number;
}

export function makeStateBuffer(
  data: Float32Array,
  objectCount: number,
  epochCount: number,
  stepS: number,
): StateBuffer {
  const expected = objectCount * epochCount * 3;
  if (data.length !== expected) {
    throw new Error(
      `state buffer size ${data.length} does not match ${objectCount} objects x ` +
        `${epochCount} epochs x 3 (expected ${expected})`,
    );
  }
  return { data, objectCount, epochCount, stepS };
}

/** Fractional epoch index for a scenario time, clamped to the sampled range. */
export function epochIndex(buf: StateBuffer, tS: number): number {
  const raw = tS / buf.stepS;
  if (!Number.isFinite(raw)) return 0;
  return Math.min(Math.max(raw, 0), buf.epochCount - 1);
}

/**
 * Position of one object at a scenario time, in kilometres (TEME).
 * Writes into `out` to avoid allocating per object per frame.
 */
export function positionAt(
  buf: StateBuffer,
  objectIndex: number,
  tS: number,
  out: [number, number, number] = [0, 0, 0],
): [number, number, number] {
  const f = epochIndex(buf, tS);
  const i0 = Math.floor(f);
  const i1 = Math.min(i0 + 1, buf.epochCount - 1);
  const a = f - i0;
  const base0 = (objectIndex * buf.epochCount + i0) * 3;
  const base1 = (objectIndex * buf.epochCount + i1) * 3;
  const d = buf.data;
  out[0] = d[base0] + (d[base1] - d[base0]) * a;
  out[1] = d[base0 + 1] + (d[base1 + 1] - d[base0 + 1]) * a;
  out[2] = d[base0 + 2] + (d[base1 + 2] - d[base0 + 2]) * a;
  return out;
}

/**
 * Fill a scene-space position array for every object at once.
 *
 * Writes straight into the buffer geometry's typed array — no per-object React
 * component, no allocation, no CPU→GPU round trip beyond the single upload.
 * `visible` gates objects out by writing them far off-scene rather than
 * rebuilding geometry, which would stall the frame.
 */
export function fillPositions(
  buf: StateBuffer,
  tS: number,
  target: Float32Array,
  visible?: Uint8Array,
): number {
  const f = epochIndex(buf, tS);
  const i0 = Math.floor(f);
  const i1 = Math.min(i0 + 1, buf.epochCount - 1);
  const a = f - i0;
  const d = buf.data;
  const s = 1 / KM_PER_SCENE_UNIT;
  let shown = 0;

  for (let o = 0; o < buf.objectCount; o++) {
    const t = o * 3;
    if (visible && visible[o] === 0) {
      target[t] = 0;
      target[t + 1] = -1e6;
      target[t + 2] = 0;
      continue;
    }
    const b0 = (o * buf.epochCount + i0) * 3;
    const b1 = (o * buf.epochCount + i1) * 3;
    const x = d[b0] + (d[b1] - d[b0]) * a;
    const y = d[b0 + 1] + (d[b1 + 1] - d[b0 + 1]) * a;
    const z = d[b0 + 2] + (d[b1 + 2] - d[b0 + 2]) * a;
    if (x === 0 && y === 0 && z === 0) {
      target[t] = 0;
      target[t + 1] = -1e6;
      target[t + 2] = 0;
      continue;
    }
    // TEME is Z-up; three.js is Y-up. One explicit swap, in one place.
    target[t] = x * s;
    target[t + 1] = z * s;
    target[t + 2] = -y * s;
    shown++;
  }
  return shown;
}

/** Convert a TEME kilometre vector into scene space. Same axis convention. */
export function temeToScene(
  p: readonly number[],
  out: [number, number, number] = [0, 0, 0],
): [number, number, number] {
  const s = 1 / KM_PER_SCENE_UNIT;
  out[0] = p[0] * s;
  out[1] = p[2] * s;
  out[2] = -p[1] * s;
  return out;
}

/** Ballistic fragment positions from an origin state — cascade display only. */
export function fragmentPosition(
  originKm: readonly number[],
  velocityKmS: readonly number[],
  dtS: number,
  out: [number, number, number] = [0, 0, 0],
): [number, number, number] {
  return temeToScene(
    [
      originKm[0] + velocityKmS[0] * dtS,
      originKm[1] + velocityKmS[1] * dtS,
      originKm[2] + velocityKmS[2] * dtS,
    ],
    out,
  );
}
