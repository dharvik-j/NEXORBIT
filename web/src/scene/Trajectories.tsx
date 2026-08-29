import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

import type { TrajectoryRecord } from "../data/types";
import { KM_PER_SCENE_UNIT, temeToScene } from "../sim/interpolate";

/**
 * Orbital paths drawn from the engine's own samples.
 *
 * Not a single coordinate is invented for visual effect: every point is an SGP4
 * state (or, for the perturbed and mitigation paths, an SGP4 state plus the
 * Phase 5 deviation), converted once from TEME kilometres into scene units.
 */

function toScenePoints(t: TrajectoryRecord): THREE.Vector3[] {
  const out: THREE.Vector3[] = [];
  const tmp: [number, number, number] = [0, 0, 0];
  for (const p of t.pointsKm) {
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2]))
      continue;
    temeToScene(p, tmp);
    out.push(new THREE.Vector3(tmp[0], tmp[1], tmp[2]));
  }
  return out;
}

export function Trajectory({
  record,
  visible,
  glow,
  revealRef,
}: {
  record: TrajectoryRecord;
  visible: boolean;
  glow?: boolean;
  /**
   * Draw only the part of the path up to the current scenario time, or all of
   * it when omitted.
   *
   * A REF, not a number: the scenario clock lives in a ref precisely so the
   * render loop never triggers React, so a numeric prop would be frozen at
   * whatever it was when this component last rendered — which for the ascent is
   * T+0, and the path would never grow.
   */
  revealRef?: React.MutableRefObject<number>;
}) {
  const geometry = useMemo(() => {
    const pts = toScenePoints(record);
    const g = new THREE.BufferGeometry().setFromPoints(pts);
    return g;
  }, [record]);

  const count = record.epochsS.length;

  useFrame(() => {
    if (!revealRef) {
      geometry.setDrawRange(0, count);
      return;
    }
    const now = revealRef.current;
    let k = 0;
    while (k < count && record.epochsS[k] <= now) k++;
    geometry.setDrawRange(0, Math.max(k, 2));
  });

  if (!visible) return null;

  return (
    <group>
      <line>
        <primitive object={geometry} attach="geometry" />
        <lineBasicMaterial
          color={record.colour}
          transparent
          opacity={glow ? 0.95 : 0.75}
          depthWrite={false}
        />
      </line>
      {glow && (
        <line>
          <primitive object={geometry} attach="geometry" />
          <lineBasicMaterial
            color={record.colour}
            transparent
            opacity={0.28}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
            linewidth={3}
          />
        </line>
      )}
    </group>
  );
}

/**
 * Marker at a computed encounter point.
 *
 * Used for both the baseline conjunction and the solved failure case; the only
 * difference is where the backend put the point and what colour flags it. The
 * position is never a scene coordinate chosen for composition — it is the TEME
 * state the engine reported at its own refined TCA.
 */
export function ConjunctionMarker({
  positionKm,
  tcaS,
  colour = "#ff5a4d",
  active,
  timeRef,
}: {
  positionKm: readonly number[];
  tcaS: number;
  colour?: string;
  active: boolean;
  timeRef: React.MutableRefObject<number>;
}) {
  const ref = useRef<THREE.Group>(null);
  const pos = useMemo(() => {
    const t: [number, number, number] = [0, 0, 0];
    temeToScene(positionKm, t);
    return new THREE.Vector3(t[0], t[1], t[2]);
  }, [positionKm]);

  useFrame(({ camera, clock }) => {
    if (!ref.current) return;
    ref.current.lookAt(camera.position);
    const near = Math.abs(timeRef.current - tcaS) < 900;
    const pulse = near ? 1 + 0.22 * Math.sin(clock.elapsedTime * 5.0) : 1;
    ref.current.scale.setScalar(pulse);
  });

  if (!active) return null;

  return (
    <group ref={ref} position={pos}>
      <mesh>
        <ringGeometry args={[0.05, 0.062, 48]} />
        <meshBasicMaterial color={colour} transparent opacity={0.95} side={THREE.DoubleSide} />
      </mesh>
      <mesh>
        <ringGeometry args={[0.085, 0.09, 48]} />
        <meshBasicMaterial color={colour} transparent opacity={0.4} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

/**
 * Cascade fragments, drawn from the backend's INTEGRATED states.
 *
 * An earlier version extrapolated each fragment in a straight line from the
 * impact point. That is a fair approximation for a few seconds and wrong within
 * a minute — after an hour a fragment would sit thousands of kilometres from
 * where it actually is, and nothing on screen would say so. Phase 7 requires
 * every rendered object to correspond to a calculated orbital state, so the
 * cloud is now `export.failure.propagate_fragments` output (two-body + J2,
 * because fragments have no element set for SGP4 to use), sampled on the same
 * epoch grid the backend chose and linearly interpolated between samples for
 * display — the same treatment the catalogue objects get.
 *
 * Bounded to the exported fragment count, so it can never spawn unlimited
 * objects.
 */
export function Fragments({
  buffer,
  fragmentCount,
  timesS,
  startS,
  timeRef,
  active,
}: {
  /** [fragment][epoch][xyz] float32 km TEME, from `fragments.f32`. */
  buffer: Float32Array;
  fragmentCount: number;
  /** Sample times relative to the collision, seconds. */
  timesS: readonly number[];
  /** Collision time on the scenario clock. */
  startS: number;
  timeRef: React.MutableRefObject<number>;
  active: boolean;
}) {
  const n = fragmentCount;
  const epochs = timesS.length;
  const { geometry, positions } = useMemo(() => {
    const positions = new Float32Array(n * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 40);
    return { geometry: g, positions };
  }, [n]);

  const stepS = epochs > 1 ? timesS[1] - timesS[0] : 1;

  useFrame(() => {
    const dt = Math.min(
      Math.max(timeRef.current - startS, 0),
      timesS[epochs - 1] ?? 0,
    );
    const f = Math.min(dt / stepS, epochs - 1);
    const i0 = Math.floor(f);
    const i1 = Math.min(i0 + 1, epochs - 1);
    const a = f - i0;
    const s = 1 / KM_PER_SCENE_UNIT;
    for (let i = 0; i < n; i++) {
      const b0 = (i * epochs + i0) * 3;
      const b1 = (i * epochs + i1) * 3;
      const x = buffer[b0] + (buffer[b1] - buffer[b0]) * a;
      const y = buffer[b0 + 1] + (buffer[b1 + 1] - buffer[b0 + 1]) * a;
      const z = buffer[b0 + 2] + (buffer[b1 + 2] - buffer[b0 + 2]) * a;
      // TEME is Z-up, three.js is Y-up. Same swap as `temeToScene`.
      positions[i * 3] = x * s;
      positions[i * 3 + 1] = z * s;
      positions[i * 3 + 2] = -y * s;
    }
    (geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
  });

  if (!active) return null;

  return (
    <points geometry={geometry}>
      <pointsMaterial
        color="#ff8a5c"
        size={0.012}
        sizeAttenuation
        transparent
        opacity={0.9}
        depthWrite={false}
        blending={THREE.AdditiveBlending}
      />
    </points>
  );
}
