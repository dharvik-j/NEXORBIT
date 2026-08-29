import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

import type { ConjunctionRecord, TrajectoryRecord } from "../data/types";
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
  revealUpToS,
}: {
  record: TrajectoryRecord;
  visible: boolean;
  glow?: boolean;
  /** Draw only the part of the path up to this scenario time, or all of it. */
  revealUpToS?: number;
}) {
  const geometry = useMemo(() => {
    const pts = toScenePoints(record);
    const g = new THREE.BufferGeometry().setFromPoints(pts);
    return g;
  }, [record]);

  const count = record.epochsS.length;

  useFrame(() => {
    if (revealUpToS === undefined) {
      geometry.setDrawRange(0, count);
      return;
    }
    let k = 0;
    while (k < count && record.epochsS[k] <= revealUpToS) k++;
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

/** Marker at the computed time of closest approach. */
export function ConjunctionMarker({
  event,
  active,
  timeRef,
}: {
  event: ConjunctionRecord;
  active: boolean;
  timeRef: React.MutableRefObject<number>;
}) {
  const ref = useRef<THREE.Group>(null);
  const pos = useMemo(() => {
    const t: [number, number, number] = [0, 0, 0];
    temeToScene(event.positionKm, t);
    return new THREE.Vector3(t[0], t[1], t[2]);
  }, [event.positionKm]);

  useFrame(({ camera, clock }) => {
    if (!ref.current) return;
    ref.current.lookAt(camera.position);
    const near = Math.abs(timeRef.current - event.tcaS) < 900;
    const pulse = near ? 1 + 0.22 * Math.sin(clock.elapsedTime * 5.0) : 1;
    ref.current.scale.setScalar(pulse);
  });

  if (!active) return null;

  return (
    <group ref={ref} position={pos}>
      <mesh>
        <ringGeometry args={[0.05, 0.062, 48]} />
        <meshBasicMaterial color="#ff5a4d" transparent opacity={0.95} side={THREE.DoubleSide} />
      </mesh>
      <mesh>
        <ringGeometry args={[0.085, 0.09, 48]} />
        <meshBasicMaterial color="#ff5a4d" transparent opacity={0.4} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

/**
 * Cascade fragments, propagated ballistically from the collision state.
 *
 * Straight-line motion from the impact point is a DISPLAY approximation valid
 * only for the seconds after the event; it is not an orbit. Labelled as such in
 * the HUD, and bounded to the exported fragment count so it can never spawn
 * unlimited objects.
 */
export function Fragments({
  originKm,
  velocities,
  startS,
  timeRef,
  active,
}: {
  originKm: readonly number[];
  velocities: readonly (readonly number[])[];
  startS: number;
  timeRef: React.MutableRefObject<number>;
  active: boolean;
}) {
  const n = velocities.length;
  const { geometry, positions } = useMemo(() => {
    const positions = new Float32Array(n * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 40);
    return { geometry: g, positions };
  }, [n]);

  useFrame(() => {
    const dt = Math.max(timeRef.current - startS, 0);
    const s = 1 / KM_PER_SCENE_UNIT;
    for (let i = 0; i < n; i++) {
      const v = velocities[i];
      const x = originKm[0] + v[0] * dt;
      const y = originKm[1] + v[1] * dt;
      const z = originKm[2] + v[2] * dt;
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
