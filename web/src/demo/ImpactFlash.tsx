import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

import { temeToScene } from "../sim/interpolate";

/**
 * The collision flash.
 *
 * HONESTY BOUNDARY. This is the one thing in the demo that is purely visual: an
 * expanding, fading shell at the impact point. It represents nothing physical —
 * there is no shock front, no energy deposition, no radiative model — and it
 * exists because deleting two dots does not read as a collision to an audience.
 *
 * What it is NOT allowed to do, and does not do: decide that a collision
 * happened, or move anything. It is driven entirely by the scenario clock
 * against `tImpact`, which the backend solved; if the solved miss had stayed
 * above the contact threshold the demo would never mount this component. The
 * fragments that follow are integrated states from the engine, not particles
 * spawned here.
 */
export function ImpactFlash({
  positionKm,
  tImpact,
  timeRef,
  active,
  /** Seconds of scenario time the flash takes to expand and fade. */
  spanS = 90,
}: {
  positionKm: readonly number[];
  tImpact: number;
  timeRef: React.MutableRefObject<number>;
  active: boolean;
  spanS?: number;
}) {
  const core = useRef<THREE.Mesh>(null);
  const shell = useRef<THREE.Mesh>(null);

  const pos = useMemo(() => {
    const t: [number, number, number] = [0, 0, 0];
    temeToScene(positionKm, t);
    return new THREE.Vector3(t[0], t[1], t[2]);
  }, [positionKm]);

  useFrame(() => {
    const dt = timeRef.current - tImpact;
    // `u` runs 0 → 1 across the flash. Outside that window both meshes are
    // scaled to nothing rather than unmounted, so no geometry is rebuilt.
    const u = dt < 0 || dt > spanS ? -1 : dt / spanS;

    if (core.current) {
      const s = u < 0 ? 0 : 0.012 + 0.05 * Math.pow(u, 0.35);
      core.current.scale.setScalar(s);
      const mat = core.current.material as THREE.MeshBasicMaterial;
      mat.opacity = u < 0 ? 0 : Math.max(0, 1 - Math.pow(u, 0.5));
    }
    if (shell.current) {
      const s = u < 0 ? 0 : 0.02 + 0.34 * Math.pow(u, 0.55);
      shell.current.scale.setScalar(s);
      const mat = shell.current.material as THREE.MeshBasicMaterial;
      mat.opacity = u < 0 ? 0 : Math.max(0, 0.55 * (1 - u));
    }
  });

  if (!active) return null;

  return (
    <group position={pos}>
      <mesh ref={core}>
        <sphereGeometry args={[1, 20, 14]} />
        <meshBasicMaterial
          color="#fff3d0"
          transparent
          opacity={0}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </mesh>
      <mesh ref={shell}>
        <sphereGeometry args={[1, 24, 16]} />
        <meshBasicMaterial
          color="#ff8a3d"
          transparent
          opacity={0}
          depthWrite={false}
          side={THREE.BackSide}
          blending={THREE.AdditiveBlending}
        />
      </mesh>
    </group>
  );
}
