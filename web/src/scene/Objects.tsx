import { useEffect, useMemo, useRef } from "react";
import { ThreeEvent, useFrame } from "@react-three/fiber";
import * as THREE from "three";

import type { ScenarioBundle, SpaceObjectRecord } from "../data/types";
import {
  KM_PER_SCENE_UNIT,
  fillPositions,
  positionAt,
  StateBuffer,
} from "../sim/interpolate";

/**
 * All tracked objects in ONE draw call.
 *
 * Two thousand catalogue objects cannot each be a React component or a mesh —
 * that is the failure mode the brief calls out. Instead a single
 * THREE.Points holds every object, positions are written straight into the
 * geometry's typed array each frame, and React state is never touched in the
 * render loop.
 *
 * Colour and size are per-vertex attributes set once, so changing a filter
 * flips a visibility byte rather than rebuilding geometry.
 */

export const CATEGORY_COLOURS: Record<string, string> = {
  PAYLOAD_ACTIVE: "#5ad1ff",
  PAYLOAD_INACTIVE: "#7f8ea3",
  ROCKET_BODY: "#c98b4b",
  DEBRIS: "#9aa4b2",
  UNKNOWN: "#66707d",
  DEMO: "#ffc94d",
  THREAT: "#ff5a4d",
};

export interface Filters {
  payload: boolean;
  debris: boolean;
  rocketBody: boolean;
  leo: boolean;
  meo: boolean;
  geoHeo: boolean;
  search: string;
}

export const DEFAULT_FILTERS: Filters = {
  payload: true,
  debris: true,
  rocketBody: true,
  leo: true,
  meo: true,
  geoHeo: true,
  search: "",
};

function category(o: SpaceObjectRecord, demoId: number, threatId: number): string {
  if (o.noradId === demoId) return "DEMO";
  if (o.noradId === threatId) return "THREAT";
  if (o.objectType === "DEBRIS") return "DEBRIS";
  if (o.objectType === "ROCKET_BODY") return "ROCKET_BODY";
  if (o.objectType === "PAYLOAD")
    return o.opsStatus === "OPERATIONAL" ? "PAYLOAD_ACTIVE" : "PAYLOAD_INACTIVE";
  return "UNKNOWN";
}

export function passesFilter(o: SpaceObjectRecord, f: Filters): boolean {
  if (o.objectType === "PAYLOAD" && !f.payload) return false;
  if (o.objectType === "DEBRIS" && !f.debris) return false;
  if (o.objectType === "ROCKET_BODY" && !f.rocketBody) return false;
  if (o.regime === "LEO" && !f.leo) return false;
  if (o.regime === "MEO" && !f.meo) return false;
  if ((o.regime === "GEO" || o.regime === "HEO") && !f.geoHeo) return false;
  const q = f.search.trim().toLowerCase();
  if (q) {
    const hay = `${o.noradId} ${(o.name ?? "").toLowerCase()}`;
    if (!hay.includes(q)) return false;
  }
  return true;
}

interface Props {
  bundle: ScenarioBundle;
  buffer: StateBuffer;
  timeRef: React.MutableRefObject<number>;
  filters: Filters;
  selected: number | null;
  onSelect: (norad: number | null) => void;
  onVisibleCount: (n: number) => void;
}

export function TrackedObjects({
  bundle,
  buffer,
  timeRef,
  filters,
  selected,
  onSelect,
  onVisibleCount,
}: Props) {
  const points = useRef<THREE.Points>(null);
  const demoId = bundle.manifest.demoSatelliteId;
  const threatId = bundle.manifest.threatObjectId;
  const n = bundle.objects.length;

  const { geometry, positions, visibility } = useMemo(() => {
    const positions = new Float32Array(n * 3);
    const colours = new Float32Array(n * 3);
    const sizes = new Float32Array(n);
    const visibility = new Uint8Array(n).fill(1);
    const c = new THREE.Color();

    bundle.objects.forEach((o, i) => {
      const cat = category(o, demoId, threatId);
      c.set(CATEGORY_COLOURS[cat] ?? CATEGORY_COLOURS.UNKNOWN);
      colours[i * 3] = c.r;
      colours[i * 3 + 1] = c.g;
      colours[i * 3 + 2] = c.b;
      sizes[i] = cat === "DEMO" ? 26 : cat === "THREAT" ? 20 : 6.5;
    });

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("colour", new THREE.BufferAttribute(colours, 3));
    g.setAttribute("psize", new THREE.BufferAttribute(sizes, 1));
    g.setDrawRange(0, n);
    // Objects move; a stale bounding sphere would frustum-cull them away.
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 40);
    return { geometry: g, positions, visibility };
  }, [bundle.objects, demoId, threatId, n]);

  useEffect(() => {
    let shown = 0;
    bundle.objects.forEach((o, i) => {
      const ok = passesFilter(o, filters) || o.noradId === demoId;
      visibility[i] = ok ? 1 : 0;
      if (ok) shown++;
    });
    onVisibleCount(shown);
  }, [bundle.objects, filters, visibility, demoId, onVisibleCount]);

  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        // Tuned on the target display: debris lands at ~3.5 px and the demo
        // satellite at ~14 px from the presentation camera, then clamped so
        // objects stay visible at any zoom instead of vanishing or ballooning.
        uniforms: { uScale: { value: 3.5 } },
        vertexShader: /* glsl */ `
          attribute vec3 colour;
          attribute float psize;
          varying vec3 vColour;
          uniform float uScale;
          void main() {
            vColour = colour;
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            gl_PointSize = clamp(psize * uScale / max(-mv.z, 0.05), 1.5, 44.0);
            gl_Position = projectionMatrix * mv;
          }
        `,
        fragmentShader: /* glsl */ `
          varying vec3 vColour;
          void main() {
            vec2 d = gl_PointCoord - vec2(0.5);
            float r = length(d);
            if (r > 0.5) discard;
            float a = smoothstep(0.5, 0.12, r);
            gl_FragColor = vec4(vColour, a);
          }
        `,
      }),
    [],
  );

  useFrame(() => {
    fillPositions(buffer, timeRef.current, positions, visibility);
    const attr = geometry.getAttribute("position") as THREE.BufferAttribute;
    attr.needsUpdate = true;
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const i = e.index;
    if (i === undefined || visibility[i] === 0) return;
    onSelect(bundle.objects[i].noradId);
  };

  return (
    <>
      <points
        ref={points}
        geometry={geometry}
        material={material}
        onClick={handleClick}
      />
      {selected !== null && (
        <SelectionMarker
          bundle={bundle}
          buffer={buffer}
          timeRef={timeRef}
          norad={selected}
        />
      )}
    </>
  );
}

/** A ring that follows the selected object. One mesh, no per-object cost. */
function SelectionMarker({
  bundle,
  buffer,
  timeRef,
  norad,
}: {
  bundle: ScenarioBundle;
  buffer: StateBuffer;
  timeRef: React.MutableRefObject<number>;
  norad: number;
}) {
  const ref = useRef<THREE.Group>(null);
  const index = useMemo(
    () => bundle.objects.findIndex((o) => o.noradId === norad),
    [bundle.objects, norad],
  );
  const scratch = useMemo<[number, number, number]>(() => [0, 0, 0], []);

  useFrame(({ camera }) => {
    if (!ref.current || index < 0) return;
    // One object, not the whole catalogue. The first version called
    // fillPositions for all 2,000 objects to read a single position.
    positionAt(buffer, index, timeRef.current, scratch);
    const s = 1 / KM_PER_SCENE_UNIT;
    ref.current.position.set(scratch[0] * s, scratch[2] * s, -scratch[1] * s);
    ref.current.lookAt(camera.position);
  });

  if (index < 0) return null;
  return (
    <group ref={ref}>
      <mesh>
        <ringGeometry args={[0.035, 0.045, 40]} />
        <meshBasicMaterial color="#ffffff" transparent opacity={0.9} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}
