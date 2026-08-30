import { Suspense, useEffect, useMemo, useRef } from "react";
import { OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";

import type { ScenarioBundle } from "../data/types";
import { fillPositions, StateBuffer } from "../sim/interpolate";
import { Earth, Starfield } from "./Earth";
import { Filters, TrackedObjects } from "./Objects";
import { ImpactFlash } from "../demo/ImpactFlash";
import { ConjunctionMarker, Fragments, Trajectory } from "./Trajectories";

export interface SceneToggles {
  launch: boolean;
  nominal: boolean;
  perturbed: boolean;
  mitigation: boolean;
  threatOrbit: boolean;
  failure: boolean;
  cascade: boolean;
  conjunction: boolean;
}

interface Props {
  bundle: ScenarioBundle;
  buffer: StateBuffer;
  timeRef: React.MutableRefObject<number>;
  filters: Filters;
  toggles: SceneToggles;
  selected: number | null;
  onSelect: (n: number | null) => void;
  onVisibleCount: (n: number) => void;
  onFps: (fps: number) => void;
  focusDemo: boolean;
  /**
   * Which hemisphere to observe. The Sun never moves for this: `day` and
   * `night` place the CAMERA on the lit or unlit side, so the illumination on
   * screen stays physical in all three settings.
   */
  lighting?: Lighting;
  /**
   * Optional collision flash, used only by the Mission Demo.
   *
   * Passed in rather than derived here so the Engineering Mode renders exactly
   * what it always did: omit it and the scene is unchanged, mesh for mesh.
   */
  impact?: {
    positionKm: readonly number[];
    tImpact: number;
    active: boolean;
  };
}

/**
 * Sun direction now comes from the manifest, not from this file.
 *
 * It used to be a constant picked so the terminator crossed the visible disc.
 * That was honest about being a cue, but it put the day/night boundary wherever
 * looked best. `orbital/sun.py` computes the real direction (validated to
 * 0.005 deg against the solstices), so the terminator is now where the Sun
 * actually puts it, and DAY/NIGHT move the CAMERA rather than move the Sun.
 */
function sunVector(bundle: ScenarioBundle): THREE.Vector3 {
  const [x, y, z] = bundle.manifest.sunDirTeme;
  // TEME is Z-up, three.js is Y-up — the same swap `temeToScene` applies.
  return new THREE.Vector3(x, z, -y).normalize();
}

export type Lighting = "day" | "auto" | "night";

/**
 * Tone-mapping exposure per viewing mode.
 *
 * NIGHT raises EXPOSURE, it does not brighten the Earth. The distinction
 * matters: the illumination on the globe is computed from the real solar
 * direction in all three modes, and what changes here is the camera's
 * sensitivity — exactly what you would do to photograph a night side. Adding
 * light to the unlit hemisphere would have been inventing photons.
 */
const EXPOSURE: Record<Lighting, number> = {
  day: 1.0,
  auto: 1.15,
  night: 2.6,
};

/** Applies the exposure for the current mode, easing so it does not snap. */
function Exposure({ lighting }: { lighting: Lighting }) {
  const { gl } = useThree();
  useFrame((_, dt) => {
    const want = EXPOSURE[lighting];
    const now = gl.toneMappingExposure;
    gl.toneMappingExposure = now + (want - now) * Math.min(dt * 2.5, 1);
  });
  return null;
}

export function Scene({
  bundle,
  buffer,
  timeRef,
  filters,
  toggles,
  selected,
  onSelect,
  onVisibleCount,
  onFps,
  focusDemo,
  impact,
  lighting = "auto",
}: Props) {
  const traj = useMemo(() => {
    const by = (k: string) => bundle.trajectories.find((t) => t.kind === k);
    return {
      launch: by("launch"),
      nominal: by("nominal"),
      perturbed: by("perturbed"),
      mitigation: by("mitigation"),
      threat: by("threat"),
      failure: by("failure"),
    };
  }, [bundle.trajectories]);

  const sunDir = useMemo(() => sunVector(bundle), [bundle]);
  const event = bundle.events[0];
  const failure = bundle.manifest.failure;
  const cascade = bundle.manifest.cascadeResult;

  return (
    <>
      <color attach="background" args={["#04060b"]} />
      <ambientLight intensity={0.35} />
      <directionalLight position={sunDir.clone().multiplyScalar(20)} intensity={1.4} />

      <Exposure lighting={lighting} />
      <Starfield />
      {/* Textures load asynchronously; Suspense keeps the rest of the scene
          mounted meanwhile rather than blanking the canvas. */}
      <Suspense fallback={null}>
        <Earth
          sunDir={sunDir}
          gmstRad={bundle.manifest.gmstRad}
          rotationRateRadS={bundle.manifest.earthRotationRateRadS}
          timeRef={timeRef}
        />
      </Suspense>

      <TrackedObjects
        bundle={bundle}
        buffer={buffer}
        timeRef={timeRef}
        filters={filters}
        selected={selected}
        onSelect={onSelect}
        onVisibleCount={onVisibleCount}
      />

      {traj.threat && (
        <Trajectory record={traj.threat} visible={toggles.threatOrbit} />
      )}
      {traj.nominal && (
        <Trajectory record={traj.nominal} visible={toggles.nominal} glow />
      )}
      {traj.perturbed && (
        <Trajectory record={traj.perturbed} visible={toggles.perturbed} />
      )}
      {traj.mitigation && (
        <Trajectory record={traj.mitigation} visible={toggles.mitigation} glow />
      )}
      {/* The ascent is revealed as the clock passes it rather than drawn whole:
          its samples run from T-600 s to insertion, so showing the finished
          curve at T+0 would claim a launch that has not happened yet. */}
      {traj.launch && (
        <Trajectory
          record={traj.launch}
          visible={toggles.launch}
          glow
          revealRef={timeRef}
        />
      )}
      {traj.failure && (
        <Trajectory record={traj.failure} visible={toggles.failure} glow />
      )}

      {event && (
        <ConjunctionMarker
          positionKm={event.positionKm}
          tcaS={event.tcaS}
          active={toggles.conjunction}
          timeRef={timeRef}
        />
      )}
      {/* The impact marker sits where the SOLVED failure trajectory actually
          reaches its minimum separation, which is not the same point as the
          baseline conjunction. */}
      <ConjunctionMarker
        positionKm={failure.positionKm}
        tcaS={failure.tcaOffsetS}
        colour="#ff3b30"
        active={toggles.failure && failure.impact}
        timeRef={timeRef}
      />
      {impact && (
        <ImpactFlash
          positionKm={impact.positionKm}
          tImpact={impact.tImpact}
          timeRef={timeRef}
          active={impact.active}
        />
      )}
      <Fragments
        buffer={bundle.fragments}
        fragmentCount={cascade.fragmentCount}
        timesS={cascade.timesS}
        startS={cascade.startS}
        timeRef={timeRef}
        active={toggles.cascade}
      />

      <CameraRig
        bundle={bundle}
        buffer={buffer}
        timeRef={timeRef}
        follow={focusDemo}
        lighting={lighting}
        sunDir={sunDir}
      />
      <FpsMeter onFps={onFps} />
      <PerfProbe buffer={buffer} objectCount={bundle.objects.length} />
      <OrbitControls
        enablePan
        enableDamping
        dampingFactor={0.06}
        minDistance={1.25}
        maxDistance={30}
        rotateSpeed={0.5}
        zoomSpeed={0.8}
      />
    </>
  );
}

/** Eases the camera toward the demo satellite when focus is requested. */
function CameraRig({
  bundle,
  buffer,
  timeRef,
  follow,
  lighting,
  sunDir,
}: {
  bundle: ScenarioBundle;
  buffer: StateBuffer;
  timeRef: React.MutableRefObject<number>;
  follow: boolean;
  lighting: Lighting;
  sunDir: THREE.Vector3;
}) {
  const { camera } = useThree();
  const idx = useMemo(
    () =>
      bundle.objects.findIndex(
        (o) => o.noradId === bundle.manifest.demoSatelliteId,
      ),
    [bundle],
  );
  const tmp = useRef(new THREE.Vector3());

  // Moving to the lit or unlit hemisphere is a one-shot ease, not a continuous
  // pull: the brief asks for no constant automatic camera movement, so once the
  // camera arrives, control returns to the user.
  const goal = useRef<THREE.Vector3 | null>(null);
  useEffect(() => {
    if (lighting === "auto") {
      goal.current = null;
      return;
    }
    const r = camera.position.length() || 4.2;
    goal.current = sunDir
      .clone()
      .multiplyScalar(lighting === "day" ? r : -r);
  }, [lighting, sunDir, camera]);

  useFrame((_, dt) => {
    if (goal.current) {
      camera.position.lerp(goal.current, Math.min(dt * 1.6, 1));
      camera.lookAt(0, 0, 0);
      if (camera.position.distanceTo(goal.current) < 0.02) goal.current = null;
    }
    if (!follow || idx < 0) return;
    const f = Math.min(timeRef.current / buffer.stepS, buffer.epochCount - 1);
    const i0 = Math.floor(f);
    const b = (idx * buffer.epochCount + i0) * 3;
    const s = 1 / 6378.137;
    tmp.current.set(
      buffer.data[b] * s,
      buffer.data[b + 2] * s,
      -buffer.data[b + 1] * s,
    );
    const want = tmp.current.clone().normalize().multiplyScalar(3.1);
    camera.position.lerp(want, Math.min(dt * 0.9, 1));
    camera.lookAt(0, 0, 0);
  });
  return null;
}

/**
 * Frame-rate sampler and ADAPTIVE RESOLUTION.
 *
 * Reports at 2 Hz so the HUD never re-renders per frame, and degrades
 * gracefully rather than pretending a target is met: if the measured rate sits
 * below the floor the render scale steps down, and it steps back up when there
 * is headroom. On the integrated GPU this was developed against, the cost is
 * dominated by fill rate, so pixels are the right lever.
 *
 * Also records a rolling summary on `window.__noackPerf` so the frame rate can
 * be measured from outside the page without a profiler attached.
 */
function FpsMeter({ onFps }: { onFps: (n: number) => void }) {
  const frames = useRef(0);
  const acc = useRef(0);
  const scale = useRef(1.0);
  const samples = useRef<number[]>([]);
  const { gl, scene, camera } = useThree();

  useFrame((_, dt) => {
    frames.current += 1;
    acc.current += dt;
    if (acc.current < 0.5) return;

    const fps = frames.current / acc.current;
    frames.current = 0;
    acc.current = 0;

    // A hidden tab has requestAnimationFrame throttled to about 1 Hz, so a rate
    // measured then says nothing about rendering cost. Such samples are
    // discarded, and crucially the render scale is NOT degraded because of them.
    const trustworthy = !document.hidden;
    if (trustworthy) {
      onFps(fps);
      samples.current.push(fps);
      if (samples.current.length > 200) samples.current.shift();
    }

    const arr = [...samples.current].sort((a, b) => a - b);
    (window as unknown as { __noackPerf: unknown }).__noackPerf = {
      last: trustworthy ? +fps.toFixed(1) : null,
      median: arr.length ? +arr[Math.floor(arr.length / 2)].toFixed(1) : null,
      p05: arr.length ? +arr[Math.floor(arr.length * 0.05)].toFixed(1) : null,
      max: arr.length ? +arr[arr.length - 1].toFixed(1) : null,
      samples: arr.length,
      renderScale: +scale.current.toFixed(2),
      drawCalls: gl.info.render.calls,
      triangles: gl.info.render.triangles,
      points: gl.info.render.points,
      /**
       * Synchronous render benchmark, independent of requestAnimationFrame.
       * Renders n frames back to back and blocks on the GPU, so it reports real
       * frame cost even when the pane is hidden and rAF is throttled. This is
       * the only frame-rate figure that can be trusted in this environment.
       */
      bench: (n = 90) => {
        gl.render(scene, camera);
        const t0 = performance.now();
        for (let i = 0; i < n; i++) gl.render(scene, camera);
        (gl.getContext() as WebGL2RenderingContext).finish();
        const ms = (performance.now() - t0) / n;
        return {
          msPerFrame: +ms.toFixed(3),
          impliedFps: +(1000 / ms).toFixed(1),
          frames: n,
          pixelRatio: gl.getPixelRatio(),
          drawCalls: gl.info.render.calls,
        };
      },
    };

    if (!trustworthy) return;
    const base = Math.min(window.devicePixelRatio, 1.5);
    if (fps < 30 && scale.current > 0.62) {
      scale.current = Math.max(scale.current - 0.18, 0.6);
      gl.setPixelRatio(base * scale.current);
    } else if (fps > 56 && scale.current < 1.0) {
      scale.current = Math.min(scale.current + 0.12, 1.0);
      gl.setPixelRatio(base * scale.current);
    }
  });
  return null;
}


/**
 * Publishes a synchronous render benchmark on `window.__noackBench`.
 *
 * Mounted through an effect rather than the render loop on purpose: a hidden
 * browser pane stops requestAnimationFrame entirely, so anything registered via
 * useFrame never runs and never publishes. This benchmark drives the renderer
 * directly and blocks on the GPU, so it reports true frame cost regardless of
 * pane visibility — the only frame-rate figure that is trustworthy here.
 */
function PerfProbe({
  buffer,
  objectCount,
}: {
  buffer: StateBuffer;
  objectCount: number;
}) {
  const { gl, scene, camera } = useThree();
  useEffect(() => {
    (window as unknown as { __noackBench: unknown }).__noackBench = (n = 90) => {
      gl.render(scene, camera);                       // warm caches
      const t0 = performance.now();
      for (let i = 0; i < n; i++) gl.render(scene, camera);
      (gl.getContext() as WebGL2RenderingContext).finish();
      const ms = (performance.now() - t0) / n;
      const size = gl.getDrawingBufferSize(new THREE.Vector2());
      return {
        msPerFrame: +ms.toFixed(3),
        impliedFps: +(1000 / ms).toFixed(1),
        frames: n,
        pixelRatio: gl.getPixelRatio(),
        buffer: [size.x, size.y],
        pixels: size.x * size.y,
        drawCalls: gl.info.render.calls,
        triangles: gl.info.render.triangles,
        points: gl.info.render.points,
        // Diagnostics for the viewing mode: where the camera actually ended up
        // and what exposure it is using. Both were guessed wrong once.
        cameraPos: camera.position.toArray().map((v) => +v.toFixed(3)),
        cameraDist: +camera.position.length().toFixed(3),
        exposure: +gl.toneMappingExposure.toFixed(3),
      };
    };
    // CPU side: the per-frame state update for every tracked object.
    (window as unknown as { __noackCpuBench: unknown }).__noackCpuBench = (
      n = 400,
    ) => {
      const target = new Float32Array(objectCount * 3);
      fillPositions(buffer, 0, target);              // warm
      const t0 = performance.now();
      for (let i = 0; i < n; i++) {
        fillPositions(buffer, (i / n) * buffer.epochCount * buffer.stepS, target);
      }
      const ms = (performance.now() - t0) / n;
      return {
        objects: objectCount,
        msPerUpdate: +ms.toFixed(4),
        updatesPerSecond: Math.round(1000 / ms),
        nsPerObject: +((ms * 1e6) / objectCount).toFixed(1),
      };
    };
  }, [gl, scene, camera, buffer, objectCount]);
  return null;
}
