import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import * as THREE from "three";

import { loadScenarioWithSource, separationKm } from "./data/loader";
import type { ScenarioSource } from "./data/loader";
import type { ScenarioBundle } from "./data/types";
import { DEFAULT_FILTERS, Filters } from "./scene/Objects";
import { Scene, SceneToggles } from "./scene/Scene";
import type { Lighting } from "./scene/Scene";
import { MissionDemo } from "./demo/MissionDemo";
import { useRoute } from "./routes";
import { advanceClock } from "./sim/clock";
import { makeStateBuffer } from "./sim/interpolate";
import {
  AdrPanel,
  CascadePanel,
  Controls,
  DivergencePanel,
  FailurePanel,
  IntelligencePanel,
  LaunchPanel,
  MitigationPanel,
  ObjectPanel,
  StatusBar,
  ThreatPanel,
} from "./ui/Panels";

/**
 * NOTHING IS DRAWN OVER THE EARTH UNTIL IT IS ASKED FOR.
 *
 * Every trajectory layer used to default on, which put four polylines and a
 * marker across the globe before the operator had asked a single question. The
 * result read as decoration rather than analysis. A path now appears when
 * someone initialises it, and can be cleared again.
 */
const DEFAULT_TOGGLES: SceneToggles = {
  launch: false,
  nominal: false,
  perturbed: false,
  mitigation: false,
  threatOrbit: false,
  failure: false,
  conjunction: false,
  cascade: false,
};

export default function App() {
  // One bundle, loaded once, shared by both modes. Switching modes must not
  // re-fetch 9.9 MB, and both experiences must be looking at the same data.
  const [route, go] = useRoute();
  const [bundle, setBundle] = useState<ScenarioBundle | null>(null);
  const [source, setSource] = useState<ScenarioSource>("local");
  const [fallbackReason, setFallbackReason] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // The scenario clock lives in a ref so the render loop never triggers React.
  const timeRef = useRef(0);
  const [uiTime, setUiTime] = useState(0);
  // The world is running when you arrive. A simulator that waits to be pressed
  // play is a slideshow with a play button.
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(10);

  const [filters, setFilters] = useState<Filters>(DEFAULT_FILTERS);
  const [toggles, setToggles] = useState<SceneToggles>(DEFAULT_TOGGLES);
  const [selected, setSelected] = useState<number | null>(null);
  const [visibleCount, setVisibleCount] = useState(0);
  const [fps, setFps] = useState(0);
  const [mitIndex, setMitIndex] = useState(0);
  const [applied, setApplied] = useState(false);
  const [focusDemo, setFocusDemo] = useState(false);
  const [adrIndex, setAdrIndex] = useState(0);
  const [lighting, setLighting] = useState<Lighting>("auto");

  useEffect(() => {
    loadScenarioWithSource()
      .then(({ bundle: b, source: src, fallbackReason: why }) => {
        setBundle(b);
        setSource(src);
        setFallbackReason(why);
        setSelected(b.manifest.demoSatelliteId);
        const first = b.mitigation.findIndex((o) => o.viable && o.deltaVMs > 0);
        setMitIndex(first >= 0 ? first : 0);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const buffer = useMemo(
    () =>
      bundle
        ? makeStateBuffer(
            bundle.states,
            bundle.manifest.objectCount,
            bundle.manifest.epochCount,
            bundle.manifest.epochStepS,
          )
        : null,
    [bundle],
  );

  const duration = bundle?.manifest.durationS ?? 0;

  // Clock: advances the ref every animation frame, mirrors to React at 10 Hz.
  useEffect(() => {
    if (!bundle) return;
    let raf = 0;
    let last = performance.now();
    let mirrored = 0;
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      if (playing) {
        timeRef.current = advanceClock(timeRef.current, dt, speed, duration);
      }
      if (now - mirrored > 100) {
        mirrored = now;
        setUiTime(timeRef.current);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [bundle, playing, speed, duration]);

  const seek = useCallback((t: number) => {
    timeRef.current = t;
    setUiTime(t);
  }, []);

  const reset = useCallback(() => {
    seek(0);
    setPlaying(true);
    setToggles(DEFAULT_TOGGLES);
    setApplied(false);
    setFocusDemo(false);
  }, [seek]);

  // Initialising a prediction is an ACTION, not a checkbox that was already
  // ticked. Each one turns on exactly the layers it needs and nothing else.
  const showPredicted = useCallback(() => {
    setToggles((t) => ({ ...t, nominal: true, threatOrbit: true, conjunction: true }));
  }, []);
  const showPerturbed = useCallback(() => {
    setToggles((t) => ({
      ...t, nominal: true, perturbed: true, failure: true,
      threatOrbit: true, conjunction: true,
    }));
  }, []);
  const hidePaths = useCallback(() => {
    setToggles((t) => ({
      ...t, launch: false, nominal: false, perturbed: false, mitigation: false,
      threatOrbit: false, failure: false, conjunction: false, cascade: false,
    }));
  }, []);

  const applyMitigation = useCallback(() => {
    setApplied(true);
    setToggles((t) => ({ ...t, mitigation: true, perturbed: true }));
  }, []);

  if (error) {
    return (
      <div className="boot error">
        <h1>NOACK</h1>
        <p>Could not load the scenario bundle.</p>
        <pre>{error}</pre>
        <p className="hint">
          Run <code>python experiments/phase6/build_scenario.py</code> to generate
          it.
        </p>
      </div>
    );
  }

  if (!bundle || !buffer) {
    return (
      <div className="boot">
        <h1>NOACK</h1>
        <p>Loading orbital scenario…</p>
      </div>
    );
  }

  if (route === "demo") {
    return <MissionDemo bundle={bundle} onExit={() => go("engineering")} />;
  }

  const event = bundle.events[0];
  const selectedObject =
    bundle.objects.find((o) => o.noradId === selected) ?? null;
  const isDemo = selected === bundle.manifest.demoSatelliteId;
  const threatActive = event ? uiTime < event.tcaS : false;

  const nominalT = bundle.trajectories.find((t) => t.kind === "nominal");
  const perturbedT = bundle.trajectories.find((t) => t.kind === "perturbed");
  const mitigationT = bundle.trajectories.find((t) => t.kind === "mitigation");
  const divPerturbed =
    nominalT && perturbedT ? separationKm(nominalT, perturbedT, uiTime) : null;
  const divMitigation =
    nominalT && mitigationT ? separationKm(nominalT, mitigationT, uiTime) : null;

  return (
    <div className="app">
      <Canvas
        camera={{ position: [0, 1.6, 4.2], fov: 42, near: 0.01, far: 400 }}
        // Antialiasing costs multisampled fill on every pixel, and this scene
        // is fill-bound on integrated graphics. The atmosphere shell already
        // softens the Earth limb, which is the only edge that would benefit.
        dpr={1}
        gl={{
          antialias: false,
          powerPreference: "high-performance",
          // Filmic tone mapping keeps the sunlit limb from clipping to white,
          // which is what the untonemapped version did.
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.15,
        }}
      >
        <Scene
          bundle={bundle}
          buffer={buffer}
          timeRef={timeRef}
          filters={filters}
          toggles={toggles}
          selected={selected}
          onSelect={setSelected}
          onVisibleCount={setVisibleCount}
          onFps={setFps}
          focusDemo={focusDemo}
          lighting={lighting}
        />
      </Canvas>

      <div className="lighting-switch">
        {(["day", "auto", "night"] as Lighting[]).map((l) => (
          <button
            key={l}
            className={lighting === l ? "on" : ""}
            onClick={() => setLighting(l)}
            title={
              l === "auto"
                ? "Free camera. The Sun stays where the solar model puts it."
                : `Move the camera to the ${l === "day" ? "sunlit" : "night"} hemisphere.`
            }
          >
            {l === "day" ? "☀" : l === "night" ? "☾" : "◐"} {l.toUpperCase()}
          </button>
        ))}
      </div>

      <button className="mode-switch" onClick={() => go("demo")}>
        ▶ MISSION DEMO
      </button>

      <StatusBar
        manifest={bundle.manifest}
        tS={uiTime}
        speed={speed}
        playing={playing}
        tracked={bundle.objects.length}
        visible={visibleCount}
        threats={threatActive ? 1 : 0}
        fps={fps}
        source={source}
        fallbackReason={fallbackReason}
      />

      <aside className="left">
        <ObjectPanel object={selectedObject} isDemo={isDemo} />
        <LaunchPanel launch={bundle.manifest.launch} tS={uiTime} />
        <IntelligencePanel intel={bundle.manifest.intelligence} />
        <div className="provenance">
          <b>Data provenance</b>
          <span>{bundle.manifest.catalogueSource}</span>
          <span>{bundle.manifest.propagator}</span>
          <span>
            {bundle.manifest.objectCount.toLocaleString()} objects ×{" "}
            {bundle.manifest.epochCount} epochs, {bundle.manifest.frame}
          </span>
          <span className="dim">{bundle.manifest.notes}</span>
        </div>
      </aside>

      <aside className="right">
        <ThreatPanel
          event={event}
          tS={uiTime}
          uncertaintyKm={bundle.manifest.intelligence.combinedKm}
        />
        <DivergencePanel
          perturbedKm={divPerturbed}
          mitigationKm={divMitigation}
          missDistanceKm={event ? event.missDistanceKm : null}
        />
        <MitigationPanel
          options={bundle.mitigation}
          selectedIndex={mitIndex}
          onSelect={setMitIndex}
          onApply={applyMitigation}
          applied={applied}
        />
        <FailurePanel
          failure={bundle.manifest.failure}
          cascade={bundle.manifest.cascadeResult}
          tS={uiTime}
        />
        <CascadePanel
          cascade={bundle.manifest.cascadeResult}
          spec={bundle.manifest.cascade}
          tS={uiTime}
        />
        <AdrPanel
          adr={bundle.manifest.adr}
          selectedIndex={adrIndex}
          onSelect={setAdrIndex}
        />
      </aside>

      <Controls
        playing={playing}
        onPlay={() => setPlaying((p) => !p)}
        speed={speed}
        onSpeed={setSpeed}
        onReset={reset}
        tS={uiTime}
        duration={duration}
        onSeek={seek}
        toggles={toggles}
        onToggle={(k) => setToggles((t) => ({ ...t, [k]: !t[k] }))}
        filters={filters}
        onFilter={(f) => setFilters((p) => ({ ...p, ...f }))}
        timeline={bundle.timeline}
        onJump={seek}
        focusDemo={focusDemo}
        onFocus={() => setFocusDemo((f) => !f)}
        onPredict={showPredicted}
        onPerturbed={showPerturbed}
        onHidePaths={hidePaths}
      />
    </div>
  );
}
