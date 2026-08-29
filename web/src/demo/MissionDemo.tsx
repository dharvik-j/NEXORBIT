import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import * as THREE from "three";

import { formatDuration } from "../data/loader";
import type { ScenarioBundle } from "../data/types";
import { DEFAULT_FILTERS } from "../scene/Objects";
import { Scene } from "../scene/Scene";
import { makeStateBuffer } from "../sim/interpolate";
import {
  buildMission,
  ML_STAGES,
  scenarioTimeAt,
  togglesFor,
} from "./mission";
import "./demo.css";

/**
 * MISSION DEMO — a presentation layer over the existing system.
 *
 * It mounts the SAME <Scene> the Engineering Mode mounts, with the same state
 * buffer, the same Earth, the same objects and the same trajectories. What it
 * adds is a director that moves the shared clock and toggles scene layers on a
 * script, plus narration built from the manifest.
 *
 * Nothing here computes physics, and nothing here computes a model output. If a
 * number appears on screen it was read out of the bundle.
 */
export function MissionDemo({
  bundle,
  onExit,
}: {
  bundle: ScenarioBundle;
  onExit: () => void;
}) {
  const states = useMemo(() => buildMission(bundle), [bundle]);
  const buffer = useMemo(
    () =>
      makeStateBuffer(
        bundle.states,
        bundle.manifest.objectCount,
        bundle.manifest.epochCount,
        bundle.manifest.epochStepS,
      ),
    [bundle],
  );

  const timeRef = useRef(0);
  const [started, setStarted] = useState(false);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);
  const [showHow, setShowHow] = useState(false);
  const [uiTime, setUiTime] = useState(0);

  const state = states[index];

  // ---- the director. One rAF loop, no React state per frame. -------------
  useEffect(() => {
    if (!started) return;
    let raf = 0;
    let last = performance.now();
    let elapsed = 0;
    let mirrored = 0;

    // Entering a state snaps the clock to its start, so STEP and REWIND land
    // deterministically rather than wherever the previous beat happened to stop.
    timeRef.current = state.from;
    setProgress(0);

    const tick = (now: number) => {
      const dt = now - last;
      last = now;
      if (playing) {
        elapsed += dt;
        const u = state.durationMs > 0 ? Math.min(elapsed / state.durationMs, 1) : 1;
        timeRef.current = scenarioTimeAt(state, u);
        if (now - mirrored > 100) {
          mirrored = now;
          setProgress(u);
          setUiTime(timeRef.current);
        }
        if (u >= 1) {
          if (state.next) {
            setIndex((i) => i + 1);
          } else {
            setPlaying(false);
          }
          return;
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [started, index, playing, state]);

  const start = useCallback(() => {
    setStarted(true);
    setIndex(0);
    setPlaying(true);
  }, []);

  const restart = useCallback(() => {
    setIndex(0);
    setProgress(0);
    timeRef.current = states[0].from;
    setUiTime(states[0].from);
    setPlaying(true);
  }, [states]);

  const step = useCallback(() => {
    setPlaying(false);
    setIndex((i) => Math.min(i + 1, states.length - 1));
  }, [states.length]);

  const back = useCallback(() => {
    setPlaying(false);
    setIndex((i) => Math.max(i - 1, 0));
  }, []);

  const toggles = useMemo(() => togglesFor(state), [state]);
  const m = bundle.manifest;

  if (!started) {
    return <StartScreen bundle={bundle} onStart={start} onExit={onExit} />;
  }

  return (
    <div className="app demo">
      <Canvas
        camera={{ position: [0, 1.6, 4.6], fov: 42, near: 0.01, far: 400 }}
        dpr={1}
        gl={{
          antialias: false,
          powerPreference: "high-performance",
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.15,
        }}
      >
        <Scene
          bundle={bundle}
          buffer={buffer}
          timeRef={timeRef}
          filters={DEFAULT_FILTERS}
          toggles={toggles}
          selected={m.demoSatelliteId}
          onSelect={() => undefined}
          onVisibleCount={() => undefined}
          onFps={() => undefined}
          focusDemo={Boolean(state.follow)}
          impact={{
            positionKm: m.failure.positionKm,
            tImpact: m.failure.tcaOffsetS,
            active: m.failure.impact && (state.id === "COLLISION" || state.id === "CASCADE"),
          }}
        />
      </Canvas>

      <div className="demo-scrim" />

      <div className="demo-top">
        <button className="demo-exit" onClick={onExit}>
          ← Exit demo
        </button>
        <div className="demo-chapter">
          <span className="num">
            {String(index + 1).padStart(2, "0")}/{states.length}
          </span>
          <span className="lbl">{state.label}</span>
          {state.synthetic ? (
            <span className="badge syn">SYNTHETIC</span>
          ) : (
            <span className="badge real">REAL CATALOGUE DATA</span>
          )}
        </div>
        <div className="demo-clock">{formatDuration(uiTime)}</div>
      </div>

      {state.id === "ML_ANALYSIS" || state.id === "CORRECTED_ANALYSIS" ? (
        <MlPipeline bundle={bundle} progress={progress} fast={state.id !== "ML_ANALYSIS"} />
      ) : null}

      <div className="demo-narrative">
        <p className="what">{state.narrative.what}</p>
        <p className="why">{state.narrative.why}</p>
        <button className="how-toggle" onClick={() => setShowHow((v) => !v)}>
          {showHow ? "▾ Hide the numbers" : "▸ How was this calculated?"}
        </button>
        {showHow && (
          <div className="how">
            {state.narrative.how.map((r) => (
              <div className="row" key={r.k}>
                <span className="k">{r.k}</span>
                <span className="v">{r.v}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="demo-controls">
        <div className="bar">
          {states.map((s, i) => (
            <span
              key={s.id}
              className={`seg${i < index ? " done" : ""}${i === index ? " on" : ""}`}
              style={i === index ? { ["--p" as string]: `${progress * 100}%` } : undefined}
              title={s.label}
            />
          ))}
        </div>
        <div className="buttons">
          <button onClick={back} disabled={index === 0}>
            ⏮ Back
          </button>
          <button className="prime" onClick={() => setPlaying((p) => !p)}>
            {playing ? "⏸ Pause" : "▶ Play"}
          </button>
          <button onClick={step} disabled={index === states.length - 1}>
            ⏭ Step
          </button>
          <button onClick={restart}>↻ Restart</button>
        </div>
      </div>
    </div>
  );
}

/* --------------------------------------------------------------- start screen */

function StartScreen({
  bundle,
  onStart,
  onExit,
}: {
  bundle: ScenarioBundle;
  onStart: () => void;
  onExit: () => void;
}) {
  const m = bundle.manifest;
  return (
    <div className="demo-start">
      <div className="inner">
        <h1>ORBITAL SAFETY MISSION</h1>
        <p className="sub">
          A synthetic demonstration set in a real orbital environment. The
          catalogue, the physics, the trained model and the mitigation search are
          the project's own; the spacecraft, the failure and the collision are
          invented for this story and labelled wherever they appear.
        </p>

        <div className="legend">
          <div className="item real">
            <span className="swatch" />
            <div>
              <b>REAL CATALOGUE DATA</b>
              <span>
                {(m.objectCount - 1).toLocaleString()} objects from{" "}
                {m.catalogueSource}, propagated by {m.propagator.split(" (")[0]}.
                Includes the threat object.
              </span>
            </div>
          </div>
          <div className="item syn">
            <span className="swatch" />
            <div>
              <b>SYNTHETIC DEMONSTRATION OBJECT</b>
              <span>
                One spacecraft (NORAD {m.demoSatelliteId}), its launch, the
                injected error, the collision and all {m.cascadeResult.fragmentCount}{" "}
                fragments. <b>Not a real spacecraft. No collision described here
                occurred in space.</b>
              </span>
            </div>
          </div>
        </div>

        <div className="actions">
          <button className="go" onClick={onStart}>
            ▶ START MISSION
          </button>
          <button onClick={onExit}>Exit to Engineering Mode</button>
        </div>

        <p className="foot">
          Physics is authoritative for every position. The model contributes
          uncertainty only, and this system computes no collision probability —
          public element sets carry no covariance.
        </p>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------- ML pipeline */

/**
 * The ML pipeline, stage by stage, with the REAL feature vector and the REAL
 * inference outputs from the bundle.
 *
 * The animation is a reveal of values that already exist — the inference ran in
 * Python, offline, and its outputs are in the manifest. Nothing here fabricates
 * a "thinking" animation over invented numbers.
 */
function MlPipeline({
  bundle,
  progress,
  fast,
}: {
  bundle: ScenarioBundle;
  progress: number;
  fast: boolean;
}) {
  const i = bundle.manifest.intelligence;
  const th = bundle.manifest.threat;
  const active = Math.min(
    Math.floor(progress * (ML_STAGES.length + 1)),
    ML_STAGES.length - 1,
  );
  const featuresVisible = Math.floor(
    Math.max(0, progress * (ML_STAGES.length + 1) - 4) * 6,
  );

  return (
    <div className={`ml-pipeline${fast ? " fast" : ""}`}>
      <div className="stages">
        {ML_STAGES.map((s, k) => (
          <div
            key={s.id}
            className={`stage${k < active ? " done" : ""}${k === active ? " on" : ""}`}
          >
            <span className="dot" />
            <div className="txt">
              <b>{s.label}</b>
              <span>{s.detail}</span>
            </div>
          </div>
        ))}
      </div>

      <div className="ml-detail">
        <h3>Feature extraction</h3>
        <p className="hint">
          The actual {i.featureVector.length}-element vector fed to the model,
          in input order.
        </p>
        <div className="features">
          {i.featureVector.slice(0, 10).map((f, k) => (
            <div className={`feat${k < featuresVisible ? " in" : ""}`} key={f.name}>
              <span className="fn">{f.name}</span>
              <span className="fv">
                {Math.abs(f.value) >= 1000 || Math.abs(f.value) < 0.001
                  ? f.value.toExponential(3)
                  : f.value.toFixed(4)}
                <em>{f.unit}</em>
              </span>
            </div>
          ))}
        </div>

        {active >= 5 && (
          <>
            <h3>Model output</h3>
            <div className="row">
              <span className="k">Target</span>
              <span className="v small">{i.target}</span>
            </div>
            <div className="row">
              <span className="k">Predicted residual</span>
              <span className="v">{i.primary.pointKm.toFixed(4)} km</span>
            </div>
            <div className="row">
              <span className="k">Calibrated interval</span>
              <span className="v">
                {i.primary.lowKm.toFixed(4)} – {i.primary.highKm.toFixed(4)} km
              </span>
            </div>
            <div className="row">
              <span className="k">Confidence level</span>
              <span className="v">{(i.nominalCoverage * 100).toFixed(0)}%</span>
            </div>
          </>
        )}

        {active >= 8 && (
          <>
            <h3>Threat assessment</h3>
            <div className="row">
              <span className="k">Screening risk</span>
              <span className="v">{th.screeningRisk.toFixed(5)}</span>
            </div>
            {Object.entries(th.factors).map(([k, v]) => (
              <div className="row" key={k}>
                <span className="k">&nbsp;&nbsp;{k}</span>
                <span className="v">{v.toFixed(3)}</span>
              </div>
            ))}
            <p className="hint">{th.note}</p>
          </>
        )}
      </div>
    </div>
  );
}
