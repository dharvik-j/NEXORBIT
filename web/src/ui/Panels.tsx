import type {
  AdrPlan,
  CascadeResult,
  CascadeSpec,
  ConjunctionRecord,
  FailureSolution,
  Intelligence,
  LaunchSpec,
  Manifest,
  MitigationOption,
  SpaceObjectRecord,
  TimelineStep,
} from "../data/types";
import type { ScenarioSource } from "../data/loader";
import { formatDuration } from "../data/loader";
import { CATEGORY_COLOURS, Filters } from "../scene/Objects";
import type { SceneToggles } from "../scene/Scene";

export function Row({ k, v, tone }: { k: string; v: string; tone?: string }) {
  return (
    <div className="row">
      <span className="k">{k}</span>
      <span className="v" style={tone ? { color: tone } : undefined}>
        {v}
      </span>
    </div>
  );
}

export function Panel({
  title,
  tag,
  children,
}: {
  title: string;
  tag?: { text: string; tone: string };
  children: React.ReactNode;
}) {
  return (
    <section className="panel">
      <header>
        <h2>{title}</h2>
        {tag && (
          <span className="tag" style={{ borderColor: tag.tone, color: tag.tone }}>
            {tag.text}
          </span>
        )}
      </header>
      {children}
    </section>
  );
}

/* ------------------------------------------------------------------ status */

export function StatusBar({
  manifest,
  tS,
  speed,
  playing,
  tracked,
  visible,
  threats,
  fps,
  source,
  fallbackReason,
}: {
  manifest: Manifest;
  tS: number;
  speed: number;
  playing: boolean;
  tracked: number;
  visible: number;
  threats: number;
  fps: number;
  /** Where the bundle came from. Shown because a silent fallback is a lie. */
  source: ScenarioSource;
  /** Why the live source was not used, when one was configured. */
  fallbackReason: string | null;
}) {
  const utc = new Date(
    new Date(manifest.scenarioEpochUtc).getTime() + tS * 1000,
  )
    .toISOString()
    .replace("T", " ")
    .slice(0, 19);
  return (
    <div className="statusbar">
      <div className="brand">
        <span className="dot" />
        NOACK<span className="sub">ORBITAL COMMAND CENTER</span>
      </div>
      <div className="stats">
        <Stat label="SIM TIME" value={`${utc}Z`} />
        <Stat label="ELAPSED" value={formatDuration(tS)} />
        <Stat label="RATE" value={playing ? `${speed}×` : "PAUSED"}
              tone={playing ? undefined : "#ffc94d"} />
        <Stat label="TRACKED" value={`${visible}/${tracked}`} />
        <Stat label="THREATS" value={String(threats)}
              tone={threats > 0 ? "#ff5a4d" : undefined} />
        <Stat label="FPS" value={fps.toFixed(0)}
              tone={fps < 30 ? "#ffc94d" : "#5ad1ff"} />
        <Stat label="FRAME" value={manifest.frame} />
        <Stat
          label="SOURCE"
          value={source === "remote" ? "LIVE API" : "LOCAL BUNDLE"}
          tone={
            source === "remote"
              ? "#2fbf71"
              : fallbackReason
                ? "#ffc94d"
                : undefined
          }
        />
      </div>
      {fallbackReason && (
        <div className="fallback" title={fallbackReason}>
          live source unavailable — serving the frozen bundle
        </div>
      )}
    </div>
  );
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="stat">
      <span className="lbl">{label}</span>
      <span className="val" style={tone ? { color: tone } : undefined}>
        {value}
      </span>
    </div>
  );
}

/* ------------------------------------------------------------ object panel */

export function ObjectPanel({
  object,
  isDemo,
}: {
  object: SpaceObjectRecord | null;
  isDemo: boolean;
}) {
  if (!object) {
    return (
      <Panel title="Object">
        <p className="hint">Click any object to inspect it.</p>
      </Panel>
    );
  }
  const tone = object.simulated ? "#ffc94d" : "#5ad1ff";
  return (
    <Panel
      title={object.name ?? `NORAD ${object.noradId}`}
      tag={{
        text: object.simulated ? "SIMULATED" : "REAL DATA",
        tone,
      }}
    >
      <Row k="NORAD" v={String(object.noradId)} />
      <Row k="Type" v={object.objectType.replace("_", " ")} />
      <Row k="Status" v={object.opsStatus} />
      <Row k="Regime" v={object.regime} />
      {object.subClasses.length > 0 && (
        <Row k="Class" v={object.subClasses.join(", ").replaceAll("_", " ")} />
      )}
      <Row k="Altitude" v={`${object.perigeeAltKm.toFixed(0)} – ${object.apogeeAltKm.toFixed(0)} km`} />
      {/* At-epoch state comes from the engine, not from differencing the
          position buffer in the browser. */}
      {object.altitudeKm !== null && (
        <Row k="Altitude at epoch" v={`${object.altitudeKm.toFixed(1)} km`} />
      )}
      {object.speedKmS !== null && (
        <Row k="Speed at epoch" v={`${object.speedKmS.toFixed(3)} km/s`} />
      )}
      <Row k="Inclination" v={`${object.inclinationDeg.toFixed(2)}°`} />
      <Row k="Eccentricity" v={object.eccentricity.toFixed(5)} />
      <Row k="Period" v={`${object.periodMin.toFixed(1)} min`} />
      <div className="sep" />
      <Row k="Epoch" v={object.epoch.slice(0, 19).replace("T", " ")} />
      <Row
        k="Data age"
        v={`${object.ageDays.toFixed(2)} d`}
        tone={
          object.freshness === "FRESH"
            ? "#2fbf71"
            : object.freshness === "AGING"
              ? "#ffc94d"
              : "#ff5a4d"
        }
      />
      <Row k="Freshness" v={object.freshness} />
      <Row k="Source" v={object.source} />
      <Row k="Format" v={object.dataFormat} />
      {isDemo && (
        <p className="note">
          Demonstration satellite generated by this project. Not a real spacecraft.
        </p>
      )}
    </Panel>
  );
}

/* ------------------------------------------------------------ threat panel */

export function ThreatPanel({
  event,
  tS,
  uncertaintyKm,
}: {
  event: ConjunctionRecord | undefined;
  tS: number;
  uncertaintyKm: number | null;
}) {
  if (!event) return null;
  const dt = event.tcaS - tS;
  const imminent = dt > 0 && dt < 1800;
  const passed = dt <= 0;
  const level = passed ? "PASSED" : imminent ? "IMMINENT" : "TRACKING";
  const tone = passed ? "#7f8ea3" : imminent ? "#ff5a4d" : "#ffc94d";
  const margin =
    uncertaintyKm && uncertaintyKm > 0 ? event.missDistanceKm / uncertaintyKm : null;

  return (
    <Panel title="Conjunction" tag={{ text: level, tone }}>
      <Row k="Primary" v={event.primaryName} tone="#ffc94d" />
      <Row
        k="Secondary"
        v={`${event.threatName ?? event.threatId}`}
        tone={event.threatIsReal ? "#5ad1ff" : "#ffc94d"}
      />
      <Row k="Threat data" v={event.threatIsReal ? "REAL CATALOGUE" : "SIMULATED"} />
      <div className="sep" />
      <Row k="TCA" v={`${event.tcaUtc.slice(11, 19)}Z`} />
      <Row k="Time to TCA" v={formatDuration(dt)} tone={tone} />
      <Row k="Miss distance" v={`${event.missDistanceKm.toFixed(3)} km`} tone={tone} />
      <Row
        k="Relative velocity"
        v={`${event.relativeVelocityKmS.toFixed(3)} km/s`}
      />
      {uncertaintyKm !== null && (
        <>
          <div className="sep" />
          <Row k="Predicted uncertainty" v={`${uncertaintyKm.toFixed(3)} km`} />
          {margin !== null && (
            <Row
              k="Margin"
              v={`${margin.toFixed(2)}× uncertainty`}
              tone={margin < 1 ? "#ff5a4d" : margin < 3 ? "#ffc94d" : "#2fbf71"}
            />
          )}
        </>
      )}
      <p className="note">{event.note}</p>
    </Panel>
  );
}

/* -------------------------------------------------------- mitigation panel */

export function MitigationPanel({
  options,
  selectedIndex,
  onSelect,
  onApply,
  applied,
}: {
  options: MitigationOption[];
  selectedIndex: number;
  onSelect: (i: number) => void;
  onApply: () => void;
  applied: boolean;
}) {
  const viable = options.filter((o) => o.viable && o.deltaVMs > 0);
  const rejected = options.filter((o) => !o.viable);
  const opt = options[selectedIndex];

  return (
    <Panel
      title="Mitigation"
      tag={{
        text: applied ? "APPLIED" : `${viable.length} VIABLE`,
        tone: applied ? "#2fbf71" : "#5ad1ff",
      }}
    >
      <div className="options">
        {viable.slice(0, 5).map((o) => {
          const i = options.indexOf(o);
          return (
            <button
              key={o.label}
              className={`option${i === selectedIndex ? " on" : ""}`}
              onClick={() => onSelect(i)}
            >
              <span className="oname">
                {o.maneuver.replaceAll("_", " ").toLowerCase()}
                {o.onParetoFront && <em className="pareto">pareto</em>}
              </span>
              <span className="ometa">
                {o.deltaVMs.toFixed(3)} m/s &rarr; {o.postMissKm.toFixed(2)} km
              </span>
            </button>
          );
        })}
      </div>

      {opt && (
        <>
          <div className="sep" />
          <Row k="Manoeuvre" v={opt.maneuver.replaceAll("_", " ").toLowerCase()} />
          <Row k="Delta-v" v={`${opt.deltaVMs.toFixed(4)} m/s`} />
          <Row k="Propellant" v={`${(opt.propellantG / 1000).toFixed(3)} kg`} />
          <Row k="Burn duration" v={`${opt.burnDurationS.toFixed(1)} s`} />
          <Row k="Burn at" v={formatDuration(opt.tBurnS)} />
          <div className="sep" />
          <Row k="Miss before" v={`${opt.baselineMissKm.toFixed(3)} km`} />
          <Row
            k="Miss after"
            v={`${opt.postMissKm.toFixed(3)} km`}
            tone="#2fbf71"
          />
          <Row
            k="Secondary risk"
            v={
              opt.worstSecondaryKm === null
                ? "none detected"
                : `${opt.worstSecondaryKm.toFixed(3)} km`
            }
            tone={opt.worstSecondaryKm === null ? "#2fbf71" : "#ffc94d"}
          />
          <Row k="Composite score" v={opt.composite.toFixed(4)} />
          <button className="apply" onClick={onApply} disabled={applied}>
            {applied ? "Mitigation applied" : "Apply mitigation"}
          </button>
        </>
      )}

      {rejected.length > 0 && (
        <details className="rejected">
          <summary>{rejected.length} rejected</summary>
          <ul>
            {rejected.slice(0, 6).map((o) => (
              <li key={o.label}>
                <b>{o.maneuver.replaceAll("_", " ").toLowerCase()}</b> &mdash;{" "}
                {o.rejectedReason}
              </li>
            ))}
          </ul>
        </details>
      )}
      <p className="note">
        Delta-v, fuel and residual risk come from the Phase&nbsp;5 optimiser.
        Secondary-risk screening is a hard constraint, not a scoring penalty.
      </p>
    </Panel>
  );
}

/* ---------------------------------------------------------------- controls */

export function Controls({
  playing,
  onPlay,
  speed,
  onSpeed,
  onReset,
  tS,
  duration,
  onSeek,
  toggles,
  onToggle,
  filters,
  onFilter,
  timeline,
  onJump,
  focusDemo,
  onFocus,
  onPredict,
  onPerturbed,
  onHidePaths,
}: {
  playing: boolean;
  onPlay: () => void;
  speed: number;
  onSpeed: (n: number) => void;
  onReset: () => void;
  tS: number;
  duration: number;
  onSeek: (n: number) => void;
  toggles: SceneToggles;
  onToggle: (k: keyof SceneToggles) => void;
  filters: Filters;
  onFilter: (f: Partial<Filters>) => void;
  timeline: TimelineStep[];
  onJump: (t: number) => void;
  focusDemo: boolean;
  onFocus: () => void;
  onPredict: () => void;
  onPerturbed: () => void;
  onHidePaths: () => void;
}) {
  return (
    <div className="controls">
      <div className="timeline">
        {timeline.map((s) => (
          <button
            key={s.key}
            className={`step${tS >= s.tS ? " done" : ""}`}
            onClick={() => onJump(s.tS)}
            title={s.text}
          >
            {s.label}
          </button>
        ))}
      </div>

      <div className="transport">
        <button className="prime" onClick={onPlay}>
          {playing ? "⏸ Pause" : "▶ Play"}
        </button>
        {/* Sub-real-time rates matter as much as fast ones: 0.1x is how you
            watch a 14.8 km/s encounter actually happen. */}
        {[0.1, 0.5, 1, 2, 5, 10, 50].map((s) => (
          <button
            key={s}
            className={`spd${speed === s ? " on" : ""}`}
            onClick={() => onSpeed(s)}
          >
            {s}&times;
          </button>
        ))}
        <button onClick={onReset}>Reset</button>
        <button className={focusDemo ? "on" : ""} onClick={onFocus}>
          Follow demo
        </button>
        <input
          className="scrub"
          type="range"
          min={0}
          max={duration}
          step={1}
          value={tS}
          onChange={(e) => onSeek(Number(e.target.value))}
        />
      </div>

      <div className="toggles">
        <fieldset className="paths">
          <legend>Trajectories</legend>
          {/* Explicit initialise / clear, because the default is nothing. */}
          <div className="path-actions">
            <button className="path predict" onClick={onPredict}>
              Predict path
            </button>
            <button className="path perturb" onClick={onPerturbed}>
              Perturbed path
            </button>
            <button className="path clear" onClick={onHidePaths}>
              Hide all
            </button>
          </div>
          {(
            [
              ["launch", "Launch ascent", "#8fd6ff"],
              ["nominal", "Nominal", "#2fbf71"],
              ["perturbed", "Perturbed", "#e0533d"],
              ["mitigation", "Mitigation", "#f2c14e"],
              ["threatOrbit", "Threat orbit", "#8892a6"],
              ["failure", "Failure case", "#ff3b30"],
              ["conjunction", "TCA marker", "#ff5a4d"],
              ["cascade", "Cascade", "#ff8a5c"],
            ] as [keyof SceneToggles, string, string][]
          ).map(([k, label, tone]) => (
            <label key={k}>
              <input
                type="checkbox"
                checked={toggles[k]}
                onChange={() => onToggle(k)}
              />
              <span style={{ color: toggles[k] ? tone : undefined }}>{label}</span>
            </label>
          ))}
        </fieldset>

        <fieldset>
          <legend>Objects</legend>
          <label>
            <input
              type="checkbox"
              checked={filters.payload}
              onChange={(e) => onFilter({ payload: e.target.checked })}
            />
            <span style={{ color: CATEGORY_COLOURS.PAYLOAD_ACTIVE }}>Payloads</span>
          </label>
          <label>
            <input
              type="checkbox"
              checked={filters.debris}
              onChange={(e) => onFilter({ debris: e.target.checked })}
            />
            <span style={{ color: CATEGORY_COLOURS.DEBRIS }}>Debris</span>
          </label>
          <label>
            <input
              type="checkbox"
              checked={filters.rocketBody}
              onChange={(e) => onFilter({ rocketBody: e.target.checked })}
            />
            <span style={{ color: CATEGORY_COLOURS.ROCKET_BODY }}>Rocket bodies</span>
          </label>
          <label>
            <input
              type="checkbox"
              checked={filters.leo}
              onChange={(e) => onFilter({ leo: e.target.checked })}
            />
            <span>LEO</span>
          </label>
          <label>
            <input
              type="checkbox"
              checked={filters.meo}
              onChange={(e) => onFilter({ meo: e.target.checked })}
            />
            <span>MEO</span>
          </label>
          <label>
            <input
              type="checkbox"
              checked={filters.geoHeo}
              onChange={(e) => onFilter({ geoHeo: e.target.checked })}
            />
            <span>GEO / HEO</span>
          </label>
          <input
            className="search"
            placeholder="Search name or NORAD"
            value={filters.search}
            onChange={(e) => onFilter({ search: e.target.value })}
          />
        </fieldset>
      </div>
    </div>
  );
}


/* ------------------------------------------------------ intelligence panel */

/**
 * Phase 2/3 output for THIS encounter: a calibrated interval and why.
 *
 * The number that matters is the margin — the miss distance divided by the
 * combined uncertainty. It is the only figure here that answers "should anyone
 * act on this?", and it is deliberately shown next to the caveat that this is a
 * propagation-consistency estimate rather than a covariance, because a reader
 * who mistakes it for one would read it as a collision probability. There is no
 * collision probability anywhere in this system, by design.
 */
export function IntelligencePanel({ intel }: { intel: Intelligence }) {
  const margin = intel.marginRatio;
  const tone =
    margin === null
      ? undefined
      : margin < 1
        ? "#ff5a4d"
        : margin < 3
          ? "#ffc94d"
          : "#2fbf71";
  const pct = Math.round(intel.nominalCoverage * 100);

  return (
    <Panel
      title="Predicted uncertainty"
      tag={{ text: `${pct}% CONFORMAL`, tone: "#5ad1ff" }}
    >
      <Row
        k="Primary"
        v={`${intel.primary.pointKm.toFixed(3)} km`}
        tone="#ffc94d"
      />
      <Row
        k={`  ${pct}% interval`}
        v={`${intel.primary.lowKm.toFixed(3)} – ${intel.primary.highKm.toFixed(3)} km`}
      />
      <Row
        k="Secondary"
        v={`${intel.secondary.pointKm.toFixed(3)} km`}
        tone="#5ad1ff"
      />
      <Row
        k={`  ${pct}% interval`}
        v={`${intel.secondary.lowKm.toFixed(3)} – ${intel.secondary.highKm.toFixed(3)} km`}
      />
      <div className="sep" />
      <Row k="Combined (quadrature)" v={`${intel.combinedKm.toFixed(3)} km`} />
      <Row k="Miss distance" v={`${intel.missKm.toFixed(3)} km`} />
      <Row
        k="Margin"
        v={margin === null ? "—" : `${margin.toFixed(1)}× uncertainty`}
        tone={tone}
      />
      <div className="sep" />
      <Row k="Horizon" v={`${(intel.horizonDays * 24).toFixed(2)} h`} />
      <Row k="Trained on" v={`${intel.trainedOn.toLocaleString()} pairs`} />
      <Row k="Calibrated on" v={`${intel.calibratedOn.toLocaleString()} pairs`} />
      <Row k="Split" v={intel.split} />

      <details className="rejected">
        <summary>
          Against a physics-only baseline
          {intel.beatsPhysicsBaseline ? " — learned model wins" : " — no gain"}
        </summary>
        {/* The ladder is the answer to "does the ML earn its place?". A learned
            model that cannot beat a two-parameter power law in propagation
            interval has no business being in the pipeline, so the comparison
            ships with the result instead of living in a report. */}
        <table className="ladder">
          <thead>
            <tr>
              <th>model</th>
              <th>MAE (dex)</th>
              <th>R²</th>
              <th>typical error</th>
            </tr>
          </thead>
          <tbody>
            {intel.ladder.map((m) => (
              <tr key={m.name} className={m.isPhysicsOnly ? "phys" : undefined}>
                <td>{m.name}</td>
                <td>{m.maeLogDex.toFixed(4)}</td>
                <td>{m.r2.toFixed(3)}</td>
                <td>{m.medianFactorError.toFixed(2)}×</td>
              </tr>
            ))}
          </tbody>
        </table>
        {intel.improvementOverPhysicsPct !== null && (
          <p className="note">
            The learned model reduces mean absolute error by{" "}
            <b>{intel.improvementOverPhysicsPct.toFixed(1)}%</b> against the
            physics-only power law
            {intel.ladder.find((m) => m.fittedExponent !== undefined) && (
              <>
                {" "}
                (fitted growth exponent{" "}
                {intel.ladder
                  .find((m) => m.fittedExponent !== undefined)!
                  .fittedExponent!.toFixed(3)}
                , i.e. error ∝ dt<sup>n</sup>)
              </>
            )}
            . Physics still determines every orbital state; the model predicts
            only how much to distrust one.
          </p>
        )}
        <Row
          k="Test-fold coverage"
          v={`${(intel.testCoverage.empirical * 100).toFixed(1)}% of ${
            intel.testCoverage.nominal * 100
          }%`}
          tone={
            intel.testCoverage.verdict === "calibrated" ? "#2fbf71" : "#ffc94d"
          }
        />
        <Row k="Verdict" v={intel.testCoverage.verdict} />
        <p className="note">
          Coverage measured on the held-out test fold — data the model was
          neither fitted nor calibrated on. An interval checked only on its own
          calibration fold has not been checked.
        </p>
      </details>

      <details className="rejected">
        <summary>What drives this prediction</summary>
        <p className="note">{intel.summary}</p>
        <ul>
          {intel.globalImportance.slice(0, 5).map((f) => (
            <li key={f.feature}>
              <b>{f.feature}</b> &mdash; {f.deltaMae.toFixed(4)} MAE (dex) when
              permuted, ±{f.sd.toFixed(4)}
            </li>
          ))}
        </ul>
        <p className="note">
          Local attribution for the demonstration satellite, in dex of predicted
          error:
        </p>
        <ul>
          {intel.localContributions.slice(0, 4).map((f) => (
            <li key={f.feature}>
              <b>{f.feature}</b> {f.contributionDex >= 0 ? "+" : ""}
              {f.contributionDex.toFixed(3)}
            </li>
          ))}
        </ul>
      </details>

      <p className="note">{intel.caveat}</p>
      <p className="note dim">{intel.model}</p>
    </Panel>
  );
}

/* ----------------------------------------------------------- failure panel */

/**
 * The solved velocity error and what it does.
 *
 * The point of this panel is the word SOLVED. The error was not picked to make
 * a collision happen: the search swept the RSW error space and refined around
 * the minimum, and the magnitude reported here is what came out. When the
 * minimum does not reach the contact threshold, the panel says "closest
 * approach" and no collision is claimed.
 */
export function FailurePanel({
  failure,
  cascade,
  tS,
}: {
  failure: FailureSolution;
  cascade: CascadeResult;
  tS: number;
}) {
  const [r, s, w] = failure.dvRswMs;
  const occurred = tS >= failure.tcaOffsetS;
  const tone = failure.impact ? "#ff3b30" : "#ffc94d";

  return (
    <Panel
      title="Failure case"
      tag={{
        text: failure.impact ? (occurred ? "IMPACT" : "IMPACT PREDICTED") : "NEAR MISS",
        tone,
      }}
    >
      <Row k="Solved error" v={`${failure.deltaVMs.toFixed(4)} m/s`} tone={tone} />
      <Row k="  radial" v={`${r >= 0 ? "+" : ""}${r.toFixed(4)} m/s`} />
      <Row k="  along-track" v={`${s >= 0 ? "+" : ""}${s.toFixed(4)} m/s`} />
      <Row k="  cross-track" v={`${w >= 0 ? "+" : ""}${w.toFixed(4)} m/s`} />
      <Row k="Occurs at" v={formatDuration(failure.errorEpochS)} />
      <div className="sep" />
      <Row k="Miss without error" v={`${failure.baselineMissKm.toFixed(3)} km`} />
      <Row
        k="Miss with error"
        v={`${failure.minMissKm.toFixed(4)} km`}
        tone={tone}
      />
      <Row
        k="Contact threshold"
        v={`${failure.contactThresholdKm.toFixed(2)} km`}
      />
      <Row
        k="Relative speed"
        v={`${failure.relativeSpeedKmS.toFixed(3)} km/s`}
      />
      <Row k="Evaluations" v={failure.evaluations.toLocaleString()} />
      <div className="sep" />
      <Row k="Fragments" v={String(cascade.fragmentCount)} />
      <Row
        k="New close approaches"
        v={`${cascade.conjunctionCount} within ${cascade.screeningThresholdKm.toFixed(0)} km`}
        tone={cascade.conjunctionCount > 0 ? "#ffc94d" : undefined}
      />
      <Row k="Re-entered" v={String(cascade.reentered)} />
      <p className="note">{failure.note}</p>
    </Panel>
  );
}

/* ----------------------------------------------------------- cascade panel */

/** Fragment cloud growth, from the propagated states rather than a guess. */
export function CascadePanel({
  cascade,
  spec,
  tS,
}: {
  cascade: CascadeResult;
  spec: CascadeSpec;
  tS: number;
}) {
  const dt = tS - cascade.startS;
  const last = cascade.timesS.length - 1;
  const stepS = last > 0 ? cascade.timesS[1] - cascade.timesS[0] : 1;
  const i = Math.min(Math.max(Math.round(dt / stepS), 0), last);
  const live = dt >= 0;
  const radius = cascade.cloudRadiusKm[i] ?? 0;

  return (
    <Panel
      title="Cascade"
      tag={{
        text: live ? "PROPAGATING" : "ARMED",
        tone: live ? "#ff8a5c" : "#7f8ea3",
      }}
    >
      <Row k="Fragments" v={String(cascade.fragmentCount)} />
      <Row
        k="Cloud spread (rms)"
        v={live ? `${radius.toFixed(1)} km` : "—"}
        tone="#ff8a5c"
      />
      <Row
        k="At"
        v={live ? `${(dt / 60).toFixed(1)} min after impact` : "before impact"}
      />
      <Row
        k="Spread at end"
        v={`${(cascade.cloudRadiusKm[last] ?? 0).toFixed(1)} km`}
      />
      <Row k="Ejection sigma" v={`${(spec.velocitySigmaKmS * 1000).toFixed(0)} m/s`} />
      <Row k="Propagator" v={cascade.propagator.split(" (")[0]} />
      <details className="rejected">
        <summary>Assumptions</summary>
        <ul>
          {spec.assumptions.map((a) => (
            <li key={a.name}>
              <b>{a.name.replaceAll("_", " ")}</b> = {a.value} {a.unit} &mdash;{" "}
              <em>{a.kind.replaceAll("_", " ").toLowerCase()}</em>. {a.rationale}
            </li>
          ))}
        </ul>
      </details>
      <p className="note">{spec.disclaimer}</p>
      <p className="note dim">{cascade.propagator}</p>
    </Panel>
  );
}

/* ---------------------------------------------------------------- ADR panel */

/**
 * Active debris removal, from the Phase 5 prioritiser.
 *
 * Phase 5 built this and nothing surfaced it until now. Two things are stated
 * on the panel rather than buried: the exposure figure is a BROAD-PHASE pair
 * count, which is a necessary condition for an encounter and not a confirmed
 * conjunction, and the transfer cost is one impulse from the vis-viva equation
 * rather than a mission design.
 */
export function AdrPanel({
  adr,
  selectedIndex,
  onSelect,
}: {
  adr: AdrPlan;
  selectedIndex: number;
  onSelect: (i: number) => void;
}) {
  const t = adr.targets[selectedIndex];

  return (
    <Panel
      title="Debris removal"
      tag={{ text: `${adr.targets.length} RANKED`, tone: "#5ad1ff" }}
    >
      <div className="options">
        {adr.targets.slice(0, 5).map((d, i) => (
          <button
            key={d.noradId}
            className={`option${i === selectedIndex ? " on" : ""}`}
            onClick={() => onSelect(i)}
          >
            <span className="oname">
              {d.name ?? `NORAD ${d.noradId}`}
              {!d.feasible && <em className="pareto">infeasible</em>}
            </span>
            <span className="ometa">
              score {d.score.toFixed(3)} &middot; {d.deltaVMs.toFixed(0)} m/s
            </span>
          </button>
        ))}
      </div>

      {t && (
        <>
          <div className="sep" />
          <Row k="Target" v={String(t.noradId)} tone="#9aa4b2" />
          <Row
            k="Current orbit"
            v={`${t.perigeeAltKm.toFixed(0)} – ${t.apogeeAltKm.toFixed(0)} km`}
          />
          <Row k="Disposal perigee" v={`${t.targetPerigeeKm.toFixed(0)} km`} />
          <Row k="Strategy" v={t.method} />
          <Row k="Delta-v" v={`${t.deltaVMs.toFixed(1)} m/s`} tone="#f2c14e" />
          <Row k="Transfer time" v={`${t.transferHours.toFixed(2)} h`} />
          <Row
            k="Remaining lifetime"
            v={
              t.lifetimeYears >= 1000
                ? `${(t.lifetimeYears / 1000).toFixed(1)}k yr`
                : `${t.lifetimeYears.toFixed(0)} yr`
            }
            tone={t.lifetimeYears > 100 ? "#ff5a4d" : undefined}
          />
          <Row
            k="Screening exposure"
            v={`${t.screeningExposure.toLocaleString()} pairs`}
          />
          <div className="sep" />
          {Object.entries(t.components).map(([k, v]) => (
            <Row
              key={k}
              v={v.toFixed(3)}
              k={`  ${k.replaceAll("_", " ")}`}
            />
          ))}
          {t.notes.map((n) => (
            <p className="note" key={n}>
              {n}
            </p>
          ))}
        </>
      )}

      <details className="rejected">
        <summary>How this ranking was produced</summary>
        <ul>
          {Object.entries(adr.weights).map(([k, v]) => (
            <li key={k}>
              <b>{k.replaceAll("_", " ")}</b> — weight {(v * 100).toFixed(0)}%
            </li>
          ))}
        </ul>
        <p className="note">
          {adr.candidatesConsidered.toLocaleString()} debris candidates.
          Broad phase: {adr.screening.possiblePairs.toLocaleString()} possible
          pairs &rarr; {adr.screening.afterShellFilter.toLocaleString()} after
          the shell filter &rarr;{" "}
          {adr.screening.afterOrbitPathFilter.toLocaleString()} after the
          orbit-path filter, in {adr.screening.seconds.toFixed(2)} s.
        </p>
        <p className="note">{adr.exposureBasis}</p>
      </details>
      <p className="note">{adr.disclaimer}</p>
    </Panel>
  );
}

/* ------------------------------------------------------------ launch panel */

/** Ascent readout. Labelled kinematic everywhere, because that is what it is. */
export function LaunchPanel({ launch, tS }: { launch: LaunchSpec; tS: number }) {
  const flying = tS < launch.durationS;
  return (
    <Panel
      title="Launch"
      tag={{ text: "KINEMATIC", tone: "#8fd6ff" }}
    >
      <Row k="Site" v={launch.site} />
      <Row
        k="Coordinates"
        v={`${launch.latitudeDeg.toFixed(3)}°, ${launch.longitudeDeg.toFixed(3)}°`}
      />
      <Row k="Profile" v={`${launch.durationS.toFixed(0)} s to insertion`} />
      <Row k="Insertion altitude" v={`${launch.endAltitudeKm.toFixed(1)} km`} />
      <Row
        k="Phase"
        v={flying ? "ascent" : "on orbit"}
        tone={flying ? "#8fd6ff" : "#2fbf71"}
      />
      <p className="note">{launch.note}</p>
    </Panel>
  );
}

/**
 * Trajectory divergence, in kilometres.
 *
 * The visual point of the scenario is that a small velocity error grows into a
 * large separation - but "large" here is tens of kilometres, which is under
 * 0.006 Earth radii and therefore invisible at the presentation camera. Showing
 * the number is the honest way to convey it; scaling the geometry up would be
 * exaggerating physics for effect.
 */
export function DivergencePanel({
  perturbedKm,
  mitigationKm,
  missDistanceKm,
}: {
  perturbedKm: number | null;
  mitigationKm: number | null;
  missDistanceKm: number | null;
}) {
  return (
    <Panel title="Trajectory divergence">
      <Row
        k="Perturbed vs nominal"
        v={perturbedKm === null ? "—" : `${perturbedKm.toFixed(3)} km`}
        tone="#e0533d"
      />
      <Row
        k="Mitigation vs nominal"
        v={mitigationKm === null ? "—" : `${mitigationKm.toFixed(3)} km`}
        tone="#f2c14e"
      />
      {missDistanceKm !== null && (
        <>
          <div className="sep" />
          <Row k="Miss at TCA" v={`${missDistanceKm.toFixed(3)} km`} />
        </>
      )}
      <p className="note">
        Separations of tens of kilometres are under 0.006 Earth radii, so they
        are sub-pixel at this camera. The figures are reported rather than
        exaggerated for effect.
      </p>
    </Panel>
  );
}
