# PHASE 6 — 3D ORBITAL COMMAND CENTER

**Foundation:** Phase 5 @ `dcdbb92` · **Date:** 2026-08-29
**Tests:** 278 Python + 35 frontend = **313 passing**
**Stack:** React 18 · TypeScript 5.6 · three.js 0.169 · React Three Fiber 8 · Vite 5

---

## 1. Architecture — the frontend is not a second orbital engine

```
Python (canonical)                     Browser (presentation)
  SGP4 / Phase 1-5  ──►  frozen bundle  ──►  adapter  ──►  R3F / WebGL
                         states.f32                        interpolate only
```

**Every position in the bundle came from the canonical SGP4 engine, in TEME, at
an explicit epoch.** The browser never propagates, never converts a frame, and
never invents a coordinate. `noack/export/scenario.py` writes the bundle;
`web/src/sim/interpolate.ts` is the only place that touches positions at
runtime, and its docstring states plainly that it is display smoothing, not
physics.

Linear interpolation across a 30 s sample introduces ~1 km of sagitta error at
LEO radius — 0.015% of the orbit radius, sub-pixel at the presentation camera.

**Bundle:** 9.68 MB — `states.f32` 8.47 MB (2,002 objects × 361 epochs × 3
float32), plus objects/trajectories/events/mitigation/timeline/manifest JSON.
Fully local; no external API is a runtime dependency (§17).

## 2. The flagship scenario

| | |
|---|---|
| **Demo satellite** | `NOACK-DEMO-1` (99001), **SIMULATED**, gold, 858–860 km, 73.7° |
| **Threat** | **29750 FENGYUN 1C DEB — REAL catalogue data**, 835 km, 98.7° |
| **Conjunction** | **4.830 km** miss at T+01:35:48, **14.793 km/s** relative |
| **Controlled error** | 0.35 m/s along-track, applied via the Phase 5 CW machinery |
| **Mitigation** | along-track posigrade **20 m/s → 37.894 km**, 2.40 kg propellant |
| **Cascade** | 120 fragments, bounded, assumptions labelled |

The demo satellite's orbit was **solved analytically**, not searched: pick an
encounter time, ask the engine where the threat actually is, then solve
`A·sinΩ + B·cosΩ = C` for the orbital plane through that point. A 2-D grid
search over node and phase had bottomed out at 24.9 km.

**The threat is real.** Its elements, epoch, provenance and object type come
from CelesTrak. Only the demonstration satellite is synthetic, and it is
labelled `SIMULATED` in the object panel, the data schema, and the tests.

## 3. Rendering strategy

- **One draw call for all 2,002 objects** — a single `THREE.Points` with
  per-vertex colour and size. No React component per object, no React state in
  the render loop.
- Positions written straight into the geometry's typed array each frame.
- Filters flip a `Uint8Array` visibility byte and write hidden objects
  off-scene, rather than rebuilding geometry mid-frame.
- **Earth is a baked texture**, not a live shader (see §5).
- Trajectories are `BufferGeometry` polylines built once from the engine's own
  samples, with `setDrawRange` for progressive reveal.

**Measured scene:** 13 draw calls · 10,288 triangles · 4,602 points.

## 4. Performance — measured, with an important caveat

**The harness cannot measure frame rate here.** The browser pane is hidden
except during capture, and a hidden tab has `requestAnimationFrame` throttled to
~1 Hz — R3F's `<Canvas>` does not even mount its children until the container
has non-zero measured size. The HUD's "FPS 1–5" readings were entirely that
artifact, not rendering cost.

So frame cost was measured **synchronously**, driving the renderer directly and
blocking on the GPU (`window.__noackBench`), which is independent of rAF:

| Measurement | Result |
|---|---|
| **GPU frame cost** | **0.063 ms** at 1574×885 (1.39 M pixels) |
| implied ceiling | ~15,000 FPS (i.e. vsync-bound in practice) |
| **CPU state update, all 2,002 objects** | **0.029 ms** (14.6 ns/object) |
| total per-frame budget used | **~0.09 ms of 16.6 ms** |
| GPU | Intel integrated (ANGLE / D3D11) |

At 60 FPS the update path has roughly **180× headroom**; the CPU cost is linear
in object count, so ~100,000 objects would still fit the frame budget before
GPU fill becomes the limit.

**Graceful degradation** is implemented rather than assumed: render scale steps
down when the measured rate falls below 30 FPS and recovers above 56 FPS. It
explicitly ignores samples taken while `document.hidden`, so a backgrounded tab
never degrades quality — a bug the first version had, which drove render scale
to 0.6 for no reason.

**No Web Workers.** They were considered and are not justified: the entire
per-frame CPU cost is 0.029 ms. Adding a worker would cost more in transfer and
complexity than it saves. The bundle is already typed-array shaped, so a worker
can be added later without changing the visualisation layer.

## 5. Three defects found and fixed by measurement

1. **Earth shader at 2 FPS.** The first Earth evaluated 6-octave 3D noise ~24
   times *per fragment* — ~2.4 billion hash operations per frame across 2.07 M
   pixels. The surface is static, so it is now baked once on the CPU into a
   512×256 texture. At 1024×512 the synchronous bake blocked the main thread
   long enough that React had not mounted after five seconds.
2. **Lighting rotated with the camera.** The lambert term dotted a *view-space*
   normal against a *world-space* sun direction. Now both normals are passed and
   each term uses the right one.
3. **Selection marker computed 2,000 positions to read one.** Replaced with a
   single `positionAt` call.

## 6. Real vs simulated (§15)

Enforced in three places, not just visually:

- Every `SpaceObjectRecord` carries `simulated: boolean`.
- The object panel shows a **SIMULATED** or **REAL DATA** tag, and the threat
  panel shows whether the secondary object is real catalogue data.
- Tests assert exactly one simulated object exists, that it is the demo
  satellite, and that the threat object is real and sourced from CelesTrak.

Provenance (source, format, epoch, data age, freshness band) is shown per object
and for the catalogue as a whole.

## 7. Honesty about the visual

A 20 m/s burn separates the trajectories by tens of kilometres — **under 0.006
Earth radii**, which is sub-pixel at the presentation camera. Rather than scale
the geometry up for drama (§19 forbids it), the interface reports the
**trajectory divergence in kilometres**, live: perturbed vs nominal, mitigation
vs nominal, and miss at TCA. Measured mid-scenario: 4.765 km and 272.303 km.

Nothing is named like a collision probability anywhere in the bundle, and a test
asserts it.

## 8. What is implemented

Space-view Earth with atmosphere, terminator, night-side lights, graticule ·
starfield · 2,002 real catalogue objects · gold demo satellite · red threat ·
green nominal / red perturbed / gold mitigation trajectories · TCA marker ·
bounded cascade fragments · object selection and inspection · search and filters
by type and regime · time controls (play, 1×/10×/60×/240×, scrub, reset) ·
six-step scenario timeline · follow-demo camera · threat panel · mitigation panel
with Pareto flags, rejection reasons and apply · divergence readout · provenance
panel · adaptive resolution.

**Not built, per §25:** no live APIs, no spacecraft commanding, no Phase 7
deployment work.

## 9. Limitations

1. Frame rate cannot be measured in this harness; the synchronous benchmark is
   the trustworthy figure and it is reported as such.
2. The Earth surface is procedural. It is a plausible planet, not a map, and is
   never presented as imagery.
3. Cascade fragments propagate ballistically from the impact point — valid for
   seconds, not an orbit, and labelled as display-only.
4. Scenario window is fixed at 3 h / 30 s; longer runs need a rebuild.
5. Bundle is 9.68 MB, loaded eagerly. Fine locally; Phase 7 should stream it.
6. The single JS chunk is 1.0 MB (280 kB gzipped) — no code splitting yet.

## 10. Reproduce

```bash
python experiments/phase6/build_scenario.py
```

```bash
npm --prefix web install && npm --prefix web run dev
```

Then open `http://localhost:5180`. Demo sequence: **Insertion → Nominal orbit →
Controlled error → Conjunction detected → Mitigation analysis → Time of closest
approach**, with *Apply mitigation* at any point.
