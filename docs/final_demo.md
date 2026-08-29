# NOACK — DEMONSTRATION SCRIPT

A seven-minute walkthrough. Every figure quoted here is read off the running
system, not from these notes; if a number on screen disagrees with a number
below, the screen is right and this document is stale.

---

## 0. Before you start

```bash
python experiments/phase6/build_scenario.py
```

Then, from `web/`:

```bash
npm run dev
```

The bundle is committed, so the build step is only needed after changing the
backend. Nothing here requires network access at runtime, and no credential is
needed at any point.

---

## 1. Opening frame — "this is a real catalogue" (45 s)

The globe is **NASA Blue Marble Next Generation** imagery with **Black Marble**
city lights on the night side, oriented by **GMST at the scenario epoch** so the
continents sit correctly under objects that live in the quasi-inertial TEME
frame. Point at the terminator: it is a lighting computation against a fixed sun
direction, not a texture.

Rotate to show the object field. **2,001 real catalogued objects** from
CelesTrak GP, drawn from a catalogue of **19,141 distinct objects** after
de-duplication, each at a position produced by SGP4 at an explicit epoch.

> Click any object. The panel shows its NORAD id, its real epoch, its **data age
> in days**, and its freshness band. Say out loud: *every object on this screen
> is a real object except one, and that one is labelled.*

**What to avoid claiming:** that this is a live feed. It is a frozen bundle
built from real public data at a fixed epoch. The status bar says
`LOCAL BUNDLE`.

## 2. The launch (30 s)

Press **Play**. The pale blue ascent trace grows from **Kourou**.

Say plainly what it is: a **kinematic profile**, not a trajectory model. There
is no thrust, no staging, no drag. Two things about it are real — the pad is the
published geodetic coordinate rotated into TEME, and the end of the curve is
*exactly* the SGP4 insertion state, to within 10 mm. Everything between them is
a display choice.

> This is the honest version of something the reference project got wrong: its
> "ascent physics" reported 186 km/s average speeds and put "500 km" at 5,611 km
> altitude. The lesson taken was not to build a better fake.

## 3. Nominal orbit and the conjunction (60 s)

The green path is the demonstration satellite, `NOACK-DEMO-1`, propagated by the
canonical engine. It is **simulated** and says so in the panel, in the schema,
and in the tests.

Jump to **Conjunction detected**. The threat is **29750 FENGYUN 1C DEB** —
real catalogue data, real elements, real provenance.

| | |
|---|---|
| Miss distance | **4.830 km** |
| Relative speed | **14.793 km/s** |
| TCA | T+01:35:48 |

At 14.8 km/s these two objects are inside 50 km of each other for under seven
seconds. That is why the TCA is refined by golden section rather than read off a
sampled grid.

## 4. What the model knows, and what it refuses to say (75 s)

Open **Predicted uncertainty** on the left.

| | |
|---|---|
| Primary | 0.027 km, 90% interval 0.006 – 0.116 km |
| Secondary | 0.019 km, 90% interval 0.004 – 0.100 km |
| Combined (quadrature) | 0.033 km |
| **Margin** | **145.4× the uncertainty** |

The interval is a **split conformal** interval with the finite-sample
correction, calibrated on a fold the model never trained on, with the split
**grouped by orbital population** so a near-twin of a training object cannot
leak into calibration.

Expand **What drives this prediction**. The sentence is generated from measured
permutation importance and measured partial-dependence direction — it is not a
written-in story. The top drivers are the propagation horizon, inclination and
apogee altitude.

> **The most important line on this panel is the caveat.** This is a
> TLE-to-TLE propagation-consistency estimate. It is not true position error and
> it is **not a covariance**. Public element sets carry no covariance, so this
> system computes **no collision probability anywhere** — and a test greps the
> shipped manifest to make sure nobody quietly adds one.

## 5. Mitigation (60 s)

Open **Mitigation**. 67 candidates were evaluated; 5 are viable.

The selected option is **along-track posigrade, 20 m/s**, moving the miss from
**4.830 km to 37.904 km** for **2.40 kg** of propellant.

Three things to point at:

1. **The target is a constraint, not a preference.** An earlier version of the
   optimiser happily selected 0.001 m/s because it "improved" the miss — by one
   metre. Mitigation must *reach* a safe separation, set here at 3× the baseline
   miss or 15 km, whichever is larger.
2. **Secondary screening is a hard constraint.** Every candidate is re-screened
   against neighbouring objects, and a manoeuvre that creates a worse approach
   than it solves is rejected with a stated reason. Open **rejected** to show
   the reasons are real text, not a flag.
3. **Same engine before and after.** The 4.830 and the 37.904 come from the same
   evaluator, so the difference measures the manoeuvre rather than a change of
   propagator. A test pins the null manoeuvre to reproduce the baseline to one
   part in 10¹².

Press **Apply mitigation**. Note the divergence panel reports the separation as
a *number*: tens of kilometres is under 0.006 Earth radii and genuinely
sub-pixel at this camera. Nothing is scaled up for effect.

## 6. The failure case — the part that matters (90 s)

Enable **Failure case** in the trajectory toggles.

This is the inverse question. Not *what manoeuvre avoids this?* but **what
velocity error causes it?** — and the answer is **solved**, not chosen:

| | |
|---|---|
| Solved error | **3.617 m/s** RSW `[+0.63, −2.19, −2.81]` m/s |
| Occurs at | T+00:19:08 |
| Miss without it | 4.830 km |
| **Miss with it** | **0.059 km** |
| Contact threshold | 0.200 km |
| Evaluations | **1,126** |

Walk through how that number was produced, because the honesty of the whole
demonstration rests on it:

- The search sweeps the along-track × cross-track plane, then refines in all
  three RSW axes around the incumbent, four passes.
- Miss distances come from the **Phase 5 evaluator**, the same one the
  mitigation ranking uses, on a narrow window sampled at 2 s — because at
  14.8 km/s a 10 s bracket can step straight over the encounter.
- The error epoch is placed where cross-track authority peaks. In the CW model
  the cross-track response is `(δv_W/n)·sin(n·Δt)`, so a badly timed error needs
  a much larger magnitude. An earlier version placed it at `n·Δt = 5.89 rad`,
  where `|sin| = 0.39`, and the solver ran to the edge of its box chasing
  **11.06 m/s** for a **1.95 km** miss. Choosing the epoch properly brought the
  same encounter down to **3.62 m/s** and **59 m**.
- The `IMPACT` tag appears only because 0.059 km ≤ 0.200 km. Had the search
  bottomed out above the threshold, the panel would read `NEAR MISS` and no
  collision would be claimed.

> **The crash is a consequence of the state, not an animation.** The marker sits
> where the solved trajectory actually reaches its minimum separation, which is
> a different point from the baseline conjunction marker.

## 7. Cascade (45 s)

Enable **Cascade** and let the clock run past impact.

**120 fragments**, each an integrated state — two-body + J2, because fragments
have no element set for SGP4 to consume, and the manifest says so. An earlier
version extrapolated them in straight lines from the impact point, which is fine
for seconds and wrong within a minute.

The cloud spreads from 0 to **987 km rms** over the hour, and re-screening the
cloud against the catalogue finds **27 new close approaches within 25 km**.

Open **Assumptions**. The 80 m/s ejection sigma is labelled a
`SCENARIO ASSUMPTION` with a rationale, and the disclaimer states plainly that
this is **not** the NASA standard breakup model and makes no claim about real
fragment yield or size distribution.

## 8. Closing (30 s)

Three sentences worth ending on:

1. Every object on screen sits at a position the canonical engine computed; the
   browser interpolates between samples and never propagates.
2. Every number in the HUD traces to a computation or a source field, and where
   an input was a choice it is labelled as one.
3. The system reports miss distance, relative speed and a calibrated interval —
   and refuses to report a collision probability it has no covariance to
   support.

---

## Failure modes during a live demo

| If | Then |
|---|---|
| The page is blank | The bundle is missing. The boot screen names the command. |
| Status bar shows a fallback warning | A configured live API was unreachable; the frozen bundle loaded. Nothing is lost. |
| Frame rate drops | The render scale governor steps down automatically. The FPS figure is measured, never asserted. |
| Someone asks for collision probability | Explain why there is none. That answer is the strongest part of the demo, not a gap in it. |
| Someone asks if the launch is real physics | It is not, and the panel already says `KINEMATIC`. Say so first, before being asked twice. |
