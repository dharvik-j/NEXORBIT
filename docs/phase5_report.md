# PHASE 5 — MITIGATION, ADR & MANOEUVRE OPTIMISATION REPORT

**Phase:** 5 · **Foundation:** Phase 4 @ `f358488` · **Date:** 2026-08-29
**Tests:** 278 passing (20 + 22 + 48 + 35 + 76 + 77)

Detail in `phase5_architecture.md`, `phase5_mitigation.md`, `phase5_adr.md`.

---

## 1. What was built

The full pipeline the brief specifies, end to end:

```
orbital state -> conjunction -> ML uncertainty -> candidate manoeuvres
 -> ΔV -> post-manoeuvre propagation -> residual risk
 -> secondary screening -> trade-off -> ranked options
```

Seven modules under `noack/mitigation/`, 77 new tests, 6 figures, 8 reproducible
scenarios.

## 2. The central scientific problem, and its resolution

**SGP4 propagates a TLE, not an arbitrary Cartesian state.** After a burn there is
no TLE for the new orbit. Refitting one would introduce kilometre-scale fit error
against a metre-scale manoeuvre effect; integrating numerically would introduce a
second propagator, so the before/after difference would partly measure the
propagator change rather than the burn — which brief §4 forbids.

**Resolution:** keep SGP4 as the sole trajectory source and propagate the
manoeuvre as a linear perturbation via the Clohessy–Wiltshire state transition
matrix. The nominal trajectory stays pure SGP4, so any measured difference is
caused by the burn and nothing else.

**Validated against RK4 integration of two-body + J2** (a validation reference
that never produces a result): **< 0.6% relative error across the entire
avoidance regime**, rising to 2.0% only at 1 m/s over 24 h, which is flagged.

### A frame bug this caught

The first implementation rotated the deviation using the RSW basis at the *burn*
epoch. CW components rotate *with the orbit*, so the basis must be taken at the
*current* epoch. Validation showed correct magnitude with a nearly reversed
direction — **178% vector error at one orbit**. Exactly the class of silent frame
fault Phase 1 found in SDARC, caught only because the model was checked against
an independent integration.

## 3. Manoeuvre methods implemented

Six directions (along-track ±, radial ±, cross-track ±) plus an explicit
no-manoeuvre control, over a 7-point ΔV grid — 43 candidates per scenario.

A grid rather than a gradient solve, deliberately: the objective includes
secondary risk, which is **discontinuous** in the burn (a manoeuvre either does or
does not create a new approach). Gradient methods handle that badly; an exhaustive
sweep over a small physically meaningful space is cheaper and fully auditable.

## 4. Best classical baseline

**Along-track, and it is measured rather than assumed.** At equal ΔV (0.01 m/s,
4 h lead): along-track **+0.392 km**, radial **+0.034 km**, cross-track
**+0.001 km** — a **12×** and **400×** advantage.

The reason is in the CW solution: an along-track impulse produces a **secular**
displacement `−3·δv·t` that grows without bound; radial and cross-track produce
only bounded oscillation. Retrograde made things *worse* in this geometry, so both
signs are always evaluated.

## 5. Optimisation results

Multi-objective: residual risk, secondary risk, ΔV, burn time — each reported
separately, with a Pareto front computed before any weighting, and a configurable
composite that is never the only output.

**Secondary risk is a hard constraint, not a score penalty.** Scenario F rejected
**1 candidate for creating a closer approach than it resolved**. Across scenarios,
18–22 of 43 candidates are rejected, most for failing to improve the miss at all.

## 6. Warning-time result — the headline

| warning | ΔV to reach 5 km | propellant |
|---|---|---|
| 15 min | **unreachable within 200 m/s** | — |
| 1 h | 2.862 m/s | 344.7 g |
| 24 h | 1.520 m/s | 183.2 g |
| 72 h | 0.659 m/s | 79.4 g |

**72× more warning → ~4× less ΔV**, fitted `ΔV ∝ t^−0.34`.

Stated as a scenario pair on the *same threat*:

- **15 min warning:** best burn achieves 1.190 → **1.191 km**. Nothing.
- **72 h warning:** 0.05 m/s achieves 1.190 → **29.756 km** for **6 grams**.

CW's pure secular term predicts `t^−1`; the measured `t^−0.34` shortfall is real —
at a crossing conjunction, along-track displacement is largely parallel to the
primary's own velocity, and only the component perpendicular to the *relative*
velocity converts into miss distance.

## 7. ADR capabilities

Single retrograde impulse at apogee to a 250 km disposal perigee. Validated
against vis-viva: 800 → 250 km = **149.9 m/s**, matching published values.

Priority score is a transparent weighted sum of five bounded components, all
returned, weights configurable. **The cheapest target ranks fifth** — the low
rocket body is cheap to deorbit but sits outside the congested band and decays on
its own, so removal buys little. The score exposes that trade rather than hiding
it.

ΔV is the **orbital transfer cost only**. Rendezvous, capture, and the servicer's
own conjunction exposure are not modelled.

## 8. Monte Carlo results

| position σ | success (≥1 km) | worse than baseline |
|---|---|---|
| 0.1 km | 100.0% | 0.0% |
| 0.5 km | 96.0% | 2.0% |
| 2.0 km | **82.7%** | **13.3%** |

Perturbs position (anisotropic RSW), ΔV magnitude (5%), pointing (2°), timing
(30 s). **A nominally-working manoeuvre fails 17% of the time at 2 km state
uncertainty and makes things worse 13% of the time.**

Scenario H reports a `margin_ratio` of **0.83×** — post-manoeuvre miss below the
predicted uncertainty, so the manoeuvre cannot be claimed to have worked.

## 9. Performance

| stage | measured |
|---|---|
| single candidate evaluation (6 h window, 10 s coarse) | ~0.14 s |
| full 43-candidate sweep | 5.6–13.0 s |
| 96 h window sweep | 8.8–32.7 s |
| Monte Carlo, 150 samples | 4.6–4.9 s |
| scenario construction (phasing search) | 7 s |
| full test suite (278) | 74 s |

Practical on a 16–32 GB laptop; peak memory never exceeded a few hundred MB.
**No C++ introduced.** The cost is dominated by repeated SGP4 calls inside the
Python coarse loop — the same algorithmic target Phase 4 identified, and
vectorising it remains free before any language change.

## 10. Limitations

1. **Linear post-manoeuvre model.** Valid below ~1% for ΔV ≤ 0.1 m/s; degrades to
   2% at 1 m/s over 24 h. Large burns (ADR-scale, 100+ m/s) are **outside** its
   validity and the ADR ΔV figures are computed analytically, not propagated.
2. **Impulsive burns only.** No finite-burn, attitude slew, or minimum-impulse-bit.
3. **Secondary screening is against supplied neighbours**, not the full catalogue.
   Wiring it to the Phase 4 pipeline is straightforward but was not done here.
4. **Orbital lifetime is a ranking aid**, not a lifetime. No ballistic coefficient,
   no solar activity.
5. **Fragmentation is not the NASA standard breakup model** and is labelled as an
   assumption throughout.
6. **ML uncertainty remains a scalar** with no directional structure (Phase 3 L-2).
   The Monte Carlo splits it anisotropically using a *stated assumption*, not a
   measurement.
7. **All scenarios are synthetic** and flagged `synthetic=True`.
8. **No RL was attempted**, per the brief. The classical baseline is exact for
   this problem class, and Phase 2 recorded why RL is not yet formulable.

## 11. Scientific confidence

**MEDIUM–HIGH for the manoeuvre mechanics, MEDIUM for the recommendations.**

Higher for mechanics: the dynamics are validated against independent integration,
ΔV against vis-viva and the rocket equation, the direction result falls out of
theory and was measured, and two real bugs (frame epoch, non-monotonic bisection)
were found and fixed rather than worked around.

Still MEDIUM for recommendations: the uncertainty input is a proxy (Phase 3 L-1),
secondary screening is not yet against the full catalogue, and no external
conjunction or manoeuvre dataset exists here to validate against.

## 12. Phase 6 readiness

**Ready.** The serialisable outputs Phase 6 needs already exist:
`ManeuverEvaluation` (baseline vs post-manoeuvre miss, TCA, ΔV vector, burn point,
secondary events), `RankedOption` (objectives, Pareto flag, rejection reason),
`RemovalPlan`, `MonteCarloResult`, and the eight scenarios as reproducible
fixtures.

**Open before Phase 6:**

1. **NOACK's license** — open since Phase 1, still the user's decision.
2. Wire secondary screening to the full Phase 4 catalogue.
3. Vectorise the coarse propagation loop — the standing algorithmic target.
4. Decide whether Phase 6 renders Monte Carlo spread or only the nominal
   trajectory; showing only the nominal would misrepresent scenario H.
