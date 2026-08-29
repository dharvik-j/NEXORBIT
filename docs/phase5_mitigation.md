# Phase 5 — Mitigation

## Manoeuvre model

Impulsive burns in the RSW frame: along-track (±), radial (±), cross-track (±),
plus an explicit **no-manoeuvre** option that is always evaluated so every
comparison has a control.

ΔV → propellant uses the Tsiolkovsky rocket equation with one constant-Isp stage,
exact under the impulsive assumption. Burn duration assumes constant thrust and
ignores mass loss during the burn — an **estimate**, labelled as one. Finite-burn
effects, attitude slew, and thruster minimum-impulse-bit are not modelled.

Default spacecraft: 260 kg wet, 40 kg propellant, Isp 220 s, 1 N thrust. These
are **defaults, not measurements of any real spacecraft**, and are configurable.

## Which direction? Measured, not assumed

Equal ΔV of 0.01 m/s, 4 h before TCA, baseline 0.870 km:

| direction | post miss (km) | gain (km) |
|---|---|---|
| **along-track posigrade** | **1.262** | **+0.392** |
| along-track retrograde | 0.502 | −0.368 |
| radial out | 0.903 | +0.034 |
| radial in | 0.836 | −0.034 |
| cross-track + | 0.870 | +0.001 |
| cross-track − | 0.869 | −0.001 |

**Along-track beats radial by ~12× and cross-track by ~400×.** Not an assumption —
it falls out of the CW solution, where an along-track impulse produces a
**secular** displacement `−3·δv·t` growing without bound, while radial and
cross-track impulses produce only bounded oscillation at the orbital frequency.

The retrograde burn makes things *worse* here. Direction sign matters and depends
on encounter geometry, which is why both signs are always evaluated.

## Secondary risk is a constraint, not a penalty

A manoeuvre that resolves the primary conjunction while creating a closer one is
**rejected**, not merely down-scored:

```
worst_secondary_km < post_miss_km   -> reject
worst_secondary_km < floor          -> reject
post_miss_km <= baseline_miss_km    -> reject (non-null manoeuvres only)
delta_v > propellant budget         -> reject
burn at or after TCA                -> reject
```

Scenario F (bystander placed along-track) produced exactly this: **1 candidate
rejected for creating a closer approach than it resolved.**

## Warning time

Same conjunction (1.190 km at T+93.18 h, 3.424 km/s). Smallest along-track burn
reaching a 5 km miss:

| warning | ΔV (m/s) | propellant (g) |
|---|---|---|
| 15 min | **not reachable within 200 m/s** | — |
| 30 min | **not reachable within 200 m/s** | — |
| 1 h | 2.862 | 344.7 |
| 6 h | 1.487 | 179.1 |
| 24 h | 1.520 | 183.2 |
| 48 h | 0.879 | 105.9 |
| 72 h | 0.659 | 79.4 |

**72× more warning needs ~4× less ΔV**, fitted as `ΔV ∝ t^−0.34`.

CW's secular term alone predicts `t^−1`. The shortfall is real and worth stating:
at a **crossing** conjunction the along-track displacement is largely parallel to
the primary's own velocity, and only the component perpendicular to the *relative*
velocity converts into miss distance. Displacement grows linearly with lead time;
miss distance does not follow one-for-one.

The scenario pair makes the operational point sharply:

- **Scenario C, 15 min warning:** the best burn moves the miss 1.190 → **1.191 km**.
  Nothing. The optimiser correctly selects *no manoeuvre*.
- **Scenario D, 72 h warning, same threat:** 0.05 m/s retrograde moves it
  1.190 → **29.756 km** for **6 grams** of propellant.

**Early, confident warning is worth more than any optimiser.** Predicted from
first principles in Phase 2, now measured end-to-end.

## Non-monotonicity — a finding, not a bug

Miss distance is **not monotonic** in ΔV at a crossing conjunction. A large
along-track displacement can carry the object through the encounter region and
back toward it. A first implementation bisected the whole ΔV range assuming
monotonicity and produced nonsense — more warning appearing to require *more* ΔV.
The search now brackets the **first** threshold crossing, where the function is
still rising, and bisects only inside that bracket.

## Monte Carlo

Nominal: 0.02 m/s along-track, 2.35 h before TCA, 0.870 → 1.662 km.

| position σ | success (≥1 km) | p05 / p50 / p95 (km) | worse than baseline |
|---|---|---|---|
| 0.1 km | 100.0% | 1.548 / 1.688 / 1.856 | 0.0% |
| 0.5 km | 96.0% | 1.086 / 1.779 / 2.474 | 2.0% |
| 2.0 km | **82.7%** | 0.562 / 2.287 / 5.017 | **13.3%** |

Perturbs position (anisotropic RSW, along-track dominant), ΔV magnitude (5%),
pointing (2°), and burn timing (30 s).

**A manoeuvre that works nominally fails 17% of the time once state uncertainty
reaches 2 km, and makes things worse 13% of the time.** This is where the Phase 3
calibrated uncertainty enters the mitigation decision — `margin_ratio` reports
post-manoeuvre miss in units of predicted uncertainty, and scenario H shows
**0.83×**, meaning the manoeuvre cannot be claimed to have worked at all.
