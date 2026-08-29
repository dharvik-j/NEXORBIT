# Phase 5 Architecture

## Pipeline

```
orbital state (SGP4)
   -> conjunction / threat            [Phase 4]
   -> ML uncertainty                  [Phase 3, passed in]
   -> candidate manoeuvres            maneuver.candidate_grid
   -> delta-v + fuel                  maneuver.SpacecraftModel
   -> post-manoeuvre propagation      dynamics (CW deviation about SGP4)
   -> residual conjunction risk       evaluate.ManeuverEvaluator
   -> secondary-risk screening        evaluate (mandatory)
   -> multi-objective comparison      optimize.rank
   -> ranked mitigation options
```

## The central problem, and how it is solved

**SGP4 is a mean-element theory. It propagates a TLE, not an arbitrary Cartesian
state.** After a burn there is no TLE for the new orbit, so SGP4 cannot be called
on the post-manoeuvre state.

| Option | Rejected because |
|---|---|
| Refit post-burn state to a new TLE | Fit error is kilometres; the manoeuvre effect is metres to km. The noise would swamp the signal. |
| Numerically integrate the post-burn state | A second propagator with a different force model. The before/after difference would partly measure the propagator change, not the burn. Brief §4 forbids this. |
| **Propagate the manoeuvre as a perturbation** | **Adopted.** |

The post-manoeuvre trajectory is

```
r_post(t) = r_sgp4(t) + R_rsw→eci(t) · Φ(t − t_burn) · δx
```

with Φ the Clohessy–Wiltshire state transition matrix. The nominal trajectory is
still pure SGP4, so any measured difference is caused by the burn and nothing
else. This is also standard practice in operational collision avoidance, where
avoidance ΔV is small and the linear regime holds.

### Validity, measured not assumed

`dynamics.validate_linearity` compares the CW deviation against RK4 integration
of two-body + J2. That integrator is a **validation reference only** and never
produces a result.

| ΔV | 1 h | 6 h | 24 h |
|---|---|---|---|
| 0.001 m/s | 0.46% | 0.45% | 0.50% |
| 0.01 m/s | 0.46% | 0.45% | 0.51% |
| 0.1 m/s | 0.46% | 0.47% | 0.58% |
| 1.0 m/s | 0.49% | 0.77% | **2.03%** |

Below 1% throughout the avoidance regime (≤ 0.1 m/s). Degrades beyond ~1 m/s over
a day, which is flagged rather than hidden.

### A frame bug this caught

The first implementation rotated the CW deviation using the RSW basis at the
**burn** epoch. The CW solution lives in the frame that *rotates with the orbit*,
so the basis must be taken at the **current** epoch. Validation showed the right
magnitude with a nearly reversed direction — **a 178% vector error at one orbit**.
This is exactly the class of silent frame fault Phase 1 found in SDARC, and it
was caught only because the linear model was checked against an independent
integration.

## Module map

```
noack/mitigation/
├── dynamics.py     CW STM, RSW rotation, deviation, validation reference
├── maneuver.py     Maneuver, ManeuverType, SpacecraftModel, candidate grid
├── evaluate.py     post-burn propagation, primary + mandatory secondary risk
├── optimize.py     objectives, Pareto front, hard constraints, composite
├── montecarlo.py   execution and state-error sampling
├── adr.py          deorbit plans, lifetime estimate, priority score
└── scenarios.py    eight reproducible synthetic scenarios (A–H)
```

## Boundaries preserved

- `noack.mitigation` **never imports `noack.ml`**. The ML uncertainty is passed
  in as a number, not fetched. A test enforces this.
- No commanding surface anywhere in the package — a test scans every module for
  `uplink`, `telecommand`, `send_command`, `command_packet`.
- Same canonical engine (SGP4) on both sides of every comparison.
