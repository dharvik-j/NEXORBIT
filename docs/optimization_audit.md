# Trajectory & Optimization Audit

Two subjects: the trajectory *generator* (`trajectory_calculator.py`) and the
trajectory *optimizer* (`ddql_optimizer.py`). The RL-specific analysis lives in
`ml_audit.md`; this document covers the optimization formulation and the
physics of the trajectory being optimized.

---

## Part 1 — The trajectory generator

### T-1 — The rocket equation is defined and then discarded

**FACT.** `trajectory_calculator.py:35-47` defines a correct variable-mass model:

```python
def mass(t):  return m0 - mdot*t if t <= burn_time else m_dry
def accel(t, r):
    if t <= burn_time:
        a = thrust / mass(t)          # mass varies
        g = -self.GM / (r**2)         # gravity varies with r
        ...
```

**FACT.** `position()` (lines 49-59) then evaluates **`accel(0, self.R)` only**:

```python
a0 = accel(0, self.R)[axis]
if t <= burn_time:
    return eval(f"{axis}0 + 0.5 * a0 * t**2")
```

This is constant-acceleration kinematics with `a` frozen at `t = 0`, `r = R`.
`mass(t)`'s time dependence and gravity's radial dependence are computed and
never used.

### T-2 — Gravity points along the polar axis

**FACT.** Post-burn acceleration (line 47) is
`{'x': 0, 'y': 0, 'z': -GM/r²}` — gravity acts **only along ECEF z**, the
Earth's rotation axis. That is "down" only at the poles.

**FACT.** During burn, gravity direction uses the **initial** `x0/y0/z0`
(lines 43-45), frozen at the launch site for the whole flight.

### T-3 — The altitude constraint is applied to the wrong quantity *(critical)*

**FACT.** `z_target()` (line 61) solves `position(t,'z') - r_target = 0` — it
targets the **z-coordinate**, not the orbital radius `|r|`.

**Measured** (Electron → requested 500 km):

| quantity | value |
|---|---|
| final position | (5,175.94, 8,340.75, 6,871.00) km |
| \|r\| | 11,982 km |
| **true altitude** | **5,611 km** (500 km requested) |
| z − R | 500 km ✓ (the only constraint actually satisfied) |

### T-4 — The "orbit" is a straight line

**FACT.** Line 91: after `t_climb`, `z` is pinned to the constant `r_target`
while `x` and `y` advance linearly at `v_orbit`. No curvature, no central force,
no closed trajectory.

### T-5 — Measured output is unphysical

| quantity | SDARC | physical |
|---|---|---|
| time to "500 km" | **90.96 s** | ~500 s |
| reported path length | 16,957 km | — |
| ⇒ mean speed | **186 km/s** | 7.6 km/s |
| peak radial speed | **320 km/s** | — |
| Nuri → 800 km: `t_climb` | **58.01 s** | — |
| Nuri → 800 km: `burn_time` | 145.00 s | — |

The last pair is diagnostic: the vehicle reaches its target **87 seconds before
the engine stops**, so the coast branch never executes.

**Root cause:** `Mass_kg` in `rocket_parameters.csv` holds payload-scale values
(see `data_audit.md` D-6). Electron: 934,000 N ÷ 225 kg ≈ **423 g**.

### T-6 — Implementation notes

- `eval(f"{axis}0 + 0.5 * a0 * t**2")` (lines 52, 57) where a dict lookup suffices.
- `position()` recurses into itself three times per call for `t > burn_time`.
- `v_scale` (line 80) is computed and never used.
- `dummy_tle_trajectory.py` is a verbatim copy; the whole 59-line diff is
  comments and the class name.

---

## Part 2 — The optimizer

### O-1 — Formulation, as required by the brief

| Element | Value |
|---|---|
| **Objective** | maximise cumulative reward = `+10` if no collisions remain, else `−100 × collision_count` |
| **Decision variables** | one of 5 discrete actions per step; each a literal string substitution on a trajectory equation |
| **Constraints** | **none** — no ΔV budget, no fuel limit, no altitude bound, no time bound, no dynamic feasibility check |
| **ΔV model** | **none exists** |
| **Fuel model** | **none exists** in the objective (`Total_Fuel_Capacity_kg` is never read) |
| **Time model** | **none** — `t_max` is passed but the horizon is not part of the objective |
| **Termination** | `step == max_steps-1` or `not new_collisions` |
| **Optimization metric** | collision count only |

### O-2 — Is the output optimal?

**No, and the word must not be used.** Ranking the possibilities the brief asks
about:

| Could it be… | Verdict |
|---|---|
| mathematically optimal | **No.** No objective is proven, no optimality condition is checked, no constraint set exists. |
| heuristic | **No.** A heuristic still produces a candidate; this produces nothing. |
| RL-derived | **No.** The agent never executes (`ml_audit.md` M-1). |
| locally optimized | **No.** All five actions are no-ops on real input, so the search space has one point. |
| simulated | **Closest.** It is a program *shaped* like an optimizer that does not run. |

**The permitted description:** *"a Deep-Q-Learning trajectory-adjustment agent
that is present in source but non-functional; no optimization result has been
produced or verified."*

### O-3 — Even if it ran, the objective is wrong for the goal

**FACT.** The reward has no fuel, ΔV, or time term. README §4's stated goal —
"minimize fuel usage while avoiding debris" — is not expressible in it.

**FACT.** The reward depends entirely on `len(new_collisions)` from a detector
that misses ~97% of real close approaches (`conjunction_audit.md` X-1) and whose
output is uncorrelated with the correct answer (X-1 set-overlap test: 0 objects
in common at a 1,000 km threshold). **Optimising against this signal optimises
against noise.**

### O-4 — Cost, if it ran

**FACT (measured).** `optimize()` calls `detect_collisions()` once per step.
Default 50 episodes × 100 steps = **5,000 screening calls** at ~0.9 s each ≈
**1 hour** of screening per optimization request — inside a Flask request
handler with a `--timeout 120` gunicorn setting.

**OBSERVATION.** Even a repaired DDQL would time out in production.

### O-5 — Production failure mode

**FACT.** `app.py:277-279` invokes the optimizer whenever collisions are
detected. Since `optimize()` always raises, **any detected collision produces an
HTTP 500**. The application appears to work only because the detector returns 0.

---

## What Phase 5 will need

Recorded now so the requirement is traceable; **not built in Phase 1**.

| Requirement | Note |
|---|---|
| A real ΔV model | impulsive first (Hohmann / Lambert), then finite-burn |
| A fuel model | Tsiolkovsky with a real dry/wet mass split — needs `rocket_parameters.csv` replaced |
| Explicit constraints | ΔV budget, altitude bounds, time-to-manoeuvre, dynamic feasibility |
| A trustworthy risk signal | Phase 4 screening; optimising against Phase 1's detector is meaningless |
| **Secondary-risk re-screening** | a manoeuvre resolving one conjunction and creating two is a failure |
| A classical baseline **first** | Lambert / primer vector. RL must beat a correct classical solver before it earns a place. |

**Recommendation (Phase 5, not now).** For a well-modelled deterministic
two-body-plus-perturbations problem, optimal control theory applies directly.
Deep RL should be adopted only if it demonstrably beats a correctly implemented
classical solver on a stated metric — not because the reference repository
happened to use it.
