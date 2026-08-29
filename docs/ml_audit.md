# ML / DDQL Audit

Reverse-engineering of every machine-learning component in SDARC @ `43f8115`.

**Headline finding:** there is exactly one ML component, it is reinforcement
learning rather than supervised learning, and **it cannot execute in any
configuration**. There is no dataset, no training split, no metric, and no
trained artefact. The conventional leakage audit therefore has no subject —
but the reason it has no subject is itself the most important result, and the
leakage questions still apply to what Phase 2 might build.

---

## Inventory

| Component | Type | File | Status |
|---|---|---|---|
| `DDQLOptimizer` | Deep RL (value-based) | `src/core/ddql_optimizer.py` | **non-functional** |
| — | — | — | — |
| Supervised classifier | — | — | **does not exist** |
| Feature engineering | — | — | **does not exist** |
| Train/val/test split | — | — | **does not exist** |
| Metrics / evaluation | — | — | **does not exist** |
| Trained weights | — | `models/` | **absent**, `.gitignore`d |

---

## M-1 — The optimizer cannot run. Four independent blockers.

Each is individually fatal; they are listed in the order execution hits them.

**B1 — TensorFlow is not installed, by the repository's own configuration.**
`requirements.txt` comments out TensorFlow for every platform. `optimize()`
(`ddql_optimizer.py:92-96`) raises immediately:

```
RuntimeError: TensorFlow is required for trajectory optimization but is not installed.
```

Verified experimentally (E4).

**B2 — `_get_state()` calls methods that do not exist.**
Line 68-69 calls `self.detector._rocket_position(...)` and
`self.detector._debris_positions(...)`. Neither method exists on
`CollisionDetector` — the class has exactly two methods, `load_tle_data` and
`detect_collisions`. `AttributeError` on the first line of the first episode.

**B3 — Type mismatch between the action space and its callers.**
`_apply_action()` (lines 79-89) calls `.replace()` — a **string** method — on
`new_equations['x']`. Both production callers (`main.py:97`, `app.py:278`,
`app.py:158`) pass a dict of **lambdas** from `TrajectoryCalculator`.
`AttributeError: 'function' object has no attribute 'replace'`.

Conversely, if strings *were* passed (as the module's own `__main__` block
does), `detect_collisions` would call `trajectory_equations['x'](t)` — calling a
string — `TypeError: 'str' object is not callable`. **The two code paths are
mutually incompatible.**

**B4 — The action space is degenerate.**
Even granting strings, the actions are literal substitutions:

```python
new_equations['x'].replace('5649.37', str(5649.37 * 1.1))
```

`5649.37` and `5258.77` appear **only** in the module's own test block. For any
real trajectory the substring is absent, `.replace()` is a no-op, and **all five
actions are identical**. The agent cannot affect its environment.

---

## M-2 — It is not Double DQN

**FACT.** `_replay()` line 165:

```python
targets[i][actions[i]] = rewards[i] + γ * np.max(next_q_values[i]) * (1 - dones[i])
```

`next_q_values` comes from `target_model`, and the maximum is taken over that
same network. Double DQN requires **decoupling** action selection from
evaluation:

```
target = r + γ · Q_target(s', argmax_a Q_online(s', a))
```

What is implemented is **vanilla DQN with a target network**. The "DDQL" name —
and the README's claim of "Deep Double Q-Learning" — is inaccurate.

---

## M-3 — The reward cannot express the objective it claims

**FACT.** `ddql_optimizer.py:117`:

```python
reward = -100*len(new_collisions) + 10 if not new_collisions else -100*len(new_collisions)
```

Reward is `+10` when no collisions remain, `−100 × count` otherwise.

**FACT.** README §4 states: *"Reward: Minimize fuel usage while avoiding
debris."* The reward contains **no fuel term, no ΔV term, and no time term**.

**OBSERVATION.** The claimed 10–30% fuel saving (C-2) has no mechanism. Nothing
in the objective function is capable of preferring a lower-fuel solution.

---

## M-4 — MDP formulation, as specified vs as implemented

| Element | As documented | As implemented |
|---|---|---|
| **State** | spacecraft position & velocity | `[rocket_xyz, nearest_debris_xyz]` — 6 raw metre-scale coordinates, **unnormalised** (values ~10⁶–10⁷ feeding a ReLU network), no velocity |
| **Action** | "adjust trajectory within safe limits" | 5 discrete string substitutions; 4 are no-ops in practice (M-1 B4) |
| **Reward** | minimise fuel while avoiding debris | collision count only (M-3) |
| **Transition** | — | re-runs full screening per step: 100 steps × 50 episodes = **5,000 screening calls ≈ 1 hour** at measured cost |
| **Termination** | — | `step == max_steps-1 or not new_collisions` |
| **Q network** | — | Dense 128 → 64 → 5, MSE, Adam(1e-3) |
| **Target network** | — | present, synced every 10 episodes — but used as vanilla DQN (M-2) |
| **Exploration** | — | ε=1.0, decay 0.995, floor 0.1 — over 50 episodes ε only reaches ~0.78 |
| **Replay** | — | deque(10,000), batch 32, trained **every step** |
| **Evaluation** | — | **none** — no held-out episodes, no baseline comparison, no convergence criterion |

**OBSERVATION on exploration.** With decay applied once per episode over 50
episodes, ε ends at 1.0 × 0.995⁵⁰ ≈ 0.78. The agent is still choosing randomly
78% of the time when training stops. Even in a working implementation, this
schedule cannot converge.

---

## M-5 — Leakage and validity audit

No supervised model exists, so most classical leakage checks are vacuous. They
are recorded here because **Phase 2 must not reintroduce them**, and because the
absence is itself a finding.

| Check | Finding |
|---|---|
| Target leakage | N/A — no target variable exists |
| Feature leakage | N/A — no feature matrix exists |
| Temporal leakage | N/A — no temporal split exists |
| Train/test contamination | N/A — no split exists |
| Duplicate samples | **Present in the data layer**: 60.1% of TLE records are duplicates of objects already present (see `data_audit.md`). Any future model trained on this corpus without de-duplication will leak between splits. |
| Class imbalance | N/A — but note real collisions are near-nonexistent; see M-6 |
| Unrealistic metrics | N/A — no metric is computed |
| Invalid validation | **Yes, by omission** — there is no validation methodology at all |
| Reward hacking | **Structurally possible**: reward depends only on `len(new_collisions)`, and the detector under-reports by ~97% (X-1). An agent could be rewarded for changes that do not improve real safety. |

---

## M-6 — The circularity risk Phase 2 must resolve

The master brief (§3) asks Phase 1 to investigate whether ML would merely learn
a deterministic threshold already encoded in its features. Phase 1 evidence:

**FACT.** Conjunction assessment is deterministic given states and a covariance:
propagate, minimise range for TCA, compute miss distance, compute Pc from the
combined covariance.

**OBSERVATION.** If a future model's features are physics-derived (miss
distance, relative velocity, geometry) and its label is a threshold on those
same quantities, the model re-derives a formula it was handed. Accuracy would
look excellent and mean nothing, and Phase 3 explainability would expose the
tautology rather than conceal it.

**FACT.** There are not enough real on-orbit collision events to train a
supervised collision predictor. Catastrophic collisions are countable on one
hand.

**Where ML has genuine, non-circular headroom** — recorded as hypotheses for
Phase 2, not decisions:

| Candidate | Why it is not circular | Data availability |
|---|---|---|
| **TLE error / covariance modelling** | Public TLEs ship **no covariance**. Learning error growth from historical TLE-vs-precise-ephemeris residuals supplies the input the deterministic Pc calculation is missing. | Requires precise ephemerides (e.g. ILRS/CDDIS) — **not in this repository** |
| **Manoeuvre / anomaly detection** | Element-set discontinuities are genuinely statistical, not derivable from a formula | The 55-day, multi-epoch corpus here is **well suited**; 19,788 objects have >1 record |
| **Learned screening pre-filter** | Optimises compute, not truth; correctness stays with the physics | Derivable from this corpus |
| **Object classification** (payload / rocket body / debris) | Labels exist independently in catalogue metadata | Needs SATCAT metadata — not present |
| **Drag / B\* / density correction** | This is where propagation error actually originates | Needs longer history |

**Recommendation for the Phase 2 gate:** the corpus already in hand supports
**anomaly/manoeuvre detection** immediately and **learned screening** with
modest work. Covariance modelling is the highest-value target but needs a data
source Phase 1 does not have. The decision is deferred to Phase 2 as instructed;
Phase 1's contribution is the evidence above.

---

## M-7 — What must not be claimed

Based on Phase 1 evidence, NOACK may not state, now or later without new work:

- that DDQL "optimizes" anything (it does not execute; and "optimal" would
  require a proven objective — see `optimization_audit.md`)
- any fuel-saving figure (no fuel term exists in any objective)
- any collision-detection accuracy figure (no ground truth, no evaluation)
- "collision probability" (no covariance anywhere in the system)
- that the model is Double DQN (it is not)
