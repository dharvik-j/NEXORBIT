# Claims Verification

Every claim made by the reference repository (SDARC), tested against evidence.

**Method.** Each experiment executes SDARC's own code, unmodified, so results
reflect the repository's behaviour rather than a reimplementation. Scripts live
in `noack/experiments/phase1_audit/`; raw logs in `gdg/baseline_runs/`.

**Environment.** Windows 11, Python 3.11.9, `sgp4` 2.27, numpy 2.4.6.
SDARC @ commit `43f8115`. TensorFlow absent — matching `requirements.txt`,
where it is commented out for all platforms.

**Status vocabulary:** VERIFIED · PARTIALLY VERIFIED · UNVERIFIED · FALSE/INCONSISTENT · INSUFFICIENT DATA

---

## C-1 — "Accuracy of Collision Detection: 95%+ accuracy based on real TLE data"

*Source: README.md §6*

| | |
|---|---|
| **Experiment** | E1 positive control; E2 threshold sweep; E3 the repository's own guaranteed-collision generator; plus audit A1 (frame consistency) |
| **Result** | No accuracy figure can be computed: there is no ground-truth label set anywhere in the repository, no evaluation script, and no held-out data. Separately, the detector is shown to be measuring the wrong quantity. |
| **Evidence** | E2: on the default configuration (Electron → 500 km) the detector returns **0 detections at 1, 10 and 100 km thresholds**; first detection appears only at **500 km**. A1: the rocket position is Earth-fixed while debris positions are TEME, giving a **median 7,319 km** position discrepancy against a **1 km** threshold, across 24,640 objects; minimum observed error 64 km. Set-overlap test: at a 1,000 km threshold, correct frame handling and SDARC's frame handling each return 72 objects with **zero objects in common** (Jaccard 0.000). |
| **Status** | **FALSE / INCONSISTENT** — no supporting artefact exists, and the underlying measurement is not physically meaningful. |

---

## C-2 — "Trajectory Optimization Efficiency: 10–30% fuel savings compared to standard routes"

*Source: README.md §6*

| | |
|---|---|
| **Experiment** | E4 — instantiate `DDQLOptimizer` and call `optimize()` |
| **Result** | `RuntimeError: TensorFlow is required for trajectory optimization but is not installed.` The optimizer cannot execute in the shipped configuration. |
| **Evidence** | Four independent blockers, any one fatal: (1) TensorFlow commented out of `requirements.txt`; (2) `_get_state()` calls `detector._rocket_position()` and `detector._debris_positions()`, **neither method exists** on `CollisionDetector`; (3) `_apply_action()` calls the string method `.replace()` on values that `main.py:97` and `app.py:278` pass as lambdas; (4) even with strings, `.replace('5649.37', …)` targets literals present only in the module's own `__main__` block, making all five actions no-ops. Additionally the reward function (`ddql_optimizer.py:117`) contains **no fuel term at all** — only a collision count — so no fuel-saving mechanism exists even in principle. |
| **Status** | **FALSE / INCONSISTENT** |

---

## C-3 — "Training Time for DDQL Model: ~2 hours with GPU acceleration"

*Source: README.md §6*

| | |
|---|---|
| **Experiment** | Repository inspection for training artefacts |
| **Result** | No trained model exists in the repository. |
| **Evidence** | `models/` directory absent; `.gitignore` line 6 excludes `models/`, so weights were never committed. README §3E documents `ddql_optimizer.weights.npz` and `ddql_optimizer_full.keras`; neither is present. No training script, no logs, no reward curves. |
| **Status** | **UNVERIFIED** — no artefact to evaluate. |

---

## C-4 — "Response Time for Prediction: ~5 seconds per trajectory optimization"

*Source: README.md §6*

| | |
|---|---|
| **Experiment** | E5 — end-to-end timing of the default configuration |
| **Result** | 2.65 s total (trajectory 0.002 s; catalogue parse 0.396 s; screening 2.651 s). |
| **Evidence** | Faster than claimed, but for the wrong reason: the run completes quickly **because it detects nothing and therefore never enters the optimizer**. Optimization time cannot be measured because optimization cannot run (C-2). Profiling shows that if the DDQL loop did execute, it calls `detect_collisions()` once per step for 100 steps × 50 episodes = 5,000 screening calls ≈ **1 hour** of screening alone. |
| **Status** | **PARTIALLY VERIFIED** — the number is plausible for the no-detection path; it does not describe optimization. |

---

## C-5 — "Detects potential collisions using Two-Line Element (TLE) data"

*Source: README.md §Features*

| | |
|---|---|
| **Experiment** | E1 positive control |
| **Result** | The detection *logic* works. Given a debris object placed exactly on the rocket path **in the same frame**, `detect_collisions()` correctly returns 1 hit. |
| **Evidence** | This is an important distinction: the defect is in the **inputs** (mismatched frames, 10 s sampling, 52-day-stale TLEs), not in the comparison code itself. The function does what it says; what it is given is wrong. |
| **Status** | **PARTIALLY VERIFIED** — mechanism present, result not meaningful. |

---

## C-6 — "3D Trajectory Visualization" / "Interactive Web Interface"

| | |
|---|---|
| **Experiment** | Executed `python -m src.main`; read `app.py` routes |
| **Result** | Plotly 3D output and Flask routes exist and render. |
| **Evidence** | `trajectory_visualizer.py` produces a working Plotly figure. Two defects: `fig.show()` is called unconditionally at line 106 — including on the Flask server path, where the comment claims "For Flask, no show()"; and the "target altitude" ring is drawn at radius `r_target` *and* height `r_target`, placing it at `r_target·√2` from the origin rather than on the target shell. |
| **Status** | **VERIFIED (with defects)** |

---

## C-7 — "validation" and "automated tests"

*Source: master brief §0 capability list; README §Directory Structure*

| | |
|---|---|
| **Experiment** | `wc -c tests/*.py`; import check on `src/utils/validation.py` |
| **Result** | Zero test coverage; validation module empty. |
| **Evidence** | All four test files (`test_collision_detector.py`, `test_ddql_optimizer.py`, `test_tle_preprocessor.py`, `test_trajectory_calculator.py`) and `tests/__init__.py` are **0 bytes**. `src/utils/validation.py` and `src/utils/orbit_utils.py` are **0 bytes**, though README §3B documents both as functional. |
| **Status** | **FALSE / INCONSISTENT** — the capability does not exist. |

---

## C-8 — "This project is licensed under the MIT License"

*Source: README.md §License*

| | |
|---|---|
| **Experiment** | Repository file listing; GitHub Licenses API |
| **Result** | No `LICENSE` file. API returns `"license": null` and 404 on `/license`. |
| **Evidence** | A README sentence is not a license grant. Absent an explicit license, default copyright applies — all rights reserved. See `licensing.md`. |
| **Status** | **UNVERIFIED** — and legally consequential for NOACK. |

---

## C-9 — Documented directory structure

*Source: README.md §Directory Structure*

| | |
|---|---|
| **Result** | Documents `models/`, `outputs/`, `sounds/`, `uploads/`, `src/tf_env/`, `data/tle_data.csv`, `static/audio/background_music.py`. **None exist.** |
| **Status** | **FALSE / INCONSISTENT** |

---

## C-10 — "Mission Success Rate" reported to the user

*Source: generated mission reports*

| | |
|---|---|
| **Experiment** | Read `mission_report.py:124`; inspect generated report |
| **Result** | `success_rate = 80.0 if not collisions or optimized_trajectory_data else max(0, 100 - 10*len(collisions))` |
| **Evidence** | With no collisions the value is the **hardcoded literal 80.0**, with no physical or statistical basis. Because the status thresholds are `>90 → Success`, `>50 → Partial Success`, the system can **never** report "Success". Confirmed in the produced report: `Mission Success Rate: 80.0% / Status: Partial Success`. The line is also emitted twice (lines 126 and 127). |
| **Status** | **FALSE / INCONSISTENT** — a fabricated metric presented as a result. |

---

## Summary

| Claim | Status |
|---|---|
| C-1 95%+ collision-detection accuracy | FALSE / INCONSISTENT |
| C-2 10–30% fuel savings | FALSE / INCONSISTENT |
| C-3 ~2 h GPU training | UNVERIFIED |
| C-4 ~5 s response time | PARTIALLY VERIFIED |
| C-5 TLE-based collision detection | PARTIALLY VERIFIED |
| C-6 3D visualization / web UI | VERIFIED (with defects) |
| C-7 validation + automated tests | FALSE / INCONSISTENT |
| C-8 MIT license | UNVERIFIED |
| C-9 documented directory structure | FALSE / INCONSISTENT |
| C-10 Mission Success Rate | FALSE / INCONSISTENT |

**No quantitative performance claim made by the reference repository survived
verification.** Every capability that exists and runs is in the presentation
layer; every capability in the scientific core is either non-functional or
measuring the wrong quantity.
