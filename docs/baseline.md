# Baseline — Environment, Reproduction, and Measured Results

Everything another engineer needs to reproduce the Phase 1 baseline exactly.

---

## 1. Environment

| Component | Version | Note |
|---|---|---|
| OS | Windows 11 Home 10.0.26200 | |
| Python | **3.11.9** | matches `render.yaml` (`PYTHON_VERSION: 3.11.0`) |
| git | 2.55.0.windows.5 | |
| numpy | 2.4.6 | |
| scipy | 1.17.1 | |
| pandas | 3.0.5 | |
| plotly | 7.0.0 | |
| kaleido | (latest) | static figure export |
| sgp4 | **2.27** | Vallado C++ core; `requirements.txt` asks `~=2.24` |
| flask / flask-cors | 3.1.3 / 6.0.5 | |
| pytest | 8.x | added by NOACK; SDARC has none |
| **TensorFlow** | **not installed** | deliberate — `requirements.txt` comments it out on all platforms |

### Environment notes

- **matplotlib is unusable on this machine.** `kiwisolver`'s `_cext` DLL is
  blocked by a Windows Application Control policy. All figures use **plotly +
  kaleido** instead. numpy, scipy, pandas, plotly, sgp4 and PIL are unaffected.
- Python was absent at Phase 1 start; the only `python.exe` on `PATH` was the
  Microsoft Store alias stub. Installed via
  `winget install --id Python.Python.3.11`.

---

## 2. Setup from scratch

```bash
cd C:/Users/Saimaithreya/gdg
git clone https://github.com/thrishankkuntimaddi/Enhanced-Space-Debris-Avoidance-and-Trajectory-Optimization-System.git sdarc
cd sdarc
```

```bash
C:/Users/Saimaithreya/AppData/Local/Programs/Python/Python311/python.exe -m venv .venv
```

```bash
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

```bash
./.venv/Scripts/python.exe -m pip install -e ../noack pytest
```

---

## 3. Reproducing the reference pipeline

### 3.1 The documented command does not work

README §7D says `python src/main.py`. That fails:

```
ModuleNotFoundError: No module named 'src'
```

`main.py:4` does `from src.config.settings import …`, but running the file
directly puts `src/` on `sys.path[0]`, not the project root. Run it as a module:

```bash
./.venv/Scripts/python.exe -m src.main
```

### 3.2 The CLI is interactive

`TimestampSelector`, `OrbitSelector` and `RocketSelector` all call `input()`.
For a headless, reproducible run, pipe the answers. The canonical baseline
configuration — default timestamp, LEO, 500 km, first rocket (Electron):

```bash
printf '\n1\n500\n1\n' | PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m src.main
```

### 3.3 `PYTHONIOENCODING=utf-8` is required

Without it, printing the rocket list dies on `Māhia Peninsula` (U+0101):

```
'charmap' codec can't encode character '\u0101' in position 56
```

Environment-level fix; no code change.

---

## 4. Failures encountered, and the minimum fixes applied

Per the brief's Step 4 discipline: identify → classify → minimum fix → document.

| # | Failure | Classification | Fix | Code changed? |
|---|---|---|---|---|
| F-1 | `ModuleNotFoundError: No module named 'src'` | **packaging** — README command is wrong | run as `python -m src.main` | **No** |
| F-2 | `'charmap' codec can't encode '\u0101'` on stdout | **environment** — Windows console cp1252 | `PYTHONIOENCODING=utf-8` | **No** |
| F-3 | `'charmap' codec can't encode '\u2264'` writing the mission report | **code** — `open()` without `encoding=` | added `encoding='utf-8'` | **Yes — 1 line** |

### The only code change made to SDARC

```diff
--- a/src/core/mission_report.py
+++ b/src/core/mission_report.py
@@ -131 +131 @@
-        with open(filepath, 'w') as f:
+        with open(filepath, 'w', encoding='utf-8') as f:
```

**Why it was necessary.** F-3 is not locale-specific to the launch site: the
trajectory `formulas` strings contain `≤` (U+2264), so **report generation fails
for every configuration** on any non-UTF-8 default locale. Without this line the
pipeline cannot complete end-to-end, and no baseline could be captured.

**No algorithmic behaviour was changed.** No other file in `sdarc/` was modified.

---

## 5. Measured baseline

### 5.1 Canonical run — Electron → LEO 500 km, default timestamp

| quantity | value |
|---|---|
| TLE records preprocessed | 59,557 pairs |
| default launch timestamp | 2025-01-16 21:19:17 (earliest catalogue epoch) |
| claimed valid window | 2025-01-16 → 2025-01-23 |
| `t_climb` | **90.96 s** |
| `burn_time` | 80.00 s |
| orbital velocity (computed) | 7,616.56 m/s |
| initial position | (−4,929.45, 183.86, −4,031.91) km |
| final position | (5,175.94, 8,340.75, 6,871.00) km |
| **final true altitude** | **5,611 km** (500 km requested) |
| reported distance travelled | 16,957 km |
| ⇒ implied mean speed | **186 km/s** |
| collision time steps | **10** |
| records screened per step | 59,557 |
| **collisions detected** | **0** |
| optimizer invoked | No ("No optimization needed") |
| Mission Success Rate | **80.0%** (hardcoded literal) |
| Status | Partial Success |
| end-to-end runtime | **2.65 s** |

### 5.2 Second configuration — Nuri → LEO 800 km

| quantity | value |
|---|---|
| `t_climb` | **58.01 s** |
| `burn_time` | 145.00 s |
| collision time steps | **6** |
| collisions detected | **0** |

Diagnostic: `t_climb < burn_time` — the target is reached 87 s before the engine
stops.

### 5.3 What the baseline establishes

The reference pipeline **runs end-to-end and produces 0 detections**. That is the
number Phase 2 would have to improve on — and `claims_verification.md` shows it
is not a meaningful number, because the detector is measuring the wrong quantity
in the wrong frame at the wrong resolution on stale data.

---

## 6. Running the audits and the foundation

From `gdg/sdarc/` with the venv active:

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/audit_frames.py
```

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/audit_sampling_and_data.py
```

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/verify_claims.py
```

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/profile_baseline.py
```

Figures (writes to `noack/outputs/figures/`):

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/make_figures.py
```

Foundation integration check:

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe ../noack/experiments/phase1_audit/foundation_demo.py
```

Test suite (from `gdg/noack/`):

```bash
../sdarc/.venv/Scripts/python.exe -m pytest tests -q
```

Expected: **42 passed**.

---

## 7. Determinism

| Aspect | Status |
|---|---|
| Trajectory calculation | Deterministic — closed form + `fsolve` |
| SGP4 propagation | Deterministic |
| Collision detection | Deterministic |
| Audits and figures | Deterministic (`random_state=0` where sampling is used) |
| DDQL | Non-deterministic by design — **and never executes** |

Every number in the Phase 1 documentation is reproducible by re-running the
commands above.

---

## 8. Artefacts produced

```
gdg/
├── sdarc/                          reference repo @ 43f8115 (+1 line)
│   └── outputs/mission_reports/    generated baseline reports
├── baseline_runs/                  raw logs
│   ├── run_leo500_electron.log
│   ├── run_leo500_electron_fixed.log
│   ├── claims_verification.log
│   ├── profile.log
│   └── foundation_demo.log
└── noack/
    ├── src/noack/                  Phase 1 foundation
    ├── tests/                      42 tests
    ├── experiments/phase1_audit/   6 audit scripts
    ├── outputs/figures/            7 validation figures
    └── docs/                       this documentation set
```
