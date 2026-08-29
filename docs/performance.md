# Performance Profile & Acceleration Strategy

Measure before optimizing. Every number below is measured on this machine;
none is extrapolated except where explicitly labelled.

**Environment.** Windows 11, Python 3.11.9, numpy 2.4.6, sgp4 2.27 (Vallado C++
core), single core. Script: `experiments/phase1_audit/profile_baseline.py`.
Raw log: `baseline_runs/profile.log`.

---

## Measurement hygiene — one correction worth recording

An earlier run of this profile reported scalar SGP4 at **62,108 prop/s** and a
**42.5×** vectorisation speed-up. Both were wrong: `tracemalloc` was still
active during the timing sections and instruments every allocation, inflating
the scalar loop by roughly 16×.

Corrected: scalar **990,525 prop/s**, vectorised **2,744,461 prop/s**, speed-up
**2.8×**. Memory is now measured in a separate pass.

This is recorded rather than quietly fixed because it changed a conclusion — the
case for native acceleration is materially weaker than the bad number suggested.

---

## 1. Catalogue I/O

| metric | value |
|---|---|
| file size | 8.46 MB |
| lines | 119,114 |
| TLE records | 59,557 |
| read time | 55.3 ms |
| throughput | 152.9 MB/s |

Not a bottleneck.

## 2. TLE parsing

| metric | value |
|---|---|
| `Satrec` objects built | 59,557 |
| parse time | **0.33 s** |
| rate | 179,351 TLE/s |
| per record | 5.6 µs |

**Finding P-1.** `collision_detector.py:28` calls `load_tle_data()` **inside
every `detect_collisions()` call**, re-reading and re-parsing all 8.46 MB each
time. In the DDQL loop that is 5,000 × 0.33 s ≈ **27 minutes of pure re-parsing**.

## 3. SGP4 throughput

| method | n | time | rate |
|---|---|---|---|
| scalar `.sgp4()` loop (SDARC's path) | 59,557 | 0.060 s | **990,525 prop/s** |
| `SatrecArray.sgp4()` (available, unused) | 59,557 | 0.022 s | **2,744,461 prop/s** |
| speed-up | | | **2.8×** |

**Finding P-2.** Propagation is fast. At ~1 M prop/s scalar, SGP4 is **not the
constraint** at this catalogue size.

## 4. Inner-loop decomposition — where the time actually goes

Uninstrumented A/B over all 59,557 objects:

| variant | time | share |
|---|---|---|
| (a) SGP4 only, scalar loop | 0.041 s | 19% |
| (b) SGP4 + per-object `np.linalg.norm` | 0.216 s | 100% |
| **distance overhead (b − a)** | **0.174 s** | **81%** |
| (c) fully vectorised equivalent | 0.026 s | — |
| **speed-up (b / c)** | **8.3×** | |

**Finding P-3 — the headline.** *The physics is not the bottleneck.* Per-object
numpy calls in a Python loop cost **four times more than SGP4 itself**. Each
`np.linalg.norm(rocket_pos - np.array(r) * 1000)` allocates two temporary
arrays and dispatches through numpy's generic machinery, 595,570 times per run.

## 5. End-to-end (default configuration)

| stage | time |
|---|---|
| trajectory calculation | 0.002 s |
| catalogue load + parse | 0.396 s |
| screening (10 steps × 59,557 records) | 2.651 s |
| **total** | **2.65 s** |

Fast — but only because it detects nothing and never enters the optimizer.

## 6. Memory

| metric | value |
|---|---|
| peak heap, 59,557 `Satrec` objects | 61.5 MB |
| per object | 1,032 bytes |
| extrapolated to 100,000 objects | ~103 MB |

Not a constraint. A full catalogue fits comfortably in browser-transferable
typed arrays (24,907 objects × 6 float32 = 598 KB per epoch).

## 7. Phase 4 scale — the real constraint

| workload | count | vectorised time |
|---|---|---|
| distinct objects | 24,907 | — |
| **unique pairs** | **310,166,871** | — |
| all objects, 1 day @ 60 s | 35,866,080 props | 13.1 s |
| all objects, 1 day @ 10 s | 215,196,480 props | 78.4 s |
| all objects, 1 day @ 1 s | 2,151,964,800 props | 784 s |

**Finding P-4.** Propagating the entire catalogue for a day is seconds to
minutes. Enumerating **310 million pairs** is the binding constraint, and
`conjunction_audit.md` X-1 shows the required temporal resolution is ~0.13 s —
which would make naive screening 10× worse again.

**This is an algorithmic problem, not a language problem.** No amount of C++
rescues an O(N²) enumeration that should not be performed.

---

## Acceleration candidates, ranked by measured evidence

| # | Candidate | Expected gain | Cost | Verdict |
|---|---|---|---|---|
| 1 | **Pair pre-filtering** (apogee/perigee, orbit-path, time) | orders of magnitude — turns 310 M pairs into thousands | algorithm work | **Do first. Phase 4.** |
| 2 | **Vectorise distance + SGP4** | **8.3× measured** | small refactor | **Free. Do in Phase 4.** |
| 3 | **Cache the parsed catalogue** | removes 0.33 s per call | trivial | **Free.** |
| 4 | TCA refinement at ~0.13 s resolution | required for correctness | significant compute | First genuine native candidate |
| 5 | Monte-Carlo covariance propagation | embarrassingly parallel | — | Native/GPU candidate, Phase 4+ |

---

## Python / C++ decision

**Recommendation: C++ is NOT justified by Phase 1 evidence.**

Following the brief's required workflow —
IMPLEMENT → PROFILE → BOTTLENECK → C++ CANDIDATE → BENCHMARK → PORT → VALIDATE → DECIDE —
Phase 1 has completed PROFILE and identified the BOTTLENECK, and the bottleneck
is **algorithmic (P-4)** and **numpy-dispatch overhead (P-3)**. Both are
addressable in Python at zero portability cost.

Porting SGP4 to C++ would attack the component measured at **19%** of the inner
loop, already running at ~1 M prop/s.

**Revisit the decision when, and only when,** all of the following hold:

1. Pair pre-filtering is implemented and the surviving candidate count is known.
2. The screening loop is fully vectorised.
3. A stated latency target exists that the vectorised Python still misses.

Items 4 and 5 above are the components most likely to justify native code at
that point — not propagation.

---

## Future browser architecture (documentation only — Phase 6)

Not to be built now. Recorded so Phase 4's data structures do not foreclose it.

```
ORBITAL COMPUTATION  (Python/native, 1–10 Hz)
        │  typed-array state buffer  (24,907 × 6 float32 ≈ 598 KB/epoch)
        ▼
   WEB WORKERS  (propagation off the main thread)
        │  interpolation between buffered epochs
        ▼
   WEBGL / GPU INSTANCING  (60 FPS render)
```

**The load-bearing principle: simulation frequency ≠ rendering frequency.**
30,000 objects × 60 Hz would be 1.8 M propagations/second on the main thread.
Propagating at 1–10 Hz and interpolating for display decouples the two, which is
the technique to study in KeepTrack (AGPL — **study only**, see `licensing.md`).

**Implication for Phase 4:** emit state as contiguous typed arrays, not
per-object Python objects, so the buffer is directly transferable later.
