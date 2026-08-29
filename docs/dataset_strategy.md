# Dataset Strategy — Phase 2

## The problem Phase 1 left us with

Phase 1 established, as **FACT**, that the reference repository contains **no labels
of any kind** — no target column, no annotation file, no ground truth, no split.
Phase 2 therefore had to *construct* a target before it could train anything.

The brief (§9) sets out four options. This is which was chosen and why.

| Option | Verdict | Reason |
|---|---|---|
| 1. Physics-generated labels | **Used for Track B only**, as a weak label | Fine for measuring agreement; circular if used as a training target |
| 2. **Historical orbital residuals** | **CHOSEN for Track A** | Real, measured, non-circular, and 27k samples exist |
| 3. Known orbital events | Rejected | No trustworthy event data in this repository |
| 4. Unsupervised | **Used for Track B** | Correct where labels are fundamentally unavailable |

## Track A target — TLE-to-TLE consistency residual

For successive element sets of one object at epochs `t0 < t1`:

```
r_prop  = SGP4(elements(t0), t1)     old elements propagated forward
r_fresh = SGP4(elements(t1), t1)     fresh elements at their own epoch
residual_km = |r_prop − r_fresh|
```

The `t1` set is fitted to observations near `t1`, so it is the best available
estimate of the true state there.

### What this is — and is not

- **IS** an empirical, measured consistency residual between successive public
  element sets.
- **IS NOT** true position error against a precise ephemeris. No precise
  ephemerides exist in this repository, so true error is not observable.
- **IS NOT** covariance, and must never be presented as operational conjunction
  covariance.

Both element sets carry their own fit error, so the residual is a loose proxy
that can both over- and under-state true error. This limitation is restated in
`model_limitations.md` and in the module docstring, because it is the single
most misusable result in Phase 2.

## Dataset composition (measured)

| Quantity | Value |
|---|---|
| TLE records ingested | 59,557 |
| Distinct objects | 24,907 |
| **Usable pairs (samples)** | **26,930** |
| Distinct objects contributing | 17,093 |
| Features | 18 |
| Rejected | 12,297 |

### Rejections, by reason

| Reason | Count |
|---|---|
| interval out of range (>7 d or <0.01 d) | 8,789 |
| single-record object (no pair possible) | 3,500 |
| implausible fresh state | 8 |

### Target distribution (km)

| p5 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|
| 0.021 | 0.082 | 0.289 | 1.936 | 16.25 | 3,034 |

**Note carried from Phase 1:** the median residual (0.289 km) is roughly a third
of the 1 km threshold SDARC screened against, and p75 (1.94 km) exceeds it. The
propagation inconsistency alone is comparable to the detection threshold.

### Regime distribution

| Regime | n | share |
|---|---|---|
| LEO | 24,827 | 92.2% |
| GEO | 1,199 | 4.5% |
| MEO | 715 | 2.7% |
| GTO/HEO | 189 | 0.7% |

**LIMITATION.** The dataset is overwhelmingly LEO. GEO and GTO/HEO results rest
on small samples and are reported with their `n` attached throughout.

## Splitting

Two independent regimes, both reported (see `model_comparison.md`):

- **grouped_by_object** — no object appears in more than one fold. Answers the
  operational question: how well does this generalise to an unseen object?
- **temporal** — train on earlier epochs, test on later. Answers whether the
  result depends on when data was collected.

A random row-wise split was rejected: objects contribute up to five consecutive
pairs sharing an orbital regime and drag coefficient, so a random split places
near-duplicate rows on both sides and the model scores well by recognising the
object. This is the same duplication that broke SDARC's screening (Phase 1, D-2).

## Provenance

**Unchanged from Phase 1 and still an open blocker.** The TLE corpus has no
recorded source, retrieval date, or license. Phase 2 inherits that gap; it does
not resolve it. No result here should be redistributed until provenance is
established.
