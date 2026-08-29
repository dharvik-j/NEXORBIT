# External References — Concepts Studied, Code Not Copied

Required by brief §27. Phase 1 established the licensing position; this records
what was *studied* during Phase 2 and what remains for later phases.

## Licensing position (from Phase 1, `licensing.md`)

| Repository | License | Status |
|---|---|---|
| SDARC | README claims MIT; **no LICENSE file**; API `license: null` | **UNLICENSED** |
| `spaceth/orbit` | none | **UNLICENSED** |
| `ahmad-moussawi/track-space-debris` | none | **UNLICENSED** |
| `thkruz/keeptrack.space` | **AGPL-3.0** | **STRONG COPYLEFT** |

Absent an explicit grant, works are all rights reserved. **NOACK may not copy
code from any of the four.** This legal constraint happens to coincide exactly
with the architectural principle the brief mandates: read → understand →
reimplement.

## Phase 2 compliance statement

**No code was copied from any reference repository during Phase 2.**

Everything under `noack/ml/` was written from first principles. The only external
dependencies are `numpy`, `scipy`, `pandas`, `scikit-learn`, `plotly`, and
`sgp4` — all permissively licensed, all independently justified:

| Dependency | License | Justification |
|---|---|---|
| `sgp4` 2.27 | MIT | Vallado's reference implementation; validated against the published verification vector in Phase 1 |
| `scikit-learn` 1.9.0 | BSD-3 | Tree ensembles and Isolation Forest; the entire model ladder |
| `numpy` / `scipy` / `pandas` | BSD-3 | Numerics and tabular handling |
| `plotly` + `kaleido` | MIT / Apache-2.0 | Figures — matplotlib is unusable on this machine (Windows Application Control blocks `kiwisolver`'s `_cext` DLL) |

## Concepts studied but not implemented

These were reviewed for applicability to Phase 2 and deliberately deferred.
None involved reading or transcribing source.

### From SDARC (failure-case reference)

Its most useful Phase 2 contribution was **negative**:

- **Reward design without a cost term.** Its DDQL reward was
  `−100 × collision_count`, with no fuel term at all, while the README claimed
  10–30% fuel savings. This directly motivated Track D's insistence on a
  propellant-fraction proxy (`ManeuverResult.propellant_fraction`) before any
  optimisation is attempted.
- **Reaching for RL before the physics worked.** The single strongest argument in
  decision D-8.
- **Product shape.** Its input → trajectory → screen → report spine remains a
  valid requirements artefact for Phase 6/7.

### From KeepTrack (AGPL — study only, never copied)

Relevant to **Phase 4 and Phase 6**, not Phase 2:

- Decoupling propagation rate from frame rate (propagate 1–10 Hz, interpolate for
  display). Already recorded in Phase 1 `performance.md` as the architectural
  principle behind NOACK's typed-array state buffer.
- Web Worker partitioning for off-main-thread propagation.
- Conjunction pre-filtering — directly relevant to the 310M-pair problem Phase 1
  measured. To be studied properly at Phase 4, then reimplemented independently.

**Nothing from KeepTrack has been read into or transcribed in this codebase.**

### From `spaceth/orbit` and `track-space-debris`

Frontend and tracking references. **Not relevant to Phase 2** and not examined
during it; both are Phase 6 concerns.

## Techniques taken from open literature, not from these repositories

For completeness, the non-obvious methods used in Phase 2 come from standard
astrodynamics and ML practice, not from any reference repo:

- **TLE-to-TLE residual analysis** — the standard technique for characterising
  two-line element accuracy in the absence of precise ephemerides.
- **Drag asymmetry for manoeuvre detection** — that atmospheric drag can only
  reduce semi-major axis is textbook orbital mechanics.
- **Hohmann and bi-elliptic transfers, the ~11.94 crossover** — classical
  two-body results, validated here against published values.
- **Clohessy–Wiltshire linearised relative motion** — used only for the
  along-track avoidance sizing estimate, and labelled as an estimate.
- **Quantile regression for prediction intervals; permutation importance** —
  standard ML practice.
