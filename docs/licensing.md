# Licensing Review

Checked 2026-08-29 via the GitHub Licenses API and direct repository inspection.

---

## Findings

| Repository | Declared license | LICENSE file | API `license` field | Status |
|---|---|---|---|---|
| `thrishankkuntimaddi/Enhanced-Space-Debris-…` (SDARC) | README says "MIT" | **absent** | `null` (404 on `/license`) | **UNLICENSED** |
| `spaceth/orbit` | — | **absent** | 404 | **UNLICENSED** |
| `ahmad-moussawi/track-space-debris` | — | **absent** | 404 | **UNLICENSED** |
| `thkruz/keeptrack.space` | AGPL-3.0 | present | `agpl-3.0` | **STRONG COPYLEFT** |

---

## L-1 — Three of four references are unlicensed *(critical)*

**FACT.** Absent an explicit license grant, works are **all rights reserved**
under default copyright. Public visibility on GitHub grants the right to view
and fork *within GitHub*, per the GitHub Terms of Service — it does **not** grant
rights to copy, modify, or redistribute outside that.

**FACT.** SDARC's README contains the sentence *"This project is licensed under
the MIT License."* A README sentence is **not** a license grant: there is no
LICENSE file, no copyright line, and no MIT text anywhere in the repository.
GitHub's own license detector reports `null`.

**OBSERVATION.** The author's intent appears to be MIT. Intent is not a grant,
and a downstream project cannot rely on it.

### Consequence for NOACK

**NOACK may not copy code from any of the four reference repositories.**

This is not a stylistic preference — it is the legal position. It happens to
align exactly with the architectural principle the master brief already
mandates (§5, §25): *read → understand → decide → reimplement independently*.

## L-2 — KeepTrack is AGPL-3.0

**FACT.** Confirmed: `agpl-3.0`.

AGPL-3.0 is strong copyleft **with a network clause** (§13): running a modified
version to serve users over a network triggers the obligation to offer those
users the complete corresponding source. For a browser-served application like
NOACK, "distribution" is effectively continuous.

**Consequence.** Adopting KeepTrack code would relicense NOACK as AGPL-3.0.
That is a strategic decision, not an implementation detail, and it has not been
taken. Until it is, KeepTrack is **STUDY ONLY**: read the source, understand the
technique, reimplement independently, and record the clean-room path.

**Techniques worth studying (not copying):** Web Worker partitioning,
typed-array buffer layout, decoupling propagation rate from frame rate,
conjunction pre-filtering. None of these is novel to KeepTrack; all are
documented in the general literature, which makes independent reimplementation
straightforward to defend.

---

## Dependency licenses (NOACK's own stack)

| Package | License | Role | Note |
|---|---|---|---|
| `sgp4` (Brandon Rhodes) | MIT | propagation | Vallado C++ core; permissive |
| `numpy` | BSD-3-Clause | arrays | |
| `scipy` | BSD-3-Clause | root-finding (SDARC only) | |
| `pandas` | BSD-3-Clause | CSV | |
| `plotly` | MIT | figures | |
| `kaleido` | MIT | static export | |
| `flask` / `flask-cors` / `gunicorn` | BSD-3-Clause / MIT | SDARC web layer | |
| `pytest` | MIT | tests | |

**FACT.** No copyleft dependency is present in NOACK's own package. The
`noack` package depends only on `numpy` and `sgp4` at runtime.

---

## Data licensing

**FACT.** `inputs/tle_raw.txt` has **no recorded source, retrieval date, or
license**. See `data_audit.md` D-1.

**OBSERVATION.** The content is consistent with a public catalogue
(CelesTrak or Space-Track) accumulated over ~2 months. This is inference.

**LIMITATION — must be resolved before any redistribution.** US Space Force /
Space-Track data carries terms restricting redistribution to third parties;
CelesTrak redistributes under its own terms. Until the origin is established,
NOACK should:

1. treat the file as **input only**, never redistribute it;
2. for Phase 4, ingest from a **named source with recorded terms**, and stamp
   that source into the provenance record (already supported —
   `Provenance.source` / `data_version`);
3. not publish any derived catalogue without confirming terms.

---

## Actions taken in Phase 1

| Action | Status |
|---|---|
| No code copied from any reference repository | ✅ `noack/` is written from first principles |
| SDARC cloned for study and reproduction only | ✅ kept in a separate directory, not vendored into `noack/` |
| One line of SDARC modified, for reproduction only | ✅ `mission_report.py:131`, documented in `baseline.md` |
| NOACK's own license | ⬜ **not yet chosen** — see below |
| TLE data provenance | ⬜ **unresolved** |

## Open decision — NOACK's own license

Not yet chosen, and it should be, because it constrains what may be adopted
later.

| Option | Implication |
|---|---|
| MIT / Apache-2.0 | Maximum reuse. **Forecloses adopting KeepTrack code**, permanently. |
| AGPL-3.0 | Permits adopting KeepTrack code. Obliges NOACK to offer source to all network users. |
| Proprietary / unlicensed | Same practical effect as the reference repos — nobody else can use it. Not recommended for a project intended to be defensible and shareable. |

**Recommendation:** choose **Apache-2.0** and treat all four references as study
only. Apache-2.0 adds an explicit patent grant over MIT, which matters for an
aerospace-adjacent project. The techniques worth taking from KeepTrack are
general and independently implementable; accepting network copyleft across the
entire platform to avoid reimplementing a worker/buffer pattern is a poor trade.

**This decision is deferred to the user** — flagged here as a Phase 2 blocker
rather than taken unilaterally.
