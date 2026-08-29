# Data Audit

Every dataset in SDARC @ `43f8115`.

---

## Dataset 1 — `inputs/tle_raw.txt`

| Property | Value |
|---|---|
| Format | Two-line element sets, 69 chars/line, strict L1/L2 alternation |
| Size | 8.46 MB / 119,114 lines |
| Records | **59,557** TLE pairs |
| Distinct objects | **24,907** NORAD IDs |
| Duplication | mean **2.39** records per object; 35,727 phantom records (**60.1%**) |
| Epoch range | 2025-01-16 21:19 UTC → 2025-03-13 01:58 UTC |
| Epoch span | **55.2 days** |
| Line-length integrity | 119,114 / 119,114 lines are exactly 69 chars |
| Checksum failures | **0** (all records pass the mod-10 checksum) |
| **Source** | **UNKNOWN — not recorded anywhere in the repository** |
| **License** | **UNKNOWN** |
| **Retrieval date** | **UNKNOWN** |

### D-1 — Provenance is absent

**FACT.** No README section, config entry, comment, or metadata file records
where this catalogue came from, when it was retrieved, or under what terms.

**OBSERVATION.** The epoch range and object count are consistent with a public
catalogue (CelesTrak or Space-Track) accumulated over roughly two months, but
this is inference, not fact. Space-Track's terms restrict redistribution; if
that is the origin, republishing this file may not be permissible. **This must
be resolved before NOACK distributes any catalogue.**

### D-2 — Duplication structure

**FACT.** Records per object:

| records/object | objects |
|---|---|
| 1 | 5,119 |
| 2 | 8,925 |
| 3 | 7,995 |
| 4 | 1,741 |
| 5 | 1,123 |
| 6 | 4 |

For the 19,788 objects with more than one record, the spread between their own
earliest and latest epoch is **median 0.6 days** (mean 0.6, max 5.9).

**OBSERVATION.** The duplicates are near-simultaneous re-issues of the same
object — i.e. the file is a **concatenation of daily catalogue snapshots**, not
a single-epoch catalogue. The 55-day span comes from *different objects* being
captured on different days, not from any object being tracked for 55 days.

**Consequence.** Treating each record as an independent object (which
`collision_detector.load_tle_data()` does) inflates the hazard population by
60% and screens the same physical object several times at inconsistent epochs.

### D-3 — Epoch staleness at the system's own default

**FACT (measured).** `TimestampSelector` defaults the launch time to the
**earliest** epoch in the file (2025-01-16 21:19:17), while claiming a 7-day
validity window.

| statistic | propagation age |
|---|---|
| median | **−52.0 days** (SGP4 run backwards) |
| mean | −52.4 days |
| range | −55.2 … 0.0 days |
| within ±3 days | **0.00%** |
| beyond ±7 days | **100.00%** |

After NOACK's nearest-epoch de-duplication, **1 object out of 23,720** falls
within ±7 days of that timestamp.

### D-4 — Format edge cases

**FACT.** Two NORAD-ID formats coexist: space-padded (`1    11U`) and
zero-padded (`1 00011U`) — further evidence of a multi-source merge.

**FACT.** **110 records use Alpha-5 designators** (`T0006`, `T0007`, …), the
format extension for catalogue numbers ≥ 100,000 in which the first character is
a letter. These are almost certainly analyst/uncorrelated-track objects.

**LIMITATION (NOACK, technical debt).** `noack.data.tle.parse_pair` currently
rejects these as "unparsable NORAD id". SDARC accepts them because `int()`
happens to fail silently into its broad `except`. **Alpha-5 decoding is not yet
implemented in NOACK** — logged in `phase1_report.md` §27.

### D-5 — Physically invalid records

**FACT (measured).** Propagating 23,720 de-duplicated objects to the default
epoch:

| outcome | count |
|---|---|
| valid states | 23,467 |
| mean eccentricity outside [0,1) | 128 |
| `mrt < 1.0` — object has decayed | 118 |
| semi-latus rectum < 0 | 3 |
| **error code 0 but implausible radius** | **4** |

The last row is the dangerous one: SGP4 reports success and returns a radius up
to 6.1 × 10¹³ km. SDARC's `if e != 0: continue` accepts these.

---

## Dataset 2 — `data/rocket_parameters.csv`

| Property | Value |
|---|---|
| Rows | 48 launch vehicles + header |
| Columns | 14 |
| Missing values | none |
| **Source** | **UNKNOWN — not recorded** |

### D-6 — `Mass_kg` holds payload-scale values *(critical)*

**FACT (measured against published liftoff masses).**

| vehicle | `Mass_kg` in CSV | published liftoff mass | ratio |
|---|---|---|---|
| Electron | 225 | ~13,000 | 58× |
| Falcon 9 | 25,000 | ~549,054 | 22× |
| Saturn V | 85,000 | ~2,970,000 | 35× |
| Space Shuttle | 104,000 | ~2,030,000 | 20× |
| PSLV | 17,000 | ~320,000 | 19× |

Median understatement **22×**.

**FACT.** `trajectory_calculator.py:20` uses this column as initial total mass in
`a = thrust / mass(t)`. Electron: 934,000 N ÷ 225 kg = 4,151 m/s² ≈ **423 g**.

**FACT (measured).** Median implied thrust-to-weight across the CSV is **31**.
Real launch vehicles lift off at 1.2–1.8.

**OBSERVATION.** The values look like payload capacity, not vehicle mass. This
single column is the proximate cause of every unphysical trajectory result in
`orbital_audit.md` O-5.

### D-7 — Column semantics are mislabelled

**FACT.** Columns `x0`, `y0`, `z0` contain **latitude, longitude, and a constant
zero**. Electron: `-39.261, 177.864, 0` — the coordinates of Māhia Peninsula.

`trajectory_calculator.py:30` unpacks them correctly as `lat0, lon0, z0_init`,
so behaviour is right despite the names. But `app.py:251` exposes them to the
frontend as `Launch_Site_Coordinates`, and `ddql_optimizer.py`'s test block
treats `-39.261` as an **x-position in metres**.

**FACT.** `z0` is `0` for all 48 rows — a dead column.

### D-8 — Unused and internally inconsistent columns

**FACT.** `Initial_Velocity_v0_m_per_s` and `Total_Fuel_Capacity_kg` are never
read by any module.

**FACT.** They are also inconsistent with `Mass_kg`: Electron has
`Total_Fuel_Capacity_kg = 4,300` but `Mass_kg = 225` — more fuel than total mass.

**FACT.** `Inclination_Angle_phi_deg` equals the launch-site latitude in every
row (the minimum achievable inclination — a defensible simplification), but
`trajectory_calculator.py:43-44` then uses it as a **launch azimuth**
(`cos(phi0)`, `sin(phi0)` as x/y thrust direction). Inclination and azimuth are
different quantities.

### D-9 — Category errors and fabricated rows

**FACT.** 11 rows are **spacecraft, not launch vehicles**: Voyager 1, New
Horizons, Parker Solar Probe, Mars Insight, Perseverance Rover, Luna 25,
Chandrayaan-3, Aditya-L1, JUICE, Psyche, OSIRIS-REx. All are typed
`Type_of_Orbit = Interplanetary` with `Max_Altitude_km = 50000`.

**FACT.** `OrbitSelector` offers only LEO / MEO / GEO / HEO. **"Interplanetary"
is unreachable**, so all 11 rows are dead data.

**FACT.** Several rows are duplicates with fabricated-looking parameters:
Psyche and OSIRIS-REx are identical to Falcon 9 (`500000, 25000, 7600000, 162`);
Perseverance Rover and Mars Insight are identical to each other
(`924000, 25000, 7600000, 162`).

---

## Labels — how are they created?

**FACT.** **There is no label set anywhere in the repository.**

No target column, no annotation file, no ground truth, no train/validation/test
split. The only classification-like output is the deterministic threshold test
in `collision_detector.py`, which produces `0` on the default configuration.

The master brief asks specifically where labels come from. The answer is:
**they do not exist**. Any Phase 2 supervised work must therefore create them,
and `ml_audit.md` M-6 records the circularity trap that creation must avoid — if
the label is a threshold on the same physics the features encode, the model
learns nothing.

---

## Phase 1 response

`noack.data.tle` implements what the audit found missing:

| Finding | Response |
|---|---|
| D-2 duplication | `select_epoch()` — one record per NORAD ID, nearest to the target epoch |
| D-3 staleness | `filter_by_age()` returns **both** halves; `propagation_ages_days()` exposes signed ages; states carry a provenance warning past ±7 days |
| D-4 desync | `iter_pairs()` resynchronises on the next `1 ` instead of stepping blindly by 2 |
| D-5 invalid records | validity checks beyond the SGP4 error code |
| checksums | `tle_checksum()` + strict/lenient modes |
| D-1 provenance | every state carries source, epoch, frame, time system, method, model version |

Measured on the real corpus: 59,447 parsed, 110 rejected (Alpha-5), 35,727
duplicates removed, 23,720 distinct objects, 23,467 valid states.
