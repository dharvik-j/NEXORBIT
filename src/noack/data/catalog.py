"""Normalised space-object catalogue with provenance and freshness.

One record type for every source. OMM, TLE, and SATCAT all reduce to
``SpaceObject``, so downstream code never branches on where data came from.

FRESHNESS THRESHOLDS — justified, not chosen for roundness (brief §4)
    Phase 2 measured TLE-to-TLE propagation residuals on 26,930 real pairs.
    Median residual at ~0.4 day propagation was 0.289 km, and residuals grow
    with interval. Phase 1 measured SGP4 along-track growth of order 1-3 km/day
    for LEO. The bands follow from that measured growth:

      FRESH    <= 3 days   within nominal SGP4 validity; error ~1-10 km
      AGING    <= 7 days   still commonly used operationally; error ~10-30 km
      STALE    <= 30 days  beyond useful validity; error can exceed 100 km
      INVALID  > 30 days, or the element set does not parse / cannot propagate

    A 1 km conjunction threshold is already below the FRESH-band error, which is
    why Phase 4 reports screening distances with their data age attached rather
    than a bare number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Iterable, Iterator, Optional

import numpy as np

from noack.orbital.timescales import parse_tle_epoch

FRESH_DAYS = 3.0
AGING_DAYS = 7.0
STALE_DAYS = 30.0

SCHEMA_VERSION = "catalog-v1"


class ObjectType(str, Enum):
    """SATCAT object classes, plus UNKNOWN where the source is silent."""

    PAYLOAD = "PAYLOAD"
    ROCKET_BODY = "ROCKET_BODY"
    DEBRIS = "DEBRIS"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def from_satcat(cls, code: str) -> "ObjectType":
        return {"PAY": cls.PAYLOAD, "R/B": cls.ROCKET_BODY,
                "DEB": cls.DEBRIS}.get((code or "").strip().upper(), cls.UNKNOWN)


class OpsStatus(str, Enum):
    """Operational status. Distinguishes an active spacecraft from a dead one."""

    OPERATIONAL = "OPERATIONAL"
    NONOPERATIONAL = "NONOPERATIONAL"
    PARTIAL = "PARTIAL"
    DECAYED = "DECAYED"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def from_satcat(cls, code: str) -> "OpsStatus":
        return {"+": cls.OPERATIONAL, "-": cls.NONOPERATIONAL,
                "P": cls.PARTIAL, "B": cls.PARTIAL, "S": cls.PARTIAL,
                "D": cls.DECAYED}.get((code or "").strip(), cls.UNKNOWN)


class Freshness(str, Enum):
    FRESH = "FRESH"
    AGING = "AGING"
    STALE = "STALE"
    INVALID = "INVALID"


def classify_freshness(age_days: float) -> Freshness:
    """Band an element-set age. Negative ages (epoch in the future) use |age|."""
    a = abs(age_days)
    if not np.isfinite(a) or a > STALE_DAYS:
        return Freshness.INVALID
    if a <= FRESH_DAYS:
        return Freshness.FRESH
    if a <= AGING_DAYS:
        return Freshness.AGING
    return Freshness.STALE


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where one record came from. Every field is recorded or explicitly None."""

    source: str
    source_url: str
    source_timestamp: Optional[datetime]
    ingestion_timestamp: datetime
    data_format: str
    from_cache: bool
    notes: tuple[str, ...] = ()

    def describe(self) -> str:
        ts = self.source_timestamp.isoformat() if self.source_timestamp else "unavailable"
        return (f"{self.source} [{self.data_format}] fetched={ts} "
                f"cache={self.from_cache}")


@dataclass(frozen=True, slots=True)
class SpaceObject:
    """One catalogued object, normalised across sources.

    Orbital elements are carried as the TLE line pair because that is what the
    canonical Phase 1 propagator consumes. Position is NEVER stored here — it is
    always derived from these elements at a requested epoch (brief §5).
    """

    norad_id: int
    name: Optional[str]
    intl_designator: Optional[str]
    object_type: ObjectType
    ops_status: OpsStatus
    epoch: datetime
    line1: str
    line2: str
    provenance: Provenance
    #: SATCAT extras. None where SATCAT had no row for this object.
    owner: Optional[str] = None
    launch_date: Optional[str] = None
    rcs_m2: Optional[float] = None
    schema_version: str = SCHEMA_VERSION

    def age_days(self, at: datetime) -> float:
        if at.tzinfo is None:
            raise ValueError("reference time must be timezone-aware UTC")
        return (at - self.epoch).total_seconds() / 86400.0

    def freshness(self, at: datetime) -> Freshness:
        return classify_freshness(self.age_days(at))

    @property
    def is_debris(self) -> bool:
        return self.object_type in (ObjectType.DEBRIS, ObjectType.ROCKET_BODY)

    @property
    def is_active(self) -> bool:
        return self.ops_status == OpsStatus.OPERATIONAL


# --------------------------------------------------------------------------
# OMM -> TLE
# --------------------------------------------------------------------------

def _fmt_exp(value: float) -> str:
    """TLE exponential field: sign, 5 mantissa digits, signed 1-digit exponent."""
    if value == 0.0:
        return " 00000-0"
    sign = "-" if value < 0 else " "
    v = abs(value)
    exp = 0
    while v >= 1.0:
        v /= 10.0
        exp += 1
    while v < 0.1 and v > 0:
        v *= 10.0
        exp -= 1
    return f"{sign}{int(round(v * 1e5)):05d}{exp:+d}".replace("+", "+")


def _checksum(line: str) -> int:
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0)
               for c in line[:68]) % 10


def omm_to_tle(rec: dict) -> tuple[str, str]:
    """Render an OMM/JSON record as a canonical 69-character TLE pair.

    Converting to TLE rather than adding a second element path keeps ONE
    propagation route through the Phase 1 engine (brief §27: do not create a
    second orbital calculation).
    """
    norad = int(rec["NORAD_CAT_ID"])
    epoch = datetime.fromisoformat(rec["EPOCH"].replace("Z", "+00:00"))
    if epoch.tzinfo is None:
        epoch = epoch.replace(tzinfo=timezone.utc)
    yy = epoch.year % 100
    doy = (epoch - datetime(epoch.year, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400.0 + 1.0

    # OBJECT_ID is "1998-067A"; the TLE field is 2-digit year + launch + piece,
    # i.e. "98067A". Keeping the century would overflow columns 10-17.
    intl = (rec.get("OBJECT_ID") or "").replace("-", "")
    if len(intl) >= 7 and intl[:2] in ("19", "20"):
        intl = intl[2:]
    intl_field = f"{intl[:2]:>2}{intl[2:5]:0>3}{intl[5:]:<3}"[:8]

    ndot = float(rec.get("MEAN_MOTION_DOT") or 0.0)
    ndot_s = f"{'-' if ndot < 0 else ' '}.{int(round(abs(ndot) * 1e8)):08d}"[:10]

    l1 = (f"1 {norad:05d}{(rec.get('CLASSIFICATION_TYPE') or 'U')[0]} "
          f"{intl_field:<8} {yy:02d}{doy:012.8f} {ndot_s:>10} "
          f"{_fmt_exp(float(rec.get('MEAN_MOTION_DDOT') or 0.0))} "
          f"{_fmt_exp(float(rec.get('BSTAR') or 0.0))} "
          f"{int(rec.get('EPHEMERIS_TYPE') or 0)} "
          f"{int(rec.get('ELEMENT_SET_NO') or 999):4d}")
    l1 = f"{l1:<68}"
    l1 = l1[:68] + str(_checksum(l1))

    l2 = (f"2 {norad:05d} {float(rec['INCLINATION']):8.4f} "
          f"{float(rec['RA_OF_ASC_NODE']):8.4f} "
          f"{int(round(float(rec['ECCENTRICITY']) * 1e7)):07d} "
          f"{float(rec['ARG_OF_PERICENTER']):8.4f} "
          f"{float(rec['MEAN_ANOMALY']):8.4f} "
          f"{float(rec['MEAN_MOTION']):11.8f}"
          f"{int(rec.get('REV_AT_EPOCH') or 0):5d}")
    l2 = f"{l2:<68}"
    l2 = l2[:68] + str(_checksum(l2))
    return l1, l2


# --------------------------------------------------------------------------
# Catalogue assembly
# --------------------------------------------------------------------------

@dataclass
class CatalogReport:
    """What happened during ingestion. Counts, never silent drops."""

    ingested: int = 0
    rejected: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    satcat_matched: int = 0
    satcat_missing: int = 0
    by_type: dict[str, int] = field(default_factory=dict)
    by_freshness: dict[str, int] = field(default_factory=dict)

    def note(self, reason: str) -> None:
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        self.rejected += 1

    def describe(self) -> str:
        lines = [f"ingested {self.ingested:,} objects, rejected {self.rejected:,}",
                 f"  SATCAT matched {self.satcat_matched:,}, "
                 f"missing {self.satcat_missing:,}"]
        if self.by_type:
            lines.append("  by type: " + ", ".join(
                f"{k} {v:,}" for k, v in sorted(self.by_type.items(),
                                                key=lambda kv: -kv[1])))
        if self.by_freshness:
            lines.append("  by freshness: " + ", ".join(
                f"{k} {v:,}" for k, v in sorted(self.by_freshness.items(),
                                                key=lambda kv: -kv[1])))
        if self.reasons:
            lines.append("  rejections: " + ", ".join(
                f"{k} {v:,}" for k, v in sorted(self.reasons.items(),
                                                key=lambda kv: -kv[1])))
        return "\n".join(lines)


def build_satcat_index(rows: Iterable[dict]) -> dict[int, dict]:
    idx: dict[int, dict] = {}
    for r in rows:
        try:
            idx[int(r["NORAD_CAT_ID"])] = r
        except (KeyError, ValueError, TypeError):
            continue
    return idx


def from_omm(records: Iterable[dict], provenance: Provenance,
             satcat: Optional[dict[int, dict]] = None,
             report: Optional[CatalogReport] = None,
             now: Optional[datetime] = None) -> list[SpaceObject]:
    """Normalise OMM/JSON records into SpaceObjects."""
    rep = report or CatalogReport()
    now = now or datetime.now(timezone.utc)
    out: list[SpaceObject] = []

    for rec in records:
        try:
            norad = int(rec["NORAD_CAT_ID"])
            l1, l2 = omm_to_tle(rec)
            epoch = parse_tle_epoch(l1)
        except Exception:                                    # noqa: BLE001
            rep.note("omm_conversion_failed")
            continue

        sat = (satcat or {}).get(norad)
        if sat is None:
            rep.satcat_missing += 1
            otype, status = ObjectType.UNKNOWN, OpsStatus.UNKNOWN
            owner = launch = None
            rcs = None
        else:
            rep.satcat_matched += 1
            otype = ObjectType.from_satcat(sat.get("OBJECT_TYPE", ""))
            status = OpsStatus.from_satcat(sat.get("OPS_STATUS_CODE", ""))
            owner = sat.get("OWNER") or None
            launch = sat.get("LAUNCH_DATE") or None
            try:
                rcs = float(sat["RCS"]) if sat.get("RCS") else None
            except (ValueError, TypeError):
                rcs = None

        obj = SpaceObject(
            norad_id=norad, name=rec.get("OBJECT_NAME"),
            intl_designator=rec.get("OBJECT_ID"), object_type=otype,
            ops_status=status, epoch=epoch, line1=l1, line2=l2,
            provenance=provenance, owner=owner, launch_date=launch, rcs_m2=rcs)

        rep.by_type[otype.value] = rep.by_type.get(otype.value, 0) + 1
        f = obj.freshness(now).value
        rep.by_freshness[f] = rep.by_freshness.get(f, 0) + 1
        out.append(obj)
        rep.ingested += 1

    return out


def deduplicate(objects: Iterable[SpaceObject],
                report: Optional[CatalogReport] = None) -> list[SpaceObject]:
    """One record per NORAD id, keeping the most recent epoch.

    Phase 1 measured 60.1% phantom duplicates in an undeduplicated corpus; the
    same fault would inflate every conjunction count here.
    """
    best: dict[int, SpaceObject] = {}
    dropped = 0
    for o in objects:
        cur = best.get(o.norad_id)
        if cur is None or o.epoch > cur.epoch:
            if cur is not None:
                dropped += 1
            best[o.norad_id] = o
        else:
            dropped += 1
    if report is not None and dropped:
        report.reasons["duplicate_object"] = dropped
    return sorted(best.values(), key=lambda o: o.norad_id)
