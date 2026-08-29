"""TLE ingestion: parsing, validation, de-duplication, epoch selection.

Phase 1 audit findings this module answers:

D-1  59,557 records describe only 24,907 distinct objects (2.39x duplication).
     ``collision_detector.py:16-24`` builds one Satrec per line pair with no
     de-duplication, so 58% of the screened "debris field" is phantom copies of
     objects already present.

D-2  Catalogue epochs span 55 days. SDARC's default launch time is the
     *earliest* epoch present, so 100% of records are propagated outside the
     +/-7 day window the code itself claims, median 52 days BACKWARDS.

D-3  ``tle_preprocessor.py`` validates line length and prefix but never the
     TLE checksum, so corrupt records pass through silently.

The ingestion contract here is: parse strictly, keep one record per object
(the one nearest the epoch of interest), and record what was discarded.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

from ..orbital.timescales import parse_tle_epoch

TLE_LINE_LENGTH = 69


class TleFormatError(ValueError):
    """Raised when a TLE line violates the format specification."""


def tle_checksum(line: str) -> int:
    """Modulo-10 checksum over columns 1-68.

    Digits count as themselves, '-' counts as 1, everything else as 0.
    """
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


@dataclass(frozen=True, slots=True)
class TleRecord:
    """One validated TLE, with its epoch already resolved to UTC."""

    norad_id: int
    line1: str
    line2: str
    epoch: datetime
    classification: str
    intl_designator: str
    checksum_ok: bool

    @property
    def key(self) -> int:
        return self.norad_id


@dataclass
class IngestReport:
    """What ingestion did, so the caller can see the cost of its own data."""

    path: str
    lines_read: int = 0
    records_parsed: int = 0
    records_rejected: int = 0
    checksum_failures: int = 0
    distinct_objects: int = 0
    duplicates_dropped: int = 0
    epoch_min: Optional[datetime] = None
    epoch_max: Optional[datetime] = None
    reject_reasons: dict[str, int] = field(default_factory=dict)

    def _reject(self, reason: str) -> None:
        self.records_rejected += 1
        self.reject_reasons[reason] = self.reject_reasons.get(reason, 0) + 1

    @property
    def epoch_span_days(self) -> float:
        if self.epoch_min is None or self.epoch_max is None:
            return 0.0
        return (self.epoch_max - self.epoch_min).total_seconds() / 86400.0

    def describe(self) -> str:
        lines = [
            f"TLE ingest — {self.path}",
            f"  lines read           : {self.lines_read:,}",
            f"  records parsed       : {self.records_parsed:,}",
            f"  records rejected     : {self.records_rejected:,}",
            f"  checksum failures    : {self.checksum_failures:,}",
            f"  distinct objects     : {self.distinct_objects:,}",
            f"  duplicates dropped   : {self.duplicates_dropped:,}",
            f"  epoch span           : {self.epoch_span_days:.1f} days",
        ]
        if self.epoch_min and self.epoch_max:
            lines.append(f"  epoch range          : {self.epoch_min:%Y-%m-%d %H:%M} "
                         f".. {self.epoch_max:%Y-%m-%d %H:%M} UTC")
        for reason, n in sorted(self.reject_reasons.items(), key=lambda kv: -kv[1]):
            lines.append(f"    reject[{reason}] : {n:,}")
        return "\n".join(lines)


def parse_pair(line1: str, line2: str, *, strict_checksum: bool = False) -> TleRecord:
    """Validate and parse one TLE line pair.

    ``strict_checksum=True`` rejects records whose checksum digit disagrees;
    the default records the failure but keeps the record, because real
    catalogues do contain checksum-bad lines that are otherwise usable.
    """
    l1, l2 = line1.rstrip(), line2.rstrip()
    if len(l1) != TLE_LINE_LENGTH or len(l2) != TLE_LINE_LENGTH:
        raise TleFormatError(f"line length {len(l1)}/{len(l2)}, expected 69/69")
    if not l1.startswith("1 ") or not l2.startswith("2 "):
        raise TleFormatError("line prefixes are not '1 ' and '2 '")

    try:
        norad1 = int(l1[2:7])
        norad2 = int(l2[2:7])
    except ValueError as exc:
        raise TleFormatError(f"unparsable NORAD id: {exc}") from exc
    if norad1 != norad2:
        raise TleFormatError(f"NORAD id mismatch between lines: {norad1} != {norad2}")

    epoch = parse_tle_epoch(l1)

    ok = True
    for ln in (l1, l2):
        if ln[68].isdigit() and tle_checksum(ln) != int(ln[68]):
            ok = False
    if strict_checksum and not ok:
        raise TleFormatError("checksum mismatch")

    return TleRecord(
        norad_id=norad1, line1=l1, line2=l2, epoch=epoch,
        classification=l1[7], intl_designator=l1[9:17].strip(), checksum_ok=ok,
    )


def iter_pairs(lines: Sequence[str]) -> Iterator[tuple[int, str, str]]:
    """Yield (index, line1, line2) for '1 '/'2 ' pairs.

    Unlike ``tle_preprocessor.clean_and_validate_tle_lines``, which advances by
    a fixed ``i += 2`` and desynchronises permanently after one bad line, this
    resynchronises on the next '1 ' it finds.
    """
    i, n = 0, len(lines)
    while i < n - 1:
        if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            yield i, lines[i], lines[i + 1]
            i += 2
        else:
            i += 1


def load(path: str | Path, *, strict_checksum: bool = False
         ) -> tuple[list[TleRecord], IngestReport]:
    """Parse every TLE in ``path``. No de-duplication yet — see :func:`select_epoch`."""
    path = Path(path)
    text = path.read_text(errors="replace").splitlines()
    report = IngestReport(path=str(path), lines_read=len(text))
    records: list[TleRecord] = []

    for _idx, l1, l2 in iter_pairs(text):
        try:
            rec = parse_pair(l1, l2, strict_checksum=strict_checksum)
        except TleFormatError as exc:
            report._reject(str(exc).split(":")[0][:40])
            continue
        if not rec.checksum_ok:
            report.checksum_failures += 1
        records.append(rec)

    report.records_parsed = len(records)
    if records:
        epochs = [r.epoch for r in records]
        report.epoch_min, report.epoch_max = min(epochs), max(epochs)
        report.distinct_objects = len({r.norad_id for r in records})
    return records, report


def select_epoch(records: Iterable[TleRecord], target: datetime,
                 report: Optional[IngestReport] = None) -> list[TleRecord]:
    """Keep exactly one record per object: the one nearest ``target`` in epoch.

    This is the de-duplication step SDARC omits. Choosing the *nearest* epoch
    rather than the first-seen one also minimises propagation age, which is the
    other half of finding D-2.
    """
    if target.tzinfo is None:
        raise ValueError("target epoch must be timezone-aware UTC")

    by_object: dict[int, list[TleRecord]] = defaultdict(list)
    total = 0
    for rec in records:
        by_object[rec.norad_id].append(rec)
        total += 1

    chosen: list[TleRecord] = []
    for norad, recs in by_object.items():
        recs.sort(key=lambda r: r.epoch)
        epochs = [r.epoch for r in recs]
        i = bisect_left(epochs, target)
        best, best_gap = None, None
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(recs):
                gap = abs((recs[j].epoch - target).total_seconds())
                if best_gap is None or gap < best_gap:
                    best, best_gap = recs[j], gap
        chosen.append(best)

    chosen.sort(key=lambda r: r.norad_id)
    if report is not None:
        report.duplicates_dropped = total - len(chosen)
        report.distinct_objects = len(chosen)
    return chosen


def propagation_ages_days(records: Sequence[TleRecord],
                          target: datetime) -> list[float]:
    """Signed age in days of each record relative to ``target``.

    Positive means the TLE epoch precedes the target (forward propagation).
    """
    return [(target - r.epoch).total_seconds() / 86400.0 for r in records]


def filter_by_age(records: Sequence[TleRecord], target: datetime,
                  max_age_days: float = 7.0
                  ) -> tuple[list[TleRecord], list[TleRecord]]:
    """Split records into (usable, too_stale) by |epoch - target|.

    Phase 1 does not silently discard stale data — it returns both halves so the
    caller must decide, and so the count can be reported.
    """
    keep, drop = [], []
    limit = timedelta(days=max_age_days)
    for r in records:
        (keep if abs(r.epoch - target) <= limit else drop).append(r)
    return keep, drop
