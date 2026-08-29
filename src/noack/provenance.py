"""Provenance records.

Phase 1 audit finding: SDARC emits numbers with no traceable origin — a
"Mission Success Rate" that is a hardcoded literal, debris positions whose
reference frame is never stated, and TLEs propagated 52 days outside their
validity with no indication to the caller.

The project rule (master brief §22) is that a number without provenance is not
a trusted system output. Every state this package produces therefore carries
the record below, and downstream layers are expected to propagate it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a value came from and how far it can be trusted.

    Attributes
    ----------
    source:
        Origin of the underlying observation, e.g. ``"tle:inputs/tle_raw.txt"``.
    epoch:
        UTC epoch of the *source data*, not of the derived value.
    method:
        How the value was produced, e.g. ``"sgp4"``.
    frame:
        Reference frame of any vector quantity. Never ``None`` for a state.
    time_system:
        Time system the epoch is expressed in.
    data_version:
        Identifier for the dataset snapshot.
    model_version:
        Identifier for the algorithm/model version.
    """

    source: str
    epoch: datetime
    method: str
    frame: Optional[str] = None
    time_system: str = "UTC"
    data_version: Optional[str] = None
    model_version: Optional[str] = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.epoch.tzinfo is None:
            raise ValueError(
                "Provenance.epoch must be timezone-aware. SDARC used naive "
                "datetimes throughout, which is how UTC/UT1 ambiguity hides."
            )

    def with_note(self, note: str) -> "Provenance":
        """Return a copy with an extra note appended (records stay immutable)."""
        return Provenance(
            source=self.source, epoch=self.epoch, method=self.method,
            frame=self.frame, time_system=self.time_system,
            data_version=self.data_version, model_version=self.model_version,
            notes=self.notes + (note,),
        )

    def describe(self) -> str:
        parts = [
            f"source={self.source}",
            f"epoch={self.epoch.isoformat()}",
            f"time_system={self.time_system}",
            f"method={self.method}",
        ]
        if self.frame:
            parts.append(f"frame={self.frame}")
        if self.data_version:
            parts.append(f"data_version={self.data_version}")
        if self.model_version:
            parts.append(f"model_version={self.model_version}")
        if self.notes:
            parts.append(f"notes={list(self.notes)}")
        return " ".join(parts)


def utc(*args, **kwargs) -> datetime:
    """Construct a timezone-aware UTC datetime. Convenience for call sites."""
    return datetime(*args, **kwargs, tzinfo=timezone.utc)
