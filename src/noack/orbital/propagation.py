"""SGP4 propagation returning frame-tagged, provenance-carrying states.

Phase 1 audit findings this module answers:

O-3  ``collision_detector.py:55`` treats ``e != 0`` as the only failure mode.
     Measured: 17 catalogue objects return error code 0 and a physically
     impossible radius, the worst at 6.1e13 km. Error code 0 is necessary but
     not sufficient — the state must also be sanity-checked.

O-4  SDARC propagates one object at a time in a Python loop. Measured
     decomposition shows per-object numpy work is 81% of the inner loop and
     the fully vectorised equivalent is 8.3x faster, at no cost in accuracy.

P-1  The catalogue is re-parsed on every ``detect_collisions`` call
     (``collision_detector.py:28``). Satrec construction is done once here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Sequence

import numpy as np
from sgp4.api import SGP4_ERRORS, Satrec, SatrecArray

from ..data.tle import TleRecord
from ..provenance import Provenance
from .frames import Frame, StateVector
from .timescales import julian_date

# Physically admissible geocentric radii. Below the surface or beyond ~10x GEO
# means the propagation diverged regardless of what the error code says.
MIN_RADIUS_KM = 6_300.0
MAX_RADIUS_KM = 500_000.0

MODEL_VERSION = "sgp4-python/2.27 (Vallado C++ core), WGS-72"


@dataclass(frozen=True, slots=True)
class PropagationResult:
    """Bulk propagation output, with failures kept rather than discarded."""

    norad_ids: np.ndarray          # (n,)
    position_km: np.ndarray        # (n, 3) TEME
    velocity_km_s: np.ndarray      # (n, 3) TEME
    valid: np.ndarray              # (n,) bool
    error_code: np.ndarray         # (n,) int, sgp4 error codes
    epoch: datetime
    frame: Frame = Frame.TEME

    @property
    def n_total(self) -> int:
        return int(self.norad_ids.size)

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def radius_km(self) -> np.ndarray:
        return np.linalg.norm(self.position_km, axis=1)

    def failures_by_reason(self) -> dict[str, int]:
        out: dict[str, int] = {}
        bad_code = self.error_code != 0
        for code in np.unique(self.error_code[bad_code]):
            msg = SGP4_ERRORS.get(int(code), f"error {int(code)}")
            out[msg] = int((self.error_code == code).sum())
        implausible = int(((self.error_code == 0) & ~self.valid).sum())
        if implausible:
            out["error code 0 but radius implausible"] = implausible
        return out


class Sgp4Propagator:
    """Batch SGP4 over a fixed set of objects.

    Satrec objects are built once at construction; propagation is vectorised.
    """

    def __init__(self, records: Sequence[TleRecord], source: str = "tle"):
        self._records = list(records)
        self._source = source
        self._satrecs: list[Satrec] = []
        self._ids: list[int] = []
        self._skipped: list[tuple[int, str]] = []
        for rec in self._records:
            try:
                self._satrecs.append(Satrec.twoline2rv(rec.line1, rec.line2))
                self._ids.append(rec.norad_id)
            except Exception as exc:                       # noqa: BLE001
                self._skipped.append((rec.norad_id, f"{type(exc).__name__}: {exc}"))
        self._array = SatrecArray(self._satrecs) if self._satrecs else None
        self._id_arr = np.asarray(self._ids, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._satrecs)

    @property
    def skipped(self) -> list[tuple[int, str]]:
        """Objects whose TLE ``sgp4`` itself refused to load."""
        return list(self._skipped)

    def propagate(self, when: datetime) -> PropagationResult:
        """Propagate every object to ``when`` (timezone-aware UTC)."""
        if self._array is None:
            raise RuntimeError("propagator holds no objects")
        jd, fr = julian_date(when)
        e, r, v = self._array.sgp4(np.array([jd]), np.array([fr]))
        e, r, v = e[:, 0], r[:, 0, :], v[:, 0, :]

        radius = np.linalg.norm(r, axis=1)
        valid = (e == 0) & (radius > MIN_RADIUS_KM) & (radius < MAX_RADIUS_KM)
        return PropagationResult(
            norad_ids=self._id_arr, position_km=r, velocity_km_s=v,
            valid=valid, error_code=e, epoch=when,
        )

    def state_of(self, norad_id: int, when: datetime) -> Optional[StateVector]:
        """Single-object state, fully provenance-tagged. For inspection paths."""
        idx = np.flatnonzero(self._id_arr == norad_id)
        if idx.size == 0:
            return None
        i = int(idx[0])
        res = self.propagate(when)
        if not bool(res.valid[i]):
            return None
        rec = next(r for r in self._records if r.norad_id == norad_id)
        age_days = (when - rec.epoch).total_seconds() / 86400.0
        prov = Provenance(
            source=self._source, epoch=rec.epoch, method="sgp4",
            frame=Frame.TEME.value, time_system="UTC",
            model_version=MODEL_VERSION,
            notes=(f"propagated {age_days:+.2f} d from TLE epoch",),
        )
        if abs(age_days) > 7.0:
            prov = prov.with_note(
                f"WARNING: {abs(age_days):.1f} d exceeds nominal SGP4 validity"
            )
        return StateVector(
            position_km=res.position_km[i], velocity_km_s=res.velocity_km_s[i],
            frame=Frame.TEME, provenance=prov,
        )


def ranges_to(result: PropagationResult, reference_km: np.ndarray,
              reference_frame: Frame) -> np.ndarray:
    """Vectorised distance from every propagated object to one reference point.

    Enforces the frame guard that SDARC lacks, then computes all ranges in a
    single numpy call rather than per object — the change measured at 8.3x.
    Invalid objects return ``inf`` so they can never register as close.
    """
    if reference_frame is not result.frame:
        from .frames import FrameMismatchError
        raise FrameMismatchError(
            f"reference point is {reference_frame.value} but propagated states "
            f"are {result.frame.value}; convert before computing ranges"
        )
    d = np.linalg.norm(result.position_km - reference_km, axis=1)
    return np.where(result.valid, d, np.inf)
