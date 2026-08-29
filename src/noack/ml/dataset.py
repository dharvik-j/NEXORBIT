"""Track A dataset — TLE-to-TLE propagation consistency residuals.

TARGET DEFINITION
    For successive element sets of one object at epochs t0 < t1:

        r_prop  = SGP4(elements(t0), t1)     old elements propagated forward
        r_fresh = SGP4(elements(t1), t1)     fresh elements at their own epoch
        residual_km = |r_prop - r_fresh|

    The t1 set is fitted to observations near t1, so it is the best available
    estimate of the true state there.

WHAT THIS IS, AND IS NOT  (brief §4, §9)
    IS      an empirical, measured *consistency* residual between successive
            public element sets — Option 2 in the brief's label taxonomy
            ("historical orbital residuals").
    IS NOT  true position error against a precise ephemeris. This repository
            contains no precise ephemerides, so true error is not observable.
    IS NOT  covariance, and must never be presented as operational conjunction
            covariance. Both element sets carry their own fit error, so the
            residual is a loose proxy that can both over- and under-state truth.

NON-CIRCULARITY  (brief §3, §10)
    There is no closed-form expression for TLE error growth; this is precisely
    the quantity public two-line data omits. Features come only from the earlier
    element set plus the interval; the target derives from a later set the model
    never sees. This is the distinction between learning physics that exists in
    closed form (circular) and estimating something that does not (not circular).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sgp4.api import Satrec

from noack.data.tle import TleRecord
from noack.orbital.timescales import julian_date

from .features import (FEATURE_NAMES, FEATURE_VERSION, build_features,
                       elements_from_satrec, orbital_regime)

DATASET_VERSION = "ds1"

#: Physically implausible propagated radii indicate a diverged element set
#: rather than a real residual. Phase 1 found 17 such objects that SGP4 reports
#: with error code 0, so the error code alone is not a sufficient filter.
MIN_RADIUS_KM = 6500.0
MAX_RADIUS_KM = 1e5


@dataclass(frozen=True, slots=True)
class ResidualDataset:
    """Feature matrix, target, and the metadata needed for honest evaluation."""

    X: np.ndarray                  # (n, n_features)
    y_km: np.ndarray               # (n,) residual in km — the raw target
    norad_ids: np.ndarray          # (n,) grouping key; prevents object leakage
    epoch_t1: np.ndarray           # (n,) datetime64 — enables a temporal split
    regime: np.ndarray             # (n,) str — for stratified error reporting
    feature_names: tuple[str, ...]
    feature_version: str
    dataset_version: str
    n_rejected: int
    rejection_reasons: dict[str, int]

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def y_log10(self) -> np.ndarray:
        """Model target.

        The raw residual spans ~5 decades with a heavy right tail, so a model
        fitted on kilometres would be dominated by a handful of diverged
        objects. Training in log space makes the loss scale-free: an error of
        0.3 dex means "wrong by a factor of 2" at every magnitude, which is the
        operationally meaningful statement for an uncertainty estimate.
        """
        return np.log10(np.clip(self.y_km, 1e-6, None))

    def describe(self) -> str:
        pct = {q: float(np.percentile(self.y_km, q)) for q in (5, 50, 95)}
        return (
            f"ResidualDataset[{self.dataset_version}/{self.feature_version}] "
            f"n={len(self):,} objects={len(np.unique(self.norad_ids)):,} "
            f"features={len(self.feature_names)} "
            f"residual_km p5={pct[5]:.3f} p50={pct[50]:.3f} p95={pct[95]:.3f} "
            f"rejected={self.n_rejected:,}"
        )


def build(records: Sequence[TleRecord],
          *,
          max_interval_days: float = 7.0,
          min_interval_days: float = 0.01,
          max_residual_km: Optional[float] = None) -> ResidualDataset:
    """Construct the residual dataset from successive element sets.

    Args:
        records: validated TLEs; may contain many per object.
        max_interval_days: reject pairs spanning longer than this. Beyond about
            a week a TLE is outside its useful range, and the residual reflects
            "the element set expired" rather than a modellable error growth.
        min_interval_days: reject near-simultaneous pairs, where the residual is
            dominated by fit noise rather than propagation.
        max_residual_km: optional cap. Left as None by default — outliers are
            real and dropping them silently would flatter the model.
    """
    by_obj: dict[int, list[TleRecord]] = defaultdict(list)
    for rec in records:
        by_obj[rec.norad_id].append(rec)

    rows, targets, ids, epochs, regimes = [], [], [], [], []
    reasons: dict[str, int] = defaultdict(int)

    for norad, recs in by_obj.items():
        if len(recs) < 2:
            reasons["single_record_object"] += 1
            continue
        recs = sorted(recs, key=lambda r: r.epoch)

        for a, b in zip(recs[:-1], recs[1:]):
            dt_days = (b.epoch - a.epoch).total_seconds() / 86400.0
            if not (min_interval_days <= dt_days <= max_interval_days):
                reasons["interval_out_of_range"] += 1
                continue
            try:
                sat_a = Satrec.twoline2rv(a.line1, a.line2)
                sat_b = Satrec.twoline2rv(b.line1, b.line2)
            except Exception:                                   # noqa: BLE001
                reasons["twoline2rv_failed"] += 1
                continue

            jd, fr = julian_date(b.epoch)
            err_a, r_a, _ = sat_a.sgp4(jd, fr)
            err_b, r_b, _ = sat_b.sgp4(jd, fr)
            if err_a != 0 or err_b != 0:
                reasons["sgp4_error_code"] += 1
                continue

            r_a = np.asarray(r_a, dtype=np.float64)
            r_b = np.asarray(r_b, dtype=np.float64)
            if not (np.all(np.isfinite(r_a)) and np.all(np.isfinite(r_b))):
                reasons["non_finite_state"] += 1
                continue

            mag_a = float(np.linalg.norm(r_a))
            mag_b = float(np.linalg.norm(r_b))
            if not (MIN_RADIUS_KM < mag_b < MAX_RADIUS_KM):
                reasons["implausible_fresh_state"] += 1
                continue
            if not (MIN_RADIUS_KM < mag_a < MAX_RADIUS_KM):
                # The propagated set diverged. Recorded separately because it is
                # a distinct failure mode from a merely large residual.
                reasons["propagated_state_diverged"] += 1
                continue

            residual = float(np.linalg.norm(r_a - r_b))
            if max_residual_km is not None and residual > max_residual_km:
                reasons["residual_above_cap"] += 1
                continue

            elements = elements_from_satrec(sat_a)
            try:
                feats = build_features(elements, dt_days, a.checksum_ok)
            except ValueError:
                reasons["feature_build_failed"] += 1
                continue
            if not np.all(np.isfinite(feats)):
                reasons["non_finite_features"] += 1
                continue

            rows.append(feats)
            targets.append(residual)
            ids.append(norad)
            epochs.append(np.datetime64(b.epoch.replace(tzinfo=None), "s"))
            regimes.append(orbital_regime(elements.perigee_alt_km,
                                          elements.apogee_alt_km))

    if not rows:
        raise ValueError("no usable TLE pairs — cannot build dataset")

    return ResidualDataset(
        X=np.vstack(rows),
        y_km=np.asarray(targets, dtype=np.float64),
        norad_ids=np.asarray(ids, dtype=np.int64),
        epoch_t1=np.asarray(epochs),
        regime=np.asarray(regimes),
        feature_names=FEATURE_NAMES,
        feature_version=FEATURE_VERSION,
        dataset_version=DATASET_VERSION,
        n_rejected=int(sum(reasons.values())),
        rejection_reasons=dict(reasons),
    )


def load_from_tle_file(path: str | Path, **kwargs) -> ResidualDataset:
    """Convenience loader used by experiments and tests."""
    from noack.data.tle import load

    records, _report = load(path)
    return build(records, **kwargs)
