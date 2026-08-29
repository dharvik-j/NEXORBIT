"""Track B — orbital anomaly / manoeuvre detection.

THE PHYSICAL ASYMMETRY THIS EXPLOITS
    Atmospheric drag removes energy, so for an unpowered object the semi-major
    axis can only *decrease*. A significant **increase** in ``a`` between
    successive element sets therefore cannot be drag: it is either a manoeuvre
    or a data-quality fault. That asymmetry gives a physics-based detector that
    needs no labels at all, and it is the baseline any learned model must beat
    (brief §11).

WHAT IS DELIBERATELY NOT CLAIMED  (brief §5)
    A positive detection is "an element change drag cannot explain". It is NOT
    a confirmed spacecraft manoeuvre. Without operator ephemerides or manoeuvre
    logs this repository cannot distinguish:
        a real manoeuvre  |  an element-set fit error  |  a catalogue mismatch
    All three appear identically in two-line data. Outputs therefore carry the
    weaker, defensible label.

EVALUATION WITHOUT LABELS
    There is no manoeuvre ground truth here. The physics rule supplies a
    *weak, physics-derived* label (brief §9, Option 1) used only to measure
    whether an unsupervised detector recovers the same objects. Agreement is
    evidence of a shared signal, not proof either is correct.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from sgp4.api import Satrec

from noack.data.tle import TleRecord

from .features import ElementSet, elements_from_satrec, orbital_regime

#: Drag cannot raise the semi-major axis. This margin absorbs element-set fit
#: noise so that ordinary refits are not reported as manoeuvres.
DEFAULT_SMA_RISE_KM = 0.5


@dataclass(frozen=True, slots=True)
class ElementDelta:
    """Change in orbital elements between two successive element sets."""

    norad_id: int
    epoch_start: object
    epoch_end: object
    dt_days: float
    d_sma_km: float
    d_ecc: float
    d_inc_deg: float
    d_raan_deg: float
    d_mean_motion: float
    sma_km: float
    perigee_alt_km: float
    regime: str
    #: The earlier element set's OWN fitted decay rate (sgp4 units, rad/min^2)
    #: and its mean motion. Both are independent of the observed (n0, n1) pair,
    #: which matters: sma_km is derived FROM mean motion, so using the observed
    #: mean-motion change to predict the semi-major-axis change is circular.
    ndot: float = 0.0
    mean_motion_rev_day: float = 0.0

    @property
    def sma_rate_km_day(self) -> float:
        return self.d_sma_km / self.dt_days if self.dt_days > 0 else 0.0


FEATURE_NAMES = ("d_sma_km", "abs_d_sma_km", "sma_rate_km_day", "d_ecc",
                 "abs_d_inc_deg", "abs_d_raan_deg", "d_mean_motion",
                 "perigee_alt_km", "dt_days")


def _angle_diff(a: float, b: float) -> float:
    """Signed difference of two angles in degrees, wrapped to (-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def build_deltas(records: Sequence[TleRecord], *,
                 max_interval_days: float = 7.0,
                 min_interval_days: float = 0.01) -> list[ElementDelta]:
    """Compute element changes for every successive pair of each object."""
    by_obj: dict[int, list[TleRecord]] = defaultdict(list)
    for rec in records:
        by_obj[rec.norad_id].append(rec)

    out: list[ElementDelta] = []
    for norad, recs in by_obj.items():
        if len(recs) < 2:
            continue
        recs = sorted(recs, key=lambda r: r.epoch)
        for a, b in zip(recs[:-1], recs[1:]):
            dt = (b.epoch - a.epoch).total_seconds() / 86400.0
            if not (min_interval_days <= dt <= max_interval_days):
                continue
            try:
                ea = elements_from_satrec(Satrec.twoline2rv(a.line1, a.line2))
                eb = elements_from_satrec(Satrec.twoline2rv(b.line1, b.line2))
            except Exception:                                # noqa: BLE001
                continue
            if not np.isfinite(ea.sma_km) or not np.isfinite(eb.sma_km):
                continue
            out.append(ElementDelta(
                norad_id=norad, epoch_start=a.epoch, epoch_end=b.epoch,
                dt_days=dt,
                d_sma_km=eb.sma_km - ea.sma_km,
                d_ecc=eb.eccentricity - ea.eccentricity,
                d_inc_deg=_angle_diff(eb.inclination_deg, ea.inclination_deg),
                d_raan_deg=_angle_diff(eb.raan_deg, ea.raan_deg),
                d_mean_motion=eb.mean_motion_rev_day - ea.mean_motion_rev_day,
                sma_km=ea.sma_km, perigee_alt_km=ea.perigee_alt_km,
                regime=orbital_regime(ea.perigee_alt_km, ea.apogee_alt_km),
                ndot=ea.ndot, mean_motion_rev_day=ea.mean_motion_rev_day,
            ))
    return out


def delta_matrix(deltas: Sequence[ElementDelta]) -> np.ndarray:
    """Feature matrix for unsupervised detectors."""
    return np.array([[
        d.d_sma_km, abs(d.d_sma_km), d.sma_rate_km_day, d.d_ecc,
        abs(d.d_inc_deg), abs(d.d_raan_deg), d.d_mean_motion,
        d.perigee_alt_km, d.dt_days,
    ] for d in deltas], dtype=np.float64)


# --------------------------------------------------------------------------
# Detector 1 — physics rule. The baseline.
# --------------------------------------------------------------------------

def physics_flags(deltas: Sequence[ElementDelta],
                  sma_rise_km: float = DEFAULT_SMA_RISE_KM) -> np.ndarray:
    """Flag element changes that drag cannot produce.

    Returns a boolean array: True where the semi-major axis rose by more than
    ``sma_rise_km``. Deliberately one-sided — a *fall* in ``a`` is exactly what
    drag does and carries no information about manoeuvring.
    """
    return np.array([d.d_sma_km > sma_rise_km for d in deltas], dtype=bool)


def robust_z(values: np.ndarray) -> np.ndarray:
    """Median/MAD z-score. Robust because the anomalies are in the tail."""
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = 1.4826 * mad
    if scale < 1e-12:
        return np.zeros_like(values)
    return (values - med) / scale


# --------------------------------------------------------------------------
# Detector 2 — statistical threshold. One step up from the physics rule.
# --------------------------------------------------------------------------

def statistical_scores(deltas: Sequence[ElementDelta]) -> np.ndarray:
    """Robust z-score of the semi-major-axis rate, per orbital regime.

    Stratified by regime because drag rates differ by orders of magnitude
    between LEO and GEO; a single global threshold would flag most of LEO and
    nothing in GEO.
    """
    rates = np.array([d.sma_rate_km_day for d in deltas])
    regimes = np.array([d.regime for d in deltas])
    scores = np.zeros(len(deltas))
    for r in np.unique(regimes):
        m = regimes == r
        scores[m] = robust_z(rates[m])
    return scores


# --------------------------------------------------------------------------
# Detector 3 — Isolation Forest. Learned, unsupervised, multivariate.
# --------------------------------------------------------------------------

@dataclass
class IsolationDetector:
    """Isolation Forest over multivariate element deltas."""

    contamination: float = 0.02
    seed: int = 20260829
    name: str = "isolation_forest"
    _model: Optional[object] = None

    def fit(self, X: np.ndarray) -> "IsolationDetector":
        from sklearn.ensemble import IsolationForest
        self._model = IsolationForest(
            n_estimators=300, contamination=self.contamination,
            random_state=self.seed, n_jobs=-1,
        ).fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Higher score = more anomalous (sign flipped from sklearn's convention)."""
        if self._model is None:
            raise RuntimeError("detector not fitted")
        return -self._model.score_samples(X)      # type: ignore[union-attr]


# --------------------------------------------------------------------------
# Ranking quality — the only honest metric without ground truth
# --------------------------------------------------------------------------

def ranking_agreement(scores: np.ndarray, flags: np.ndarray,
                      k_values: Sequence[int] = (50, 100, 500, 1000)
                      ) -> dict[str, float]:
    """Precision@k of a continuous score against the physics-derived weak label.

    Measures whether an unsupervised detector surfaces the same events the
    physics rule identifies. Not an accuracy figure against truth.
    """
    order = np.argsort(scores)[::-1]
    base = float(flags.mean())
    out: dict[str, float] = {"base_rate": base}
    for k in k_values:
        if k <= len(order):
            hit = float(flags[order[:k]].mean())
            out[f"precision@{k}"] = hit
            out[f"lift@{k}"] = hit / base if base > 0 else float("nan")
    return out


# ==========================================================================
# Phase 3 / Step 6 - separating data quality from physical anomaly.
#
# Phase 2 left this unresolved and said so. The Isolation Forest surfaced a
# different population than the physics rule, and inspection suggested decaying
# objects and unstable fits rather than manoeuvres - but that was an eyeball
# judgement, not a classification.
#
# The discriminator here is the element set's OWN fitted decay rate (ndot).
# From n^2 a^3 = mu, da/a = -(2/3) dn/n, so each element set predicts how far
# its semi-major axis should move over the interval. Comparing that prediction
# with what actually happened separates "behaved as its own elements said" from
# "did not".
#
# ndot is used rather than the observed mean-motion change because sma_km is
# derived from mean motion - predicting one from the other would be circular.
#
# NO GROUND TRUTH EXISTS. These are heuristic proxy labels, named to say so:
# `possible_manoeuvre`, never `manoeuvre`.
# ==========================================================================

#: Perigee below this is deep in the drag regime, where element fits are
#: unstable and decay dominates every other signal.
DECAY_PERIGEE_KM = 250.0

#: Multiple of the object's own predicted change beyond which the movement is
#: not credible as its stated physics.
FIT_IMPLAUSIBILITY_FACTOR = 10.0


@dataclass(frozen=True, slots=True)
class AnomalyClassification:
    """Heuristic label for one element change, with the evidence behind it."""

    norad_id: int
    label: str
    d_sma_km: float
    expected_drag_km: float
    unexplained_km: float
    perigee_alt_km: float
    dt_days: float
    regime: str

    def line(self) -> str:
        return (f"{self.norad_id:>7} {self.regime:<9} {self.label:<20} "
                f"{self.d_sma_km:>+10.3f} {self.expected_drag_km:>+10.3f} "
                f"{self.unexplained_km:>+10.3f} {self.perigee_alt_km:>9.1f}")


def expected_drag_dsma_km(delta: "ElementDelta") -> float:
    """Semi-major-axis change predicted by the element set's own decay rate.

    sgp4 stores `ndot` as the TLE's first-derivative field (n-dot/2) in
    rad/min^2, so the full derivative is 2*ndot. Returns a negative number for
    a decaying object.
    """
    n_rad_min = delta.mean_motion_rev_day * 2.0 * np.pi / 1440.0
    if n_rad_min <= 0.0 or not np.isfinite(delta.ndot):
        return 0.0
    dn_rad_min = 2.0 * delta.ndot * (delta.dt_days * 1440.0)
    return -(2.0 / 3.0) * delta.sma_km * (dn_rad_min / n_rad_min)


def classify(deltas: Sequence[ElementDelta],
             sma_rise_km: float = DEFAULT_SMA_RISE_KM
             ) -> list["AnomalyClassification"]:
    """Assign each element change a heuristic, evidence-backed label.

    Priority order:
      decay_regime        perigee deep in the atmosphere; decay dominates
      possible_manoeuvre  rose by more than its own decay rate can explain
      implausible_fit     moved far further than its own decay rate allows,
                          in either direction - more likely a bad fit or a
                          catalogue mismatch than physics
      nominal             consistent with its own reported decay
    """
    out: list[AnomalyClassification] = []
    for d in deltas:
        expected = expected_drag_dsma_km(d)
        unexplained = d.d_sma_km - expected

        if d.perigee_alt_km < DECAY_PERIGEE_KM:
            label = "decay_regime"
        elif unexplained > sma_rise_km:
            label = "possible_manoeuvre"
        elif abs(unexplained) > FIT_IMPLAUSIBILITY_FACTOR * max(abs(expected), 1.0):
            label = "implausible_fit"
        else:
            label = "nominal"

        out.append(AnomalyClassification(
            norad_id=d.norad_id, label=label, d_sma_km=d.d_sma_km,
            expected_drag_km=expected, unexplained_km=unexplained,
            perigee_alt_km=d.perigee_alt_km, dt_days=d.dt_days, regime=d.regime))
    return out


def classification_summary(items: Sequence["AnomalyClassification"]) -> dict[str, int]:
    from collections import Counter
    return dict(Counter(i.label for i in items))
