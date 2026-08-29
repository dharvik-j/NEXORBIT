"""Train/validation/test splitting with explicit leakage control.

WHY THIS MODULE EXISTS  (brief §8, §10)
    A random row-wise split of this dataset would be badly optimistic. Objects
    contribute up to five consecutive pairs, and successive pairs of the same
    object share an orbital regime, a drag coefficient, and often near-identical
    elements. A random split places near-duplicate rows on both sides and the
    model scores well by recognising the object, not by learning error growth.

    Phase 1 measured the underlying condition: 59,557 records for 24,907
    objects. The duplication that broke SDARC's screening would break a naive
    ML split for the same reason.

TWO SPLITS ARE PROVIDED, AND BOTH ARE REPORTED
    grouped   — no object appears in more than one fold. Answers the question
                that matters operationally: how well does this generalise to an
                object never seen before?
    temporal  — train on earlier epochs, test on later ones. Answers whether
                performance depends on when the data was collected.

    Agreement between the two is evidence the result is real. Disagreement is
    itself a finding and is reported rather than hidden.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .dataset import ResidualDataset


@dataclass(frozen=True, slots=True)
class Split:
    """Index arrays for one train/validation/test partition."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    kind: str
    seed: Optional[int]

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def describe(self) -> str:
        s = self.sizes()
        total = sum(s.values())
        return (f"Split[{self.kind}] train={s['train']:,} ({s['train']/total:.0%}) "
                f"val={s['val']:,} ({s['val']/total:.0%}) "
                f"test={s['test']:,} ({s['test']/total:.0%})")


def grouped_split(ds: ResidualDataset, *, seed: int = 20260829,
                  val_frac: float = 0.15, test_frac: float = 0.20) -> Split:
    """Partition by NORAD id so no object spans folds."""
    rng = np.random.default_rng(seed)
    objects = np.unique(ds.norad_ids)
    rng.shuffle(objects)

    n = len(objects)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    test_obj = set(objects[:n_test].tolist())
    val_obj = set(objects[n_test:n_test + n_val].tolist())

    in_test = np.fromiter((i in test_obj for i in ds.norad_ids), bool, len(ds))
    in_val = np.fromiter((i in val_obj for i in ds.norad_ids), bool, len(ds))
    return Split(
        train=np.flatnonzero(~in_test & ~in_val),
        val=np.flatnonzero(in_val),
        test=np.flatnonzero(in_test),
        kind="grouped_by_object", seed=seed,
    )


def temporal_split(ds: ResidualDataset, *, val_frac: float = 0.15,
                   test_frac: float = 0.20) -> Split:
    """Chronological partition on the later epoch of each pair.

    Note this deliberately does NOT also enforce object grouping: an object
    observed across the boundary appears on both sides. That is the honest
    representation of a deployed system, which re-forecasts objects it has
    already seen. The grouped split covers the stricter question.
    """
    order = np.argsort(ds.epoch_t1, kind="stable")
    n = len(order)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    n_train = n - n_val - n_test
    return Split(
        train=order[:n_train],
        val=order[n_train:n_train + n_val],
        test=order[n_train + n_val:],
        kind="temporal", seed=None,
    )


# --------------------------------------------------------------------------
# Leakage checks. These run as assertions in tests and as a report in
# experiments, so a broken split fails loudly rather than quietly scoring well.
# --------------------------------------------------------------------------

def check_leakage(ds: ResidualDataset, split: Split) -> dict[str, object]:
    """Run every applicable leakage test and return a structured report."""
    tr, va, te = split.train, split.val, split.test
    report: dict[str, object] = {"kind": split.kind}

    # 1. Index disjointness — the partition must be a true partition.
    report["index_overlap"] = (
        len(np.intersect1d(tr, va)) + len(np.intersect1d(tr, te))
        + len(np.intersect1d(va, te))
    )
    report["covers_all_rows"] = (len(tr) + len(va) + len(te) == len(ds))

    # 2. Object leakage — only meaningful for the grouped split.
    obj_tr, obj_te = set(ds.norad_ids[tr].tolist()), set(ds.norad_ids[te].tolist())
    report["objects_shared_train_test"] = len(obj_tr & obj_te)

    # 3. Duplicate-row leakage: identical feature vectors across folds.
    def _hash(rows: np.ndarray) -> set[bytes]:
        return {np.ascontiguousarray(r).tobytes() for r in rows}
    report["duplicate_rows_train_test"] = len(_hash(ds.X[tr]) & _hash(ds.X[te]))

    # 4. Target leakage: no feature may be a near-deterministic function of the
    #    target. A |r| above ~0.95 against log-residual would mean the label is
    #    effectively already present as an input.
    y = ds.y_log10
    corrs = {}
    for j, name in enumerate(ds.feature_names):
        col = ds.X[:, j]
        if np.std(col) < 1e-12:
            corrs[name] = 0.0
            continue
        corrs[name] = float(abs(np.corrcoef(col, y)[0, 1]))
    worst = max(corrs.items(), key=lambda kv: kv[1])
    report["max_abs_feature_target_corr"] = worst
    report["features_above_0.95"] = [k for k, v in corrs.items() if v > 0.95]

    # 5. Temporal leakage — only meaningful for the temporal split.
    if len(tr) and len(te):
        report["train_epoch_max"] = str(ds.epoch_t1[tr].max())
        report["test_epoch_min"] = str(ds.epoch_t1[te].min())
        report["test_starts_after_train_ends"] = bool(
            ds.epoch_t1[te].min() >= ds.epoch_t1[tr].max())

    return report


def format_leakage_report(rep: dict[str, object]) -> str:
    name, corr = rep["max_abs_feature_target_corr"]        # type: ignore[misc]
    lines = [
        f"  split kind                      : {rep['kind']}",
        f"  index overlap between folds     : {rep['index_overlap']}  (must be 0)",
        f"  partition covers all rows       : {rep['covers_all_rows']}",
        f"  objects shared train/test       : {rep['objects_shared_train_test']}",
        f"  duplicate feature rows tr/te    : {rep['duplicate_rows_train_test']}",
        f"  strongest feature-target |r|    : {corr:.3f}  ({name})",
        f"  features with |r| > 0.95        : {rep['features_above_0.95'] or 'none'}",
    ]
    if "test_starts_after_train_ends" in rep:
        lines.append(f"  test epochs follow train epochs : "
                     f"{rep['test_starts_after_train_ends']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Phase 3 — population-level splitting.
#
# Phase 2 measured inclination as the 2nd most important feature and flagged
# (L-5, HYPOTHESIS) that it may be proxying population identity rather than
# physics: large shared-inclination families (sun-synchronous, Starlink shells)
# share deployment history, operator, and element-set quality.
#
# Splitting by OBJECT does not test that. Two Starlink satellites in the same
# shell are different objects, so one can train the model and the other can
# score it. Splitting by SHELL is the test: if performance survives when whole
# populations are held out, the model learned error-growth physics. If it
# collapses, it learned which family the object belongs to.
# --------------------------------------------------------------------------

def population_key(ds: ResidualDataset, *, inc_bin_deg: float = 1.0,
                   sma_bin_km: float = 50.0) -> np.ndarray:
    """Assign each row an orbital-shell id from (inclination, semi-major axis).

    Bin widths are deliberately coarse: a shell is a design choice by an
    operator, not a precise orbit, and neighbouring satellites in one
    constellation drift by more than a few km.
    """
    inc = ds.X[:, ds.feature_names.index("inclination_deg")]
    sma = ds.X[:, ds.feature_names.index("sma_km")]
    return (np.round(inc / inc_bin_deg).astype(np.int64) * 1_000_000
            + np.round(sma / sma_bin_km).astype(np.int64))


def population_split(ds: ResidualDataset, *, seed: int = 20260829,
                     val_frac: float = 0.15, test_frac: float = 0.20,
                     inc_bin_deg: float = 1.0,
                     sma_bin_km: float = 50.0) -> Split:
    """Partition by orbital shell so no population spans folds."""
    keys = population_key(ds, inc_bin_deg=inc_bin_deg, sma_bin_km=sma_bin_km)
    rng = np.random.default_rng(seed)
    shells = np.unique(keys)
    rng.shuffle(shells)

    n = len(shells)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    test_s = set(shells[:n_test].tolist())
    val_s = set(shells[n_test:n_test + n_val].tolist())

    in_test = np.fromiter((k in test_s for k in keys), bool, len(ds))
    in_val = np.fromiter((k in val_s for k in keys), bool, len(ds))
    return Split(
        train=np.flatnonzero(~in_test & ~in_val),
        val=np.flatnonzero(in_val),
        test=np.flatnonzero(in_test),
        kind="grouped_by_population", seed=seed,
    )


def feature_subset(ds: ResidualDataset, names: Sequence[str]) -> np.ndarray:
    """Column indices for a named feature subset, preserving declared order."""
    missing = [n for n in names if n not in ds.feature_names]
    if missing:
        raise KeyError(f"unknown features: {missing}")
    return np.array([ds.feature_names.index(n) for n in names], dtype=int)
