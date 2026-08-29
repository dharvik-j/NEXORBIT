"""Phase 2 tests — data integrity, leakage, model contracts, physics boundary.

The brief (§23) requires tests for feature generation, split integrity, leakage,
model contracts, metric correctness, reproducibility, and the physics boundary.
The last is the most important: Phase 1 found SDARC's defects survived because
nothing structurally prevented them.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from noack.data.tle import TleRecord
from noack.ml import anomaly as an
from noack.ml import evaluation as ev
from noack.ml import maneuver as mv
from noack.ml import models as mdl
from noack.ml import splits as sp
from noack.ml.dataset import ResidualDataset, build
from noack.ml.features import (FEATURE_NAMES, ElementSet, build_features,
                               elements_from_satrec, orbital_regime)

# Two genuine ISS element sets roughly a day apart, used as a realistic fixture.
ISS_1 = ("1 25544U 98067A   25016.48874016  .00021884  00000-0  38934-3 0  9995",
         "2 25544  51.6392 165.1580 0003417 121.0503 336.6491 15.50298482492896")
ISS_2 = ("1 25544U 98067A   25017.48874016  .00021884  00000-0  38934-3 0  9995",
         "2 25544  51.6390 160.1200 0003400 125.0000 332.0000 15.50310000493051")


def _rec(norad: int, lines: tuple[str, str], epoch: datetime) -> TleRecord:
    return TleRecord(norad_id=norad, line1=lines[0], line2=lines[1], epoch=epoch,
                     classification="U", intl_designator="98067A", checksum_ok=True)


def _synthetic_dataset(n: int = 400, seed: int = 7) -> ResidualDataset:
    """A dataset with known structure, for testing splits and metrics."""
    rng = np.random.default_rng(seed)
    n_obj = n // 4
    ids = np.repeat(np.arange(1000, 1000 + n_obj), 4)[:n]
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    X[:, 0] = rng.uniform(-1.5, 0.5, n)                 # log10_dt_days
    X[:, 1] = 10.0 ** X[:, 0]                            # dt_days
    y = 10.0 ** (0.8 * X[:, 0] + rng.normal(0, 0.2, n))
    base = np.datetime64("2025-01-16T00:00:00", "s")
    epochs = base + (np.arange(n) * np.timedelta64(3600, "s"))
    return ResidualDataset(
        X=X, y_km=y, norad_ids=ids, epoch_t1=epochs,
        regime=np.array(["LEO"] * n), feature_names=FEATURE_NAMES,
        feature_version="test", dataset_version="test",
        n_rejected=0, rejection_reasons={},
    )


# ---------------------------------------------------------------- features
class TestFeatures:
    def test_feature_vector_matches_declared_names(self):
        el = ElementSet(7000.0, 0.001, 51.6, 100.0, 90.0, 15.5, 1e-4, 1e-9, 100, 999)
        v = build_features(el, dt_days=1.0, checksum_ok=True)
        assert v.shape == (len(FEATURE_NAMES),)
        assert np.all(np.isfinite(v))

    def test_rejects_nonpositive_interval(self):
        el = ElementSet(7000.0, 0.001, 51.6, 100.0, 90.0, 15.5, 1e-4, 1e-9, 100, 999)
        for bad in (0.0, -1.0):
            with pytest.raises(ValueError):
                build_features(el, dt_days=bad, checksum_ok=True)

    def test_semi_major_axis_from_real_tle_is_physical(self):
        from sgp4.api import Satrec
        el = elements_from_satrec(Satrec.twoline2rv(*ISS_1))
        # ISS orbits near 420 km altitude.
        assert 6700.0 < el.sma_km < 6850.0
        assert 300.0 < el.perigee_alt_km < 480.0
        assert 51.0 < el.inclination_deg < 52.0

    def test_apogee_never_below_perigee(self):
        el = ElementSet(7000.0, 0.02, 51.6, 0.0, 0.0, 15.0, 1e-4, 0.0, 1, 1)
        assert el.apogee_alt_km > el.perigee_alt_km

    @pytest.mark.parametrize("peri,apo,expect", [
        (400.0, 420.0, "LEO"), (35_780.0, 35_800.0, "GEO"),
        (300.0, 35_900.0, "GTO/HEO"), (20_000.0, 20_100.0, "MEO"),
    ])
    def test_regime_classification(self, peri, apo, expect):
        assert orbital_regime(peri, apo) == expect


# ----------------------------------------------------------------- dataset
class TestDataset:
    def test_builds_from_two_element_sets(self):
        t0 = datetime(2025, 1, 16, 11, 43, 47, tzinfo=timezone.utc)
        recs = [_rec(25544, ISS_1, t0), _rec(25544, ISS_2, t0 + timedelta(days=1))]
        ds = build(recs)
        assert len(ds) == 1
        assert ds.y_km[0] > 0.0
        assert ds.norad_ids[0] == 25544

    def test_single_record_object_yields_no_sample(self):
        t0 = datetime(2025, 1, 16, tzinfo=timezone.utc)
        with pytest.raises(ValueError, match="no usable TLE pairs"):
            build([_rec(25544, ISS_1, t0)])

    def test_interval_bounds_are_enforced(self):
        t0 = datetime(2025, 1, 16, 11, 43, 47, tzinfo=timezone.utc)
        recs = [_rec(25544, ISS_1, t0), _rec(25544, ISS_2, t0 + timedelta(days=1))]
        with pytest.raises(ValueError):
            build(recs, max_interval_days=0.5)

    def test_log_target_inverts_cleanly(self):
        ds = _synthetic_dataset()
        assert np.allclose(10.0 ** ds.y_log10, ds.y_km, rtol=1e-9)


# ------------------------------------------------------------------ splits
class TestSplits:
    def test_grouped_split_shares_no_object(self):
        ds = _synthetic_dataset()
        s = sp.grouped_split(ds, seed=1)
        assert set(ds.norad_ids[s.train]) & set(ds.norad_ids[s.test]) == set()
        assert set(ds.norad_ids[s.val]) & set(ds.norad_ids[s.test]) == set()

    def test_partition_is_exact(self):
        ds = _synthetic_dataset()
        for s in (sp.grouped_split(ds, seed=1), sp.temporal_split(ds)):
            idx = np.concatenate([s.train, s.val, s.test])
            assert len(idx) == len(ds)
            assert len(np.unique(idx)) == len(ds)

    def test_temporal_split_is_chronological(self):
        ds = _synthetic_dataset()
        s = sp.temporal_split(ds)
        assert ds.epoch_t1[s.test].min() >= ds.epoch_t1[s.train].max()

    def test_grouped_split_is_deterministic(self):
        ds = _synthetic_dataset()
        a, b = sp.grouped_split(ds, seed=42), sp.grouped_split(ds, seed=42)
        assert np.array_equal(a.test, b.test)

    def test_leakage_check_catches_injected_target(self):
        """A feature that encodes the target must be caught."""
        ds = _synthetic_dataset()
        X = ds.X.copy()
        X[:, 5] = ds.y_log10                     # deliberate leak
        leaked = ResidualDataset(
            X=X, y_km=ds.y_km, norad_ids=ds.norad_ids, epoch_t1=ds.epoch_t1,
            regime=ds.regime, feature_names=ds.feature_names,
            feature_version="t", dataset_version="t",
            n_rejected=0, rejection_reasons={})
        rep = sp.check_leakage(leaked, sp.grouped_split(leaked, seed=1))
        assert rep["features_above_0.95"], "leak was not detected"

    def test_clean_dataset_reports_no_leak(self):
        ds = _synthetic_dataset()
        rep = sp.check_leakage(ds, sp.grouped_split(ds, seed=1))
        assert rep["features_above_0.95"] == []
        assert rep["index_overlap"] == 0
        assert rep["objects_shared_train_test"] == 0


# ------------------------------------------------------------------ models
class TestModels:
    def test_constant_baseline_predicts_training_median(self):
        X = np.zeros((10, 3))
        y = np.array([1.0, 2.0, 3.0, 4.0, 100.0, 1, 2, 3, 4, 5], dtype=float)
        m = mdl.ConstantBaseline().fit(X, y)
        assert m.predict(X)[0] == pytest.approx(float(np.median(y)))

    def test_physical_baseline_recovers_a_known_power_law(self):
        """Synthesise residual = 2 * dt**1.5 and check the exponent comes back."""
        dt = np.logspace(-2, 0.5, 300)
        X = np.zeros((300, 3))
        X[:, 0] = np.log10(dt)
        y = np.log10(2.0 * dt ** 1.5)
        m = mdl.PhysicalBaseline().fit(X, y)
        assert m.exponent == pytest.approx(1.5, abs=1e-6)

    def test_prediction_shapes_and_reproducibility(self):
        """Repeated inference must agree to floating-point tolerance.

        Bit-exactness is NOT asserted for the ensembles. RandomForest with
        ``n_jobs=-1`` aggregates trees across threads, so the summation order
        varies between calls and predictions differ by ~1 ULP (measured:
        3.3e-16). That is reproducibility at the level that matters for a
        benchmark, and the tolerance is stated rather than assumed. See
        ``test_single_threaded_forest_is_bit_exact`` for the strict guarantee.
        """
        ds = _synthetic_dataset()
        s = sp.grouped_split(ds, seed=3)
        Xtr, ytr, Xte = ds.X[s.train], ds.y_log10[s.train], ds.X[s.test]
        for name, model in mdl.build_registry(seed=11).items():
            model.fit(Xtr, ytr)
            p1 = model.predict(Xte)
            assert p1.shape == (len(s.test),), name
            assert np.all(np.isfinite(p1)), name
            assert np.allclose(p1, model.predict(Xte), rtol=0, atol=1e-12), name

    def test_single_threaded_forest_is_bit_exact(self):
        """The escape hatch when bit-exact reproduction is required."""
        from sklearn.ensemble import RandomForestRegressor
        ds = _synthetic_dataset()
        s = sp.grouped_split(ds, seed=3)
        Xtr, ytr, Xte = ds.X[s.train], ds.y_log10[s.train], ds.X[s.test]
        m = RandomForestRegressor(n_estimators=50, random_state=11, n_jobs=1)
        m.fit(Xtr, ytr)
        assert np.array_equal(m.predict(Xte), m.predict(Xte))

    def test_same_seed_reproduces_result(self):
        ds = _synthetic_dataset()
        s = sp.grouped_split(ds, seed=3)
        Xtr, ytr, Xte = ds.X[s.train], ds.y_log10[s.train], ds.X[s.test]
        a = mdl.make_gradient_boost(seed=5).fit(Xtr, ytr).predict(Xte)
        b = mdl.make_gradient_boost(seed=5).fit(Xtr, ytr).predict(Xte)
        assert np.allclose(a, b, atol=1e-12)

    def test_quantile_interval_is_ordered(self):
        ds = _synthetic_dataset(n=600)
        s = sp.grouped_split(ds, seed=3)
        q = mdl.QuantileEnsemble(seed=5).fit(ds.X[s.train], ds.y_log10[s.train])
        lo, md, hi = q.predict_interval(ds.X[s.test])
        assert np.all(lo <= md) and np.all(md <= hi)

    def test_learned_model_beats_constant_on_learnable_signal(self):
        ds = _synthetic_dataset(n=800)
        s = sp.grouped_split(ds, seed=3)
        Xtr, ytr = ds.X[s.train], ds.y_log10[s.train]
        Xte, yte = ds.X[s.test], ds.y_log10[s.test]
        const = ev.evaluate(yte, mdl.ConstantBaseline().fit(Xtr, ytr).predict(Xte))
        gbm = ev.evaluate(yte, mdl.make_gradient_boost(seed=5).fit(Xtr, ytr).predict(Xte))
        assert gbm.mae_log < const.mae_log


# ----------------------------------------------------------------- metrics
class TestMetrics:
    def test_perfect_prediction(self):
        y = np.array([0.0, 1.0, 2.0])
        m = ev.evaluate(y, y.copy())
        assert m.mae_log == pytest.approx(0.0)
        assert m.r2_log == pytest.approx(1.0)
        assert m.factor_error_median == pytest.approx(1.0)

    def test_factor_error_reads_as_a_ratio(self):
        """A uniform 1-dex error must report as a factor of 10."""
        y = np.zeros(50)
        m = ev.evaluate(y, y + 1.0)
        assert m.factor_error_median == pytest.approx(10.0)

    def test_interval_coverage_is_exact_when_constructed(self):
        y = np.linspace(0, 1, 100)
        lo = np.full(100, 0.1)
        hi = np.full(100, 0.9)
        im = ev.evaluate_interval(y, lo, hi, nominal=0.90)
        assert im.empirical_coverage == pytest.approx(0.81, abs=0.02)
        assert im.below + im.above + im.empirical_coverage == pytest.approx(1.0)

    def test_spearman_detects_monotone_relationship(self):
        y = np.arange(50, dtype=float)
        assert ev.evaluate(y, y * 3.0 + 1.0).spearman == pytest.approx(1.0)


# --------------------------------------------------------- anomaly (track B)
class TestAnomaly:
    def test_physics_rule_is_one_sided(self):
        """Drag lowers a; only a RISE may be flagged."""
        base = dict(norad_id=1, epoch_start=None, epoch_end=None, dt_days=1.0,
                    d_ecc=0.0, d_inc_deg=0.0, d_raan_deg=0.0, d_mean_motion=0.0,
                    sma_km=7000.0, perigee_alt_km=500.0, regime="LEO")
        rise = an.ElementDelta(d_sma_km=+5.0, **base)
        fall = an.ElementDelta(d_sma_km=-5.0, **base)
        flags = an.physics_flags([rise, fall])
        assert flags[0] and not flags[1]

    def test_angle_difference_wraps(self):
        assert an._angle_diff(1.0, 359.0) == pytest.approx(2.0)
        assert an._angle_diff(359.0, 1.0) == pytest.approx(-2.0)

    def test_robust_z_is_outlier_resistant(self):
        """One extreme value must not inflate the scale and hide itself.

        The bulk carries realistic spread: a degenerate all-identical bulk gives
        MAD = 0, which correctly trips the zero-scale guard rather than
        exercising the statistic.
        """
        rng = np.random.default_rng(0)
        v = np.concatenate([rng.normal(0.0, 1.0, 200), np.array([1000.0])])
        z = an.robust_z(v)
        assert abs(z[0]) < 5.0
        assert z[-1] > 100.0

    def test_robust_z_survives_a_single_extreme_value(self):
        """A mean/std z-score would score the outlier at ~14; MAD keeps it huge."""
        v = np.concatenate([np.arange(100, dtype=float), np.array([1e6])])
        assert an.robust_z(v)[-1] > 1e3

    def test_robust_z_handles_zero_spread(self):
        assert np.all(an.robust_z(np.ones(20)) == 0.0)

    def test_ranking_agreement_reports_lift(self):
        scores = np.arange(100, dtype=float)
        flags = np.zeros(100, bool)
        flags[-10:] = True                        # highest scores are the hits
        out = an.ranking_agreement(scores, flags, k_values=(10,))
        assert out["precision@10"] == pytest.approx(1.0)
        assert out["lift@10"] == pytest.approx(10.0)


# -------------------------------------------------------- maneuver (track D)
class TestManeuver:
    def test_hohmann_matches_published_leo_to_geo(self):
        r = mv.hohmann(6678.0, 42164.0)
        assert r.delta_v_m_s == pytest.approx(3935.0, abs=60.0)
        assert r.transfer_time_s / 3600.0 == pytest.approx(5.25, abs=0.1)

    def test_hohmann_is_symmetric_in_magnitude(self):
        up = mv.hohmann(7000.0, 42164.0)
        down = mv.hohmann(42164.0, 7000.0)
        assert up.delta_v_km_s == pytest.approx(down.delta_v_km_s, rel=1e-12)

    def test_bielliptic_wins_only_at_high_ratio(self):
        r1 = 7000.0
        assert mv.hohmann(r1, r1 * 5).delta_v_km_s < mv.bielliptic(r1, r1 * 5, r1 * 40).delta_v_km_s
        assert mv.bielliptic(r1, r1 * 20, r1 * 160).delta_v_km_s < mv.hohmann(r1, r1 * 20).delta_v_km_s

    def test_plane_change_cost_grows_with_angle(self):
        r = mv.R_EARTH_KM + 500.0
        costs = [mv.plane_change(r, d).delta_v_m_s for d in (1, 5, 10, 30)]
        assert costs == sorted(costs)

    def test_circular_speed_matches_known_leo_value(self):
        assert mv.circular_speed(mv.R_EARTH_KM + 400.0) == pytest.approx(7.67, abs=0.02)

    def test_period_matches_geostationary_day(self):
        p = mv.orbital_period(42164.0)
        assert p == pytest.approx(86164.0, abs=120.0)

    def test_propellant_fraction_follows_rocket_equation(self):
        r = mv.ManeuverResult("t", 1.0, 0.0, (1.0,), "test")   # 1 km/s
        expected = 1.0 - math.exp(-1000.0 / (300.0 * mv.G0_M_S2))
        assert r.propellant_fraction(300.0) == pytest.approx(expected)

    def test_avoidance_delta_v_falls_with_lead_time(self):
        r = mv.R_EARTH_KM + 500.0
        short = mv.collision_avoidance_radial(1.0, r, 3600.0)
        long = mv.collision_avoidance_radial(1.0, r, 86400.0)
        assert long.delta_v_km_s < short.delta_v_km_s

    def test_invalid_inputs_rejected(self):
        with pytest.raises(ValueError):
            mv.hohmann(-1.0, 42164.0)
        with pytest.raises(ValueError):
            mv.bielliptic(7000.0, 42164.0, 1000.0)
        with pytest.raises(ValueError):
            mv.collision_avoidance_radial(1.0, 7000.0, 0.0)


# --------------------------------------------------- the physics boundary
class TestPhysicsBoundary:
    """Brief §3, §23: ML must not become, or silently invoke, the orbital engine.

    The brief's own pipeline places a stage between the two:

        ORBITAL PHYSICS -> CANONICAL STATE -> DERIVED FEATURES -> ML MODEL

    So the boundary is not "no ML file may touch physics" — the derived-features
    stage necessarily does. The rule that must hold is that the LEARNING layer
    (models, evaluation, splits) never reaches back to the orbital engine, and
    sees nothing but plain arrays.

        construction layer : dataset.py, features.py, anomaly.build_deltas
                             -> consumes element sets. Physics-aware by design.
        learning layer     : models.py, evaluation.py, splits.py
                             -> arrays only. Must stay physics-free.
    """

    LEARNING_LAYER = ("models", "evaluation", "splits")

    def test_learning_layer_is_physics_free(self):
        import importlib
        import inspect
        for name in self.LEARNING_LAYER:
            src = inspect.getsource(importlib.import_module(f"noack.ml.{name}"))
            assert "sgp4" not in src, f"{name} references sgp4"
            assert "Sgp4Propagator" not in src, f"{name} touches the propagator"
            assert "noack.orbital" not in src, f"{name} imports the orbital layer"

    def test_detector_inference_surface_is_arrays_only(self):
        """The learned detector must not accept orbital objects."""
        import inspect
        sig = inspect.signature(an.IsolationDetector.score)
        assert set(sig.parameters) == {"self", "X"}
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, len(an.FEATURE_NAMES)))
        out = an.IsolationDetector(seed=1).fit(X).score(X)
        assert isinstance(out, np.ndarray) and out.shape == (200,)

    def test_models_receive_arrays_not_orbital_objects(self):
        """A model's fit/predict surface must be plain arrays."""
        ds = _synthetic_dataset(n=200)
        s = sp.grouped_split(ds, seed=1)
        m = mdl.make_random_forest(seed=1).fit(ds.X[s.train], ds.y_log10[s.train])
        out = m.predict(ds.X[s.test])
        assert isinstance(out, np.ndarray)

    def test_feature_builder_cannot_see_the_target(self):
        """build_features takes one element set and a scalar — no later epoch."""
        import inspect
        params = set(inspect.signature(build_features).parameters)
        assert params == {"elements", "dt_days", "checksum_ok"}
