"""Phase 3 tests — calibration, population leakage, robustness, XAI, boundary."""
from __future__ import annotations

import numpy as np
import pytest

from noack.ml import anomaly as an
from noack.ml import calibration as cal
from noack.ml import explain as xai
from noack.ml import models as mdl
from noack.ml import robustness as rb
from noack.ml import splits as sp
from noack.ml.dataset import ResidualDataset
from noack.ml.features import FEATURE_NAMES

SEED = 7


def _ds(n: int = 900, seed: int = SEED) -> ResidualDataset:
    """Synthetic set with real shell structure and heteroscedastic noise."""
    rng = np.random.default_rng(seed)
    n_obj = n // 3
    ids = np.repeat(np.arange(2000, 2000 + n_obj), 3)[:n]
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    X[:, 0] = rng.uniform(-1.5, 0.5, n)                       # log10_dt_days
    X[:, 1] = 10.0 ** X[:, 0]                                  # dt_days
    # Shells: discrete inclination/sma families, as in the real catalogue.
    inc = rng.choice([53.0, 70.0, 97.5, 0.1], n)
    X[:, FEATURE_NAMES.index("inclination_deg")] = inc
    X[:, FEATURE_NAMES.index("sma_km")] = rng.choice([6900.0, 7200.0, 42164.0], n)
    noise = rng.normal(0, 0.15 + 0.25 * (inc > 90), n)         # heteroscedastic
    y = 10.0 ** (0.8 * X[:, 0] + noise)
    base = np.datetime64("2025-01-16T00:00:00", "s")
    return ResidualDataset(
        X=X, y_km=y, norad_ids=ids,
        epoch_t1=base + np.arange(n) * np.timedelta64(3600, "s"),
        regime=np.array(["LEO"] * n), feature_names=FEATURE_NAMES,
        feature_version="t", dataset_version="t",
        n_rejected=0, rejection_reasons={})


def _fitted(ds):
    s = sp.population_split(ds, seed=SEED)
    m = mdl.make_random_forest(SEED).fit(ds.X[s.train], ds.y_log10[s.train])
    return s, m


# ------------------------------------------------------- population splitting
class TestPopulationSplit:
    def test_no_shell_spans_train_and_test(self):
        ds = _ds()
        s = sp.population_split(ds, seed=SEED)
        k = sp.population_key(ds)
        assert set(k[s.train]) & set(k[s.test]) == set()
        assert set(k[s.val]) & set(k[s.test]) == set()

    def test_partition_is_exact(self):
        ds = _ds()
        s = sp.population_split(ds, seed=SEED)
        idx = np.concatenate([s.train, s.val, s.test])
        assert len(idx) == len(ds) == len(np.unique(idx))

    def test_population_key_is_coarser_than_object_id(self):
        """Shells must group multiple objects, or the split tests nothing new."""
        ds = _ds()
        assert len(np.unique(sp.population_key(ds))) < len(np.unique(ds.norad_ids))

    def test_deterministic(self):
        ds = _ds()
        a = sp.population_split(ds, seed=11)
        b = sp.population_split(ds, seed=11)
        assert np.array_equal(a.test, b.test)

    def test_feature_subset_preserves_order_and_rejects_unknown(self):
        ds = _ds()
        cols = sp.feature_subset(ds, ("dt_days", "log10_dt_days"))
        assert list(cols) == [FEATURE_NAMES.index("dt_days"),
                              FEATURE_NAMES.index("log10_dt_days")]
        with pytest.raises(KeyError):
            sp.feature_subset(ds, ("not_a_feature",))


# ------------------------------------------------------------- calibration
class TestCalibration:
    def test_rejects_calibration_overlapping_training(self):
        """The central leakage guard: calibrating on training rows is invalid."""
        ds = _ds()
        s, m = _fitted(ds)
        c = cal.SplitConformal(normalise=False)
        with pytest.raises(ValueError, match="overlaps training"):
            c.fit(ds.X[s.train], ds.y_log10[s.train], m, X_train=ds.X[s.train])

    def test_disjoint_calibration_is_accepted(self):
        ds = _ds()
        s, m = _fitted(ds)
        c = cal.SplitConformal(normalise=False)
        c.fit(ds.X[s.val], ds.y_log10[s.val], m, X_train=ds.X[s.train])
        assert c.n_calibration == len(s.val)

    def test_coverage_is_near_nominal_when_exchangeable(self):
        """Split conformal's guarantee, verified on exchangeable data."""
        ds = _ds(n=2400)
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(ds))
        tr, ca, te = idx[:1200], idx[1200:1800], idx[1800:]
        m = mdl.make_random_forest(SEED).fit(ds.X[tr], ds.y_log10[tr])
        c = cal.SplitConformal(normalise=False).fit(ds.X[ca], ds.y_log10[ca], m)
        for lvl in (0.80, 0.90, 0.95):
            lo, _, hi = c.interval(ds.X[te], m, nominal=lvl)
            emp = cal.coverage(ds.y_log10[te], lo, hi, lvl).empirical
            assert abs(emp - lvl) < 0.05, f"{lvl}: got {emp}"

    def test_higher_nominal_gives_wider_intervals(self):
        ds = _ds()
        s, m = _fitted(ds)
        c = cal.SplitConformal(normalise=False).fit(ds.X[s.val], ds.y_log10[s.val], m)
        widths = []
        for lvl in (0.80, 0.90, 0.95):
            lo, _, hi = c.interval(ds.X[s.test], m, nominal=lvl)
            widths.append(float(np.median(hi - lo)))
        assert widths == sorted(widths)

    def test_normalised_intervals_are_adaptive(self):
        """Constant-width intervals cannot adapt; normalised ones must."""
        ds = _ds(n=1800)
        s, m = _fitted(ds)
        flat = cal.SplitConformal(normalise=False).fit(
            ds.X[s.val], ds.y_log10[s.val], m)
        adapt = cal.SplitConformal(normalise=True)
        adapt.fit_difficulty(ds.X[s.train], ds.y_log10[s.train], m, seed=SEED)
        adapt.fit(ds.X[s.val], ds.y_log10[s.val], m)
        lo_f, _, hi_f = flat.interval(ds.X[s.test], m)
        lo_a, _, hi_a = adapt.interval(ds.X[s.test], m)
        assert np.ptp(hi_f - lo_f) < 1e-9
        assert np.ptp(hi_a - lo_a) > 0.05

    def test_interval_brackets_the_point_estimate(self):
        ds = _ds()
        s, m = _fitted(ds)
        c = cal.SplitConformal(normalise=False).fit(ds.X[s.val], ds.y_log10[s.val], m)
        lo, pt, hi = c.interval(ds.X[s.test], m)
        assert np.all(lo <= pt) and np.all(pt <= hi)

    def test_uncalibrated_use_raises(self):
        ds = _ds()
        _, m = _fitted(ds)
        with pytest.raises(RuntimeError, match="not calibrated"):
            cal.SplitConformal().interval(ds.X[:10], m)

    def test_invalid_nominal_rejected(self):
        ds = _ds()
        s, m = _fitted(ds)
        c = cal.SplitConformal(normalise=False).fit(ds.X[s.val], ds.y_log10[s.val], m)
        for bad in (0.0, 1.0, -0.5, 1.5):
            with pytest.raises(ValueError):
                c.interval(ds.X[s.test], m, nominal=bad)

    def test_conformal_quantile_uses_finite_sample_correction(self):
        """ceil((n+1)(1-alpha))/n, not the plain empirical quantile."""
        scores = np.arange(1.0, 101.0)
        q = cal._rank_quantile(scores, alpha=0.10)
        assert q == 91.0            # ceil(101*0.9) = 91 -> 91st smallest

    def test_tiny_calibration_set_returns_max_score(self):
        assert cal._rank_quantile(np.array([1.0, 2.0, 3.0]), alpha=0.01) == 3.0

    def test_coverage_accounting_is_exhaustive(self):
        y = np.linspace(0, 1, 200)
        r = cal.coverage(y, np.full(200, 0.2), np.full(200, 0.8), 0.90)
        assert r.empirical + r.below + r.above == pytest.approx(1.0)


# -------------------------------------------------------------- robustness
class TestRobustness:
    def test_noise_degrades_and_is_measured(self):
        ds = _ds()
        s, m = _fitted(ds)
        med = np.median(ds.X[s.train], axis=0)
        res = rb.run_matrix(m, ds.X[s.test], ds.y_log10[s.test],
                            FEATURE_NAMES, train_medians=med, seed=SEED)
        assert res[0].condition == "clean baseline"
        assert res[0].degradation == pytest.approx(0.0)
        heavy = [r for r in res if "25%" in r.condition][0]
        assert heavy.degradation > 0.0

    def test_stressors_do_not_mutate_input(self):
        X = np.ones((50, 4))
        rng = np.random.default_rng(0)
        rb.gaussian_noise(X, [0, 1], 0.1, rng)
        rb.drop_feature(X, 2, 9.0)
        rb.scale_feature(X, 3, 5.0)
        assert np.all(X == 1.0)

    def test_drop_feature_replaces_whole_column(self):
        X = np.arange(20.0).reshape(5, 4)
        assert np.all(rb.drop_feature(X, 1, 7.0)[:, 1] == 7.0)

    def test_degradation_sign_convention(self):
        worse = rb.StressResult("x", 0.30, 0.45, 10)
        better = rb.StressResult("y", 0.30, 0.15, 10)
        assert worse.degradation > 0 and better.degradation < 0

    def test_horizon_bands_are_reported(self):
        ds = _ds()
        s, m = _fitted(ds)
        out = rb.horizon_extrapolation(m, ds.X[s.test], ds.y_log10[s.test],
                                       FEATURE_NAMES)
        assert out and all(n > 0 and np.isfinite(v) for _, n, v in out)


# --------------------------------------------------------------------- XAI
class TestExplain:
    def test_partial_dependence_recovers_a_monotone_effect(self):
        """A model trained on y = 2x must show an increasing dependence on x."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(600, 3))
        y = 2.0 * X[:, 0]
        m = mdl.make_random_forest(SEED).fit(X, y)
        pd = xai.partial_dependence(m, X, 0, "x0", seed=SEED)
        assert pd.direction == "increasing"
        assert pd.swing > 1.0

    def test_partial_dependence_flat_on_irrelevant_feature(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(600, 3))
        m = mdl.make_random_forest(SEED).fit(X, 2.0 * X[:, 0])
        assert xai.partial_dependence(m, X, 2, "x2", seed=SEED).swing < 0.5

    def test_local_contributions_rank_the_driving_feature_first(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(600, 3))
        m = mdl.make_random_forest(SEED).fit(X, 3.0 * X[:, 1])
        out = xai.local_contributions(m, X[0], X, ("a", "b", "c"), seed=SEED)
        assert out[0][0] == "b"

    def test_summary_is_generated_and_deduplicated(self):
        """dt_days and log10_dt_days share a phrase; it must appear once."""
        pds = [xai.PartialDependence("log10_dt_days", np.arange(3.0),
                                     np.array([0.0, 1.0, 2.0])),
               xai.PartialDependence("dt_days", np.arange(3.0),
                                     np.array([0.0, 1.0, 2.0]))]
        imps = [("log10_dt_days", 0.2, 0.01), ("dt_days", 0.15, 0.01)]
        text = xai.summarise(imps, pds)
        assert text.count("propagation horizon") == 1

    def test_summary_handles_no_effect(self):
        pds = [xai.PartialDependence("x", np.arange(3.0), np.zeros(3))]
        assert "No feature" in xai.summarise([("x", 0.0, 0.0)], pds)


# ---------------------------------------------- anomaly / data-quality split
class TestAnomalySeparation:
    def _delta(self, **kw):
        base = dict(norad_id=1, epoch_start=None, epoch_end=None, dt_days=1.0,
                    d_sma_km=0.0, d_ecc=0.0, d_inc_deg=0.0, d_raan_deg=0.0,
                    d_mean_motion=0.0, sma_km=7000.0, perigee_alt_km=500.0,
                    regime="LEO", ndot=0.0, mean_motion_rev_day=15.0)
        base.update(kw)
        return an.ElementDelta(**base)

    def test_decay_regime_takes_priority(self):
        d = self._delta(perigee_alt_km=150.0, d_sma_km=+5.0)
        assert an.classify([d])[0].label == "decay_regime"

    def test_unexplained_rise_is_possible_manoeuvre(self):
        d = self._delta(d_sma_km=+5.0)
        c = an.classify([d])[0]
        assert c.label == "possible_manoeuvre"
        assert c.unexplained_km > 0

    def test_decay_matching_own_ndot_is_nominal(self):
        """An object falling exactly as its own ndot predicts is not anomalous."""
        d0 = self._delta(ndot=1e-8)
        expected = an.expected_drag_dsma_km(d0)
        assert expected < 0
        assert an.classify([self._delta(ndot=1e-8, d_sma_km=expected)])[0].label \
            == "nominal"

    def test_expected_decay_uses_ndot_not_observed_change(self):
        """Guards the circularity fix: d_mean_motion must not drive the estimate."""
        a = an.expected_drag_dsma_km(self._delta(ndot=1e-8, d_mean_motion=99.0))
        b = an.expected_drag_dsma_km(self._delta(ndot=1e-8, d_mean_motion=0.0))
        assert a == pytest.approx(b)

    def test_expected_decay_scales_with_interval(self):
        one = an.expected_drag_dsma_km(self._delta(ndot=1e-8, dt_days=1.0))
        two = an.expected_drag_dsma_km(self._delta(ndot=1e-8, dt_days=2.0))
        assert two == pytest.approx(2.0 * one)

    def test_zero_mean_motion_is_safe(self):
        assert an.expected_drag_dsma_km(self._delta(mean_motion_rev_day=0.0)) == 0.0

    def test_summary_counts_everything(self):
        ds = [self._delta(d_sma_km=+5.0), self._delta(perigee_alt_km=100.0),
              self._delta()]
        assert sum(an.classification_summary(an.classify(ds)).values()) == 3


# ------------------------------------------------------- boundary preserved
class TestPhase3Boundary:
    def test_new_modules_are_physics_free(self):
        """Phase 2's boundary must still hold for everything added in Phase 3."""
        import importlib
        import inspect
        for name in ("calibration", "explain", "robustness"):
            src = inspect.getsource(importlib.import_module(f"noack.ml.{name}"))
            assert "sgp4" not in src, name
            assert "noack.orbital" not in src, name
            assert "Sgp4Propagator" not in src, name

    def test_conformal_accepts_any_point_predictor(self):
        """Calibration must not be coupled to a specific model class."""
        class Dummy:
            def predict(self, X):
                return np.zeros(X.shape[0])
        X = np.zeros((100, 3))
        y = np.random.default_rng(0).normal(0, 1, 100)
        c = cal.SplitConformal(normalise=False).fit(X, y, Dummy())
        lo, _, hi = c.interval(X, Dummy(), nominal=0.90)
        assert np.all(hi > lo)
