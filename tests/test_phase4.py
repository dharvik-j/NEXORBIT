"""Phase 4 tests — ingestion, regimes, screening, TCA, events, scenarios.

Includes synthetic orbital scenarios whose answers are known analytically, so
the conjunction machinery is checked against geometry rather than against
itself. No test requires network access.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sgp4.api import Satrec

from noack.conjunction import screening as scr
from noack.conjunction import tca as T
from noack.conjunction.events import ConjunctionEvent, ObjectRef, make_event_id
from noack.data import catalog as C
from noack.data.providers import CelesTrakProvider, LocalTleProvider, ProviderError
from noack.orbital import regimes as rg
from noack.simulation import scenarios as sc
from noack.threat import ranking as tr

UTC = timezone.utc
MU = 398600.4418

ISS_OMM = {
    "OBJECT_NAME": "ISS (ZARYA)", "OBJECT_ID": "1998-067A",
    "EPOCH": "2026-08-29T06:32:35.736576", "MEAN_MOTION": 15.48926826,
    "ECCENTRICITY": 0.0005039, "INCLINATION": 51.6317,
    "RA_OF_ASC_NODE": 298.3548, "ARG_OF_PERICENTER": 86.9077,
    "MEAN_ANOMALY": 273.2487, "BSTAR": 0.00013475, "MEAN_MOTION_DOT": 6.962e-05,
    "MEAN_MOTION_DDOT": 0.0, "NORAD_CAT_ID": 25544, "ELEMENT_SET_NO": 999,
    "REV_AT_EPOCH": 58308, "CLASSIFICATION_TYPE": "U", "EPHEMERIS_TYPE": 0,
}


def _prov(**kw) -> C.Provenance:
    base = dict(source="test", source_url="test://", source_timestamp=None,
                ingestion_timestamp=datetime(2026, 8, 29, tzinfo=UTC),
                data_format="OMM/JSON", from_cache=True)
    base.update(kw)
    return C.Provenance(**base)


# ------------------------------------------------------------- ingestion
class TestIngestion:
    def test_omm_converts_to_a_valid_69_char_tle(self):
        l1, l2 = C.omm_to_tle(ISS_OMM)
        assert len(l1) == 69 and len(l2) == 69
        assert l1.startswith("1 25544") and l2.startswith("2 25544")

    def test_converted_tle_propagates_to_the_right_orbit(self):
        """Round-trip must reproduce ISS altitude and speed."""
        from noack.orbital.timescales import julian_date, parse_tle_epoch
        l1, l2 = C.omm_to_tle(ISS_OMM)
        sat = Satrec.twoline2rv(l1, l2)
        jd, fr = julian_date(parse_tle_epoch(l1))
        e, r, v = sat.sgp4(jd, fr)
        assert e == 0
        alt = np.linalg.norm(r) - 6378.137
        assert 390.0 < alt < 460.0
        assert 7.5 < np.linalg.norm(v) < 7.8

    def test_international_designator_drops_the_century(self):
        l1, _ = C.omm_to_tle(ISS_OMM)
        assert l1[9:17].strip().startswith("98067")

    def test_checksums_are_valid(self):
        from noack.data.tle import tle_checksum
        l1, l2 = C.omm_to_tle(ISS_OMM)
        assert int(l1[68]) == tle_checksum(l1)
        assert int(l2[68]) == tle_checksum(l2)

    def test_malformed_omm_is_rejected_not_crashed(self):
        rep = C.CatalogReport()
        bad = [{"NORAD_CAT_ID": "not-a-number"}, {}, {"NORAD_CAT_ID": 1}]
        out = C.from_omm(bad, _prov(), {}, rep)
        assert out == []
        assert rep.rejected == 3
        assert "omm_conversion_failed" in rep.reasons

    def test_missing_satcat_is_recorded_not_invented(self):
        rep = C.CatalogReport()
        objs = C.from_omm([ISS_OMM], _prov(), {}, rep)
        assert objs[0].object_type is C.ObjectType.UNKNOWN
        assert objs[0].ops_status is C.OpsStatus.UNKNOWN
        assert objs[0].owner is None
        assert rep.satcat_missing == 1

    def test_satcat_join_supplies_type_and_status(self):
        satcat = {25544: {"NORAD_CAT_ID": "25544", "OBJECT_TYPE": "PAY",
                          "OPS_STATUS_CODE": "+", "OWNER": "ISS", "RCS": "399.05"}}
        objs = C.from_omm([ISS_OMM], _prov(), satcat, C.CatalogReport())
        assert objs[0].object_type is C.ObjectType.PAYLOAD
        assert objs[0].ops_status is C.OpsStatus.OPERATIONAL
        assert objs[0].is_active and not objs[0].is_debris
        assert objs[0].rcs_m2 == pytest.approx(399.05)

    @pytest.mark.parametrize("code,expected", [
        ("PAY", C.ObjectType.PAYLOAD), ("R/B", C.ObjectType.ROCKET_BODY),
        ("DEB", C.ObjectType.DEBRIS), ("", C.ObjectType.UNKNOWN),
        ("nonsense", C.ObjectType.UNKNOWN)])
    def test_object_type_mapping(self, code, expected):
        assert C.ObjectType.from_satcat(code) is expected

    def test_deduplication_keeps_the_newest_epoch(self):
        old = dict(ISS_OMM, EPOCH="2026-08-20T00:00:00")
        new = dict(ISS_OMM, EPOCH="2026-08-28T00:00:00")
        rep = C.CatalogReport()
        objs = C.from_omm([old, new], _prov(), {}, rep)
        kept = C.deduplicate(objs, rep)
        assert len(kept) == 1
        assert kept[0].epoch.day == 28
        assert rep.reasons["duplicate_object"] == 1


# ------------------------------------------------------------- freshness
class TestFreshness:
    @pytest.mark.parametrize("age,expected", [
        (0.0, C.Freshness.FRESH), (2.9, C.Freshness.FRESH),
        (3.1, C.Freshness.AGING), (6.9, C.Freshness.AGING),
        (7.1, C.Freshness.STALE), (29.0, C.Freshness.STALE),
        (31.0, C.Freshness.INVALID), (float("nan"), C.Freshness.INVALID)])
    def test_bands(self, age, expected):
        assert C.classify_freshness(age) is expected

    def test_future_epoch_uses_magnitude(self):
        assert C.classify_freshness(-2.0) is C.Freshness.FRESH
        assert C.classify_freshness(-40.0) is C.Freshness.INVALID

    def test_age_requires_timezone_aware_reference(self):
        obj = C.from_omm([ISS_OMM], _prov(), {}, C.CatalogReport())[0]
        with pytest.raises(ValueError, match="timezone-aware"):
            obj.age_days(datetime(2026, 8, 29))


# -------------------------------------------------------------- regimes
class TestRegimes:
    def _shape(self, alt_km, ecc=0.0, inc=0.0):
        a = 6378.137 + alt_km
        n = 86400.0 / (2 * math.pi * math.sqrt(a ** 3 / MU))
        return rg.shape_from_mean_motion(n, ecc, inc)

    @pytest.mark.parametrize("alt,ecc,inc,expected", [
        (400.0, 0.0, 51.6, rg.Regime.LEO),
        (20200.0, 0.0, 55.0, rg.Regime.MEO),
        (35786.0, 0.0001, 0.05, rg.Regime.GEO),
        (20000.0, 0.7, 63.4, rg.Regime.HEO)])
    def test_primary_classification(self, alt, ecc, inc, expected):
        assert rg.classify(self._shape(alt, ecc, inc)) is expected

    def test_gto_is_not_called_geo_despite_period(self):
        """A GTO shares GEO's period band but not its shape."""
        s = self._shape(20000.0, ecc=0.72, inc=27.0)
        assert rg.classify(s) is not rg.Regime.GEO

    def test_geostationary_period_is_one_sidereal_day(self):
        s = self._shape(35786.0, 0.0, 0.0)
        assert s.period_s == pytest.approx(86164.0, abs=120.0)

    def test_sub_classes(self):
        assert rg.SubClass.POLAR in rg.sub_classes(self._shape(800.0, inc=89.0))
        assert rg.SubClass.SUN_SYNCHRONOUS_LIKE in rg.sub_classes(
            self._shape(700.0, inc=98.2))
        assert rg.SubClass.DECAYING in rg.sub_classes(self._shape(250.0))
        assert rg.SubClass.HIGHLY_ECCENTRIC in rg.sub_classes(
            self._shape(20000.0, ecc=0.4))

    def test_rejects_nonpositive_mean_motion(self):
        with pytest.raises(ValueError):
            rg.shape_from_mean_motion(0.0, 0.0, 0.0)

    def test_apogee_perigee_consistency(self):
        s = self._shape(1000.0, ecc=0.05)
        assert s.apogee_alt_km > s.perigee_alt_km
        assert s.apogee_radius_km - s.perigee_radius_km == pytest.approx(
            2 * s.sma_km * s.eccentricity, rel=1e-9)


# ------------------------------------------------------- broad-phase filters
class TestScreening:
    def _shape(self, alt, ecc=0.0, inc=0.0):
        a = 6378.137 + alt
        n = 86400.0 / (2 * math.pi * math.sqrt(a ** 3 / MU))
        return rg.shape_from_mean_motion(n, ecc, inc)

    def test_disjoint_shells_are_rejected(self):
        shapes = [self._shape(400.0), self._shape(20000.0)]
        pairs, stats = scr.screen(shapes, pad_km=10.0)
        assert len(pairs) == 0
        assert stats.total_possible_pairs == 1

    def test_overlapping_shells_are_kept(self):
        shapes = [self._shape(400.0), self._shape(405.0)]
        pairs, _ = scr.screen(shapes, pad_km=10.0)
        assert len(pairs) == 1

    def test_pad_controls_marginal_pairs(self):
        shapes = [self._shape(400.0), self._shape(480.0)]
        assert len(scr.screen(shapes, pad_km=10.0)[0]) == 0
        assert len(scr.screen(shapes, pad_km=100.0)[0]) == 1

    def test_pairs_are_ordered_and_unique(self):
        shapes = [self._shape(400.0 + i) for i in range(6)]
        pairs, _ = scr.screen(shapes, pad_km=50.0)
        assert np.all(pairs[:, 0] < pairs[:, 1])
        assert len({tuple(p) for p in pairs}) == len(pairs)

    def test_screen_matches_bruteforce_on_a_small_set(self):
        """The sweep must agree exactly with the O(N^2) definition."""
        rng = np.random.default_rng(3)
        shapes = [self._shape(float(a), float(e))
                  for a, e in zip(rng.uniform(300, 3000, 40),
                                  rng.uniform(0, 0.05, 40))]
        pad = 20.0
        got = {tuple(p) for p in scr.screen(shapes, pad_km=pad)[0]}
        want = set()
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                a, b = shapes[i], shapes[j]
                if (a.perigee_radius_km - pad <= b.apogee_radius_km + pad
                        and b.perigee_radius_km - pad <= a.apogee_radius_km + pad):
                    want.add((i, j))
        assert got == want

    def test_coplanar_pairs_pass_the_path_filter(self):
        """The mutual-node line is degenerate there; the filter must not reject."""
        shapes = [self._shape(400.0), self._shape(401.0)]
        pairs = np.array([[0, 1]])
        raan = np.array([10.0, 10.0]); argp = np.array([0.0, 0.0])
        out = scr.filter_by_orbit_path(pairs, shapes, raan, argp, 1.0)
        assert len(out) == 1

    def test_path_filter_rejects_separated_planes(self):
        a = self._shape(400.0, inc=0.0)
        b = self._shape(2000.0, inc=90.0)
        d = scr.orbit_path_min_distance(
            np.array([[0, 1]]), np.array([a.sma_km, b.sma_km]),
            np.array([0.0, 0.0]), np.array([0.0, 90.0]),
            np.array([0.0, 0.0]), np.array([0.0, 0.0]))
        assert d[0] == pytest.approx(1600.0, abs=5.0)


# ------------------------------------- TCA: synthetic scenarios with known answers
class TestTCA:
    def test_step_is_set_by_orbital_period_not_threshold(self):
        """The Phase 1 mistake: a threshold-sized step is unaffordable."""
        step = T.coarse_step_seconds(5400.0, 86164.0)
        assert step == pytest.approx(270.0)

    def test_step_rejects_invalid_periods(self):
        with pytest.raises(ValueError):
            T.coarse_step_seconds(0.0, 5400.0)

    def test_local_minima_detection(self):
        assert list(T.local_minima(np.array([5., 3, 4, 1, 2]))) == [1, 3]
        assert list(T.local_minima(np.array([1., 2, 3]))) == [0]
        assert list(T.local_minima(np.array([3., 2, 1]))) == [2]

    def test_known_constant_separation(self):
        """Two objects held 10 km apart: miss distance is exactly 10 km."""
        def state_fn(t):
            return (np.array([7000.0, 0, 0]), np.array([0.0, 7.5, 0]),
                    np.array([7010.0, 0, 0]), np.array([0.0, 7.5, 0]))
        ca = T.find_close_approach(state_fn, datetime(2026, 1, 1, tzinfo=UTC),
                                   600.0, 20.0, 60.0)
        assert ca is not None
        assert ca.miss_distance_km == pytest.approx(10.0, abs=1e-6)
        assert ca.relative_speed_km_s == pytest.approx(0.0, abs=1e-9)

    def test_known_linear_crossing_recovers_tca_and_miss(self):
        """Analytic straight-line crossing: TCA at t=300 s, miss exactly 2 km."""
        t_star, miss, v_rel = 300.0, 2.0, 1.0
        def state_fn(t):
            ra = np.array([0.0, 0.0, 7000.0])
            rb = np.array([(t - t_star) * v_rel, miss, 7000.0])
            return ra, np.zeros(3), rb, np.array([v_rel, 0.0, 0.0])
        start = datetime(2026, 1, 1, tzinfo=UTC)
        ca = T.find_close_approach(state_fn, start, 600.0, 5.0, 30.0)
        assert ca is not None
        assert ca.miss_distance_km == pytest.approx(miss, abs=1e-3)
        assert (ca.tca - start).total_seconds() == pytest.approx(t_star, abs=0.5)
        assert ca.relative_speed_km_s == pytest.approx(v_rel, abs=1e-9)

    def test_returns_none_when_nothing_is_close(self):
        def state_fn(t):
            return (np.array([7000.0, 0, 0]), np.zeros(3),
                    np.array([9000.0, 0, 0]), np.zeros(3))
        assert T.find_close_approach(state_fn, datetime(2026, 1, 1, tzinfo=UTC),
                                     600.0, 5.0, 60.0) is None

    def test_refinement_beats_the_coarse_grid(self):
        """The whole point: the answer must be better than the sampled minimum."""
        t_star = 155.0
        def state_fn(t):
            return (np.zeros(3), np.zeros(3),
                    np.array([(t - t_star) * 5.0, 0.5, 0.0]), np.array([5.0, 0, 0]))
        start = datetime(2026, 1, 1, tzinfo=UTC)
        step = 60.0
        n = int(600.0 / step) + 1
        times = np.linspace(0, 600.0, n)
        coarse = np.array([np.linalg.norm(state_fn(float(t))[2]) for t in times])
        ca = T.find_close_approach(state_fn, start, 600.0, 50.0, step)
        assert ca is not None
        assert ca.miss_distance_km < coarse.min()
        assert ca.miss_distance_km == pytest.approx(0.5, abs=1e-3)

    def test_encounter_angle(self):
        def state_fn(t):
            return (np.zeros(3), np.array([1.0, 0, 0]),
                    np.array([0.0, 1.0, 0]), np.array([-1.0, 0, 0]))
        ca = T.find_close_approach(state_fn, datetime(2026, 1, 1, tzinfo=UTC),
                                   60.0, 5.0, 10.0)
        assert ca.encounter_angle_deg == pytest.approx(180.0, abs=1e-6)


# --------------------------------------------------------------- events
class TestEvents:
    def _event(self, **kw) -> ConjunctionEvent:
        ref = lambda n, t, s: ObjectRef(n, f"OBJ-{n}", t, s, "LEO", 0.5,
                                       "FRESH", "test", None)
        base = dict(
            event_id="CJ-1", object_a=ref(1, "PAYLOAD", "OPERATIONAL"),
            object_b=ref(2, "DEBRIS", "UNKNOWN"),
            tca=datetime(2026, 8, 29, 12, tzinfo=UTC), miss_distance_km=1.0,
            relative_velocity_km_s=10.0, encounter_angle_deg=90.0,
            position_a_km=[7000, 0, 0], position_b_km=[7001, 0, 0],
            velocity_a_km_s=[0, 7.5, 0], velocity_b_km_s=[0, -7.5, 0],
            frame="TEME", screening_epoch=datetime(2026, 8, 29, tzinfo=UTC))
        base.update(kw)
        return ConjunctionEvent(**base)

    def test_serialises_to_json_safe_types(self):
        import json
        d = self._event().to_dict()
        json.dumps(d)
        assert d["frame"] == "TEME"
        assert d["schema_version"].startswith("conjunction-event-v")

    def test_event_id_is_order_independent(self):
        t = datetime(2026, 8, 29, 12, tzinfo=UTC)
        assert make_event_id(5, 3, t) == make_event_id(3, 5, t)

    def test_no_field_is_named_like_a_probability(self):
        """Brief §14: public data has no covariance, so nothing may imply Pc."""
        fields = set(self._event().to_dict())
        for banned in ("collision_probability", "pc", "probability"):
            assert banned not in fields


# ------------------------------------------------------- threat ranking
class TestRanking:
    def _event(self, miss=1.0, vrel=10.0, unc=None, age=0.5,
               ta="PAYLOAD", sa="OPERATIONAL"):
        ref_a = ObjectRef(1, "A", ta, sa, "LEO", age, "FRESH", "t", None)
        ref_b = ObjectRef(2, "B", "DEBRIS", "UNKNOWN", "LEO", age, "FRESH", "t", None)
        return ConjunctionEvent(
            event_id="e", object_a=ref_a, object_b=ref_b,
            tca=datetime(2026, 8, 29, tzinfo=UTC), miss_distance_km=miss,
            relative_velocity_km_s=vrel, encounter_angle_deg=90.0,
            position_a_km=[0, 0, 0], position_b_km=[0, 0, 0],
            velocity_a_km_s=[0, 0, 0], velocity_b_km_s=[0, 0, 0],
            frame="TEME", screening_epoch=datetime(2026, 8, 29, tzinfo=UTC),
            ml_uncertainty_km=unc)

    def test_closer_ranks_higher(self):
        assert tr.score(self._event(miss=0.5))[0] > tr.score(self._event(miss=20.0))[0]

    def test_faster_ranks_higher(self):
        assert tr.score(self._event(vrel=14.0))[0] > tr.score(self._event(vrel=1.0))[0]

    def test_stale_data_lowers_the_score(self):
        assert tr.score(self._event(age=25.0))[0] < tr.score(self._event(age=0.1))[0]

    def test_beyond_useful_age_zeroes_the_score(self):
        assert tr.score(self._event(age=40.0))[0] == 0.0

    def test_missing_uncertainty_is_neutral_not_zero(self):
        v, f = tr.score(self._event(unc=None))
        assert f.uncertainty == pytest.approx(0.5)
        assert v > 0

    def test_large_uncertainty_relative_to_miss_raises_the_score(self):
        low = tr.score(self._event(miss=1.0, unc=0.01))[0]
        high = tr.score(self._event(miss=1.0, unc=10.0))[0]
        assert high > low

    def test_ranking_sorts_and_attaches_factors(self):
        events = [self._event(miss=50.0), self._event(miss=0.2)]
        ranked = tr.rank(events)
        assert ranked[0].miss_distance_km == 0.2
        assert ranked[0].risk_factors
        assert ranked[0].screening_risk >= ranked[1].screening_risk

    def test_ranking_does_not_mutate_inputs(self):
        e = self._event()
        tr.rank([e])
        assert e.screening_risk is None

    def test_explain_names_every_factor(self):
        text = tr.explain(self._event())
        for k in ("proximity", "energy", "uncertainty", "freshness", "consequence"):
            assert k in text

    def test_factors_are_bounded(self):
        for e in (self._event(miss=0.0, vrel=100.0, unc=1e6, age=0.0),
                  self._event(miss=1e6, vrel=0.0, unc=0.0, age=29.9)):
            _v, f = tr.score(e)
            for val in f.as_dict().values():
                assert 0.0 <= val <= 1.0

    def test_negative_miss_distance_rejected(self):
        with pytest.raises(ValueError):
            tr.proximity_factor(-1.0)


# ------------------------------------------------------------ scenarios
class TestScenarios:
    R = np.array([7000.0, 0.0, 0.0])
    V = np.array([0.0, 7.546, 0.0])

    def test_rsw_basis_is_orthonormal(self):
        R, S, W = sc.rsw_basis(self.R, self.V)
        for u in (R, S, W):
            assert np.linalg.norm(u) == pytest.approx(1.0)
        assert np.dot(R, S) == pytest.approx(0.0, abs=1e-12)
        assert np.dot(R, W) == pytest.approx(0.0, abs=1e-12)
        assert np.cross(R, S) == pytest.approx(W, abs=1e-12)

    def test_along_track_burn_changes_speed_only(self):
        _r, v = sc.apply_delta_v(self.R, self.V, 0.01, sc.PerturbationAxis.ALONG_TRACK)
        assert np.linalg.norm(v) == pytest.approx(np.linalg.norm(self.V) + 0.01,
                                                  abs=1e-9)

    def test_radial_burn_preserves_speed_to_first_order(self):
        _r, v = sc.apply_delta_v(self.R, self.V, 0.001,
                                 sc.PerturbationAxis.RADIAL)
        assert np.linalg.norm(v) > np.linalg.norm(self.V)
        assert np.linalg.norm(v) == pytest.approx(np.linalg.norm(self.V), rel=1e-6)

    def test_delta_v_does_not_move_position(self):
        r, _v = sc.apply_delta_v(self.R, self.V, 1.0, sc.PerturbationAxis.RADIAL)
        assert np.array_equal(r, self.R)

    def test_position_error_does_not_change_velocity(self):
        r, v = sc.apply_position_error(self.R, self.V, 5.0,
                                       sc.PerturbationAxis.CROSS_TRACK)
        assert np.array_equal(v, self.V)
        assert np.linalg.norm(r - self.R) == pytest.approx(5.0)

    def test_degenerate_state_rejected(self):
        with pytest.raises(ValueError):
            sc.rsw_basis(np.zeros(3), self.V)

    def test_assumptions_are_labelled(self):
        s = sc.cascade_scenario(100, 0.05, 1.0, 30.0)
        assert len(s.scenario_assumptions()) == 4
        assert all(a.rationale for a in s.assumptions)

    def test_fragments_share_origin_and_spread_in_velocity(self):
        model = sc.FragmentationModel(fragment_count=50, velocity_sigma_km_s=0.05)
        pos, vel = sc.generate_fragments(self.R, self.V, model)
        assert pos.shape == (50, 3) and vel.shape == (50, 3)
        assert np.allclose(pos, self.R)
        assert vel.std(axis=0).mean() == pytest.approx(0.05, rel=0.5)

    def test_fragment_generation_is_deterministic(self):
        m = sc.FragmentationModel(fragment_count=20, seed=5)
        a = sc.generate_fragments(self.R, self.V, m)[1]
        b = sc.generate_fragments(self.R, self.V, m)[1]
        assert np.array_equal(a, b)

    def test_insertion_state_energy_sign(self):
        bound = sc.InsertionState(datetime(2026, 1, 1, tzinfo=UTC), self.R,
                                  self.V, "TEME")
        escape = sc.InsertionState(datetime(2026, 1, 1, tzinfo=UTC), self.R,
                                   self.V * 2.0, "TEME")
        assert bound.is_bound and not escape.is_bound


# --------------------------------------------------------------- providers
class TestProviders:
    def test_offline_provider_without_cache_raises(self, tmp_path, monkeypatch):
        import noack.data.providers as P
        monkeypatch.setattr(P, "CACHE_DIR", tmp_path)
        with pytest.raises(ProviderError, match="no cached copy"):
            P.CelesTrakProvider(offline=True).fetch("does-not-exist")

    def test_local_tle_provider_needs_no_network(self, tmp_path):
        l1, l2 = C.omm_to_tle(ISS_OMM)
        f = tmp_path / "t.txt"
        f.write_text(f"{l1}\n{l2}\n", encoding="utf-8")
        res = LocalTleProvider(f).fetch()
        assert len(res) == 1 and res.from_cache
        assert res.records[0]["NORAD_CAT_ID"] == 25544


# ------------------------------------------------- ML / physics boundary
class TestPhase4Boundary:
    def test_ml_layer_still_never_imports_the_orbital_layer(self):
        import importlib
        import inspect
        for name in ("models", "evaluation", "splits", "calibration",
                     "explain", "robustness"):
            src = inspect.getsource(importlib.import_module(f"noack.ml.{name}"))
            assert "noack.orbital" not in src, name
            assert "noack.conjunction" not in src, name

    def test_orbital_and_conjunction_layers_never_import_ml(self):
        """The dependency must not reverse (brief §13)."""
        import importlib
        import inspect
        for mod in ("noack.orbital.regimes", "noack.conjunction.screening",
                    "noack.conjunction.tca", "noack.conjunction.events",
                    "noack.data.catalog", "noack.data.providers"):
            src = inspect.getsource(importlib.import_module(mod))
            assert "noack.ml" not in src, mod

    def test_no_commanding_surface_exists(self):
        """Brief §26: this boundary is permanent."""
        import importlib
        import inspect
        import pkgutil

        import noack
        banned = ("uplink", "telecommand", "send_command", "command_packet")
        checked = 0
        for m in pkgutil.walk_packages(noack.__path__, "noack."):
            try:
                src = inspect.getsource(importlib.import_module(m.name)).lower()
            except (OSError, TypeError):
                continue          # namespace or compiled module: no source
            checked += 1
            for word in banned:
                assert word not in src, f"{m.name} contains {word!r}"
        assert checked >= 10, "boundary scan covered too few modules"
