"""Phase 7 tests — launch profile, solved failure case, cascade, integration.

The integration tests here are deliberately END TO END rather than unit tests of
things already covered by Phases 1-5. What Phase 7 adds is not new physics, it is
the claim that the phases COMPOSE: that the same object flows from ingestion
through propagation, uncertainty, screening, mitigation and re-screening without
anything being recomputed by a second engine or quietly relabelled on the way.
Those are the joins these tests probe.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from sgp4.api import Satrec

from noack.export import failure as FAIL
from noack.export import launch as LAUNCH
from noack.export import scenario as EX
from noack.mitigation import evaluate as EV
from noack.mitigation import optimize as OPT
from noack.mitigation.dynamics import Deviation, apply_deviation, mean_motion_rad_s
from noack.mitigation.maneuver import Maneuver, ManeuverType, candidate_grid
from noack.mitigation.scenarios import make_object
from noack.orbital.frames import geodetic_to_ecef, teme_to_ecef
from noack.orbital.timescales import gmst_at, julian_date

UTC = timezone.utc
T0 = datetime(2026, 8, 29, 0, 0, 0, tzinfo=UTC)

WEB_DATA = Path(__file__).resolve().parents[1] / "web" / "public" / "data"


def _pair() -> tuple[Satrec, Satrec, float]:
    """A crossing pair with a real close approach, built from Phase 5 helpers."""
    a = Satrec.twoline2rv(*make_object(90001, 800.0, 98.0, 10.0, 0.0,
                                       name="A", epoch=T0))
    b = Satrec.twoline2rv(*make_object(90002, 800.0, 74.0, 10.0, 0.0,
                                       name="B", epoch=T0))
    return a, b, 6 * 3600.0


# ------------------------------------------------------------------- launch
class TestLaunchProfile:
    def test_site_position_is_on_the_earths_surface(self):
        for site in LAUNCH.SITES.values():
            r = LAUNCH.site_position_teme_km(site, T0)
            assert LAUNCH.R_EARTH_KM - 25.0 < np.linalg.norm(r) < \
                LAUNCH.R_EARTH_KM + 25.0

    def test_site_is_rotated_into_teme_not_left_in_ecef(self):
        """The exact defect Phase 1 found in the reference project.

        A site left in the Earth-fixed frame and differenced against TEME gave a
        median error of 7,319 km there. Rotating the TEME position back through
        GMST must land on the original ECEF coordinates.
        """
        site = LAUNCH.SITES["KOUROU"]
        teme = LAUNCH.site_position_teme_km(site, T0)
        back, _ = teme_to_ecef(teme, None, gmst_at(T0))
        ecef = geodetic_to_ecef(site.latitude_deg, site.longitude_deg,
                                site.altitude_km)
        assert np.allclose(back, ecef, atol=1e-6)

    def test_site_moves_with_the_planet(self):
        """Six hours of Earth rotation must move the site in inertial space."""
        site = LAUNCH.SITES["BAIKONUR"]
        a = LAUNCH.site_position_teme_km(site, T0)
        b = LAUNCH.site_position_teme_km(site, T0 + timedelta(hours=6))
        assert np.linalg.norm(a - b) > 5000.0

    def test_profile_ends_exactly_at_the_canonical_insertion_state(self):
        sat, _b, _w = _pair()
        pos, vel = EX.sample_one(sat, T0, 300.0, 30.0)
        _t, path = LAUNCH.ascent_profile(LAUNCH.SITES["KOUROU"], pos[0], vel[0],
                                         0.0, T0)
        assert np.allclose(path[-1], pos[0], atol=1e-9)

    def test_profile_starts_at_the_pad(self):
        sat, _b, _w = _pair()
        pos, vel = EX.sample_one(sat, T0, 300.0, 30.0)
        site = LAUNCH.SITES["CANAVERAL"]
        times, path = LAUNCH.ascent_profile(site, pos[0], vel[0], 0.0, T0,
                                            duration_s=600.0)
        pad = LAUNCH.site_position_teme_km(site, T0 - timedelta(seconds=600.0))
        # EXACT, not approximate. The endpoint clamp used to lift the pad by
        # 5 km at this latitude, because the WGS84 ellipsoid sits below the
        # equatorial radius the clamp floor was written against.
        assert np.linalg.norm(path[0] - pad) < 1e-9
        assert times[0] == pytest.approx(-600.0)
        assert times[-1] == pytest.approx(0.0)

    def test_profile_never_passes_through_the_planet(self):
        sat, _b, _w = _pair()
        pos, vel = EX.sample_one(sat, T0, 300.0, 30.0)
        site = LAUNCH.SITES["VANDENBERG"]
        _t, path = LAUNCH.ascent_profile(site, pos[0], vel[0], 0.0, T0)
        r = np.linalg.norm(path, axis=1)
        # The pad itself is on the ellipsoid, below the equatorial radius; every
        # point after it must clear the largest surface radius.
        assert r[0] >= np.linalg.norm(
            LAUNCH.site_position_teme_km(site, T0 - timedelta(seconds=600.0))
        ) - 1e-9
        assert np.all(r[1:] >= LAUNCH.R_EARTH_KM)

    def test_altitude_rises_overall(self):
        sat, _b, _w = _pair()
        pos, vel = EX.sample_one(sat, T0, 300.0, 30.0)
        _t, path = LAUNCH.ascent_profile(LAUNCH.SITES["SRIHARIKOTA"], pos[0],
                                         vel[0], 0.0, T0)
        alt = LAUNCH.altitude_series_km(path)
        # Altitude is measured against the reference SPHERE, so a pad off the
        # equator starts slightly negative. That is the reference talking, not
        # an underground launch site.
        assert -25.0 < alt[0] < 5.0
        assert alt[-1] > 300.0

    def test_rejects_degenerate_parameters(self):
        sat, _b, _w = _pair()
        pos, vel = EX.sample_one(sat, T0, 300.0, 30.0)
        with pytest.raises(ValueError):
            LAUNCH.ascent_profile(LAUNCH.SITES["KOUROU"], pos[0], vel[0], 0.0,
                                  T0, duration_s=0.0)
        with pytest.raises(ValueError):
            LAUNCH.ascent_profile(LAUNCH.SITES["KOUROU"], pos[0], vel[0], 0.0,
                                  T0, samples=1)


# ------------------------------------------------------- the failure solver
class TestErrorEpoch:
    def test_epoch_lands_where_cross_track_authority_peaks(self):
        sat, _b, _w = _pair()
        tca = 5000.0
        t_err = FAIL.best_error_epoch_s(sat, T0, tca)
        # Same reference radius the helper uses, so the check is of the epoch
        # choice rather than of two slightly different mean motions.
        r, _v = EV._state(sat, T0, tca - 60.0)
        n = mean_motion_rad_s(float(np.linalg.norm(r)))
        # |sin(n dt)| should be near 1 at the chosen lead time.
        assert abs(math.sin(n * (tca - t_err))) > 0.98

    def test_epoch_precedes_the_encounter(self):
        sat, _b, _w = _pair()
        for tca in (1200.0, 3000.0, 7200.0):
            assert 0.0 < FAIL.best_error_epoch_s(sat, T0, tca) < tca

    def test_epoch_degrades_gracefully_with_no_lead_time(self):
        sat, _b, _w = _pair()
        assert FAIL.best_error_epoch_s(sat, T0, 100.0) == pytest.approx(300.0)


class TestImpactSolver:
    @staticmethod
    @pytest.fixture(scope="class")
    def solved():
        a, b, window = _pair()
        ev = EV.ManeuverEvaluator(epoch=T0, window_s=window, coarse_step_s=10.0,
                                  primary_threshold_km=80.0)
        base = ev.baseline(a, b)
        t_err = FAIL.best_error_epoch_s(a, T0, base[1])
        sol = FAIL.solve_impact_delta_v(ev, a, b, t_err, base[1],
                                        baseline=base, dv_range_m_s=6.0,
                                        coarse_samples=9, refine_passes=1,
                                        search_window_s=600.0,
                                        search_step_s=4.0)
        return ev, a, b, base, t_err, sol

    def test_a_search_actually_ran(self, solved):
        _ev, _a, _b, _base, _t, sol = solved
        assert sol.searched >= 9 * 9

    def test_result_is_no_worse_than_doing_nothing(self, solved):
        _ev, _a, _b, base, _t, sol = solved
        assert sol.min_miss_km <= base[0] + 1e-9

    def test_magnitude_is_the_norm_of_the_vector(self, solved):
        _ev, _a, _b, _base, _t, sol = solved
        assert sol.delta_v_m_s == pytest.approx(
            float(np.linalg.norm(sol.dv_rsw_m_s)), rel=1e-12)

    def test_impact_flag_follows_the_threshold_and_nothing_else(self, solved):
        _ev, _a, _b, _base, _t, sol = solved
        assert sol.impact == (sol.min_miss_km <= FAIL.CONTACT_THRESHOLD_KM)

    def test_reported_miss_is_reproducible_from_the_reported_error(self, solved):
        """The published delta-v must actually produce the published miss.

        This is the test that would catch a solver replaced by a constant, or a
        result recorded against a different deviation than the one searched.
        """
        ev, a, b, _base, t_err, sol = solved
        r0, _v0 = EV._state(a, T0, t_err)
        n = mean_motion_rad_s(float(np.linalg.norm(r0)))
        dev = Deviation(t_err, sol.dv_rsw_m_s / 1000.0, n)
        out = ev.refined_miss(a, b, dev)
        assert out is not None
        assert out[0] == pytest.approx(sol.min_miss_km, abs=0.05)

    def test_impact_state_lies_on_the_deviated_trajectory(self, solved):
        _ev, a, _b, _base, t_err, sol = solved
        r, v = EV._state(a, T0, sol.tca_offset_s)
        n = mean_motion_rad_s(float(np.linalg.norm(r)))
        dev = Deviation(t_err, sol.dv_rsw_m_s / 1000.0, n)
        r_dev, _v_dev = apply_deviation(r, v, dev, sol.tca_offset_s)
        assert np.linalg.norm(r_dev - sol.position_km) < 1.0


# ------------------------------------------------------------------ cascade
class TestCascade:
    @staticmethod
    @pytest.fixture(scope="class")
    def cloud():
        origin = np.array([7078.137, 0.0, 0.0])
        rng = np.random.default_rng(20260829)
        base_v = np.array([0.0, 7.5037, 0.0])
        vel = base_v + rng.normal(0.0, 0.05, size=(40, 3))
        return FAIL.propagate_fragments(origin, vel, 1800.0, step_s=120.0,
                                        integrator_step_s=20.0), origin

    def test_shape_matches_the_declared_counts(self, cloud):
        c, _o = cloud
        assert c.positions_km.shape == (c.fragment_count, len(c.times_s), 3)
        assert c.cloud_radius_km.shape == (len(c.times_s),)

    def test_every_fragment_starts_at_the_collision_point(self, cloud):
        c, origin = cloud
        assert np.allclose(c.positions_km[:, 0, :], origin)

    def test_the_cloud_spreads(self, cloud):
        c, _o = cloud
        assert c.cloud_radius_km[0] == pytest.approx(0.0, abs=1e-9)
        assert c.cloud_radius_km[-1] > c.cloud_radius_km[0]

    def test_no_fragment_state_is_nan(self, cloud):
        c, _o = cloud
        assert np.all(np.isfinite(c.positions_km))

    def test_summary_does_not_claim_conjunctions_it_has_not_screened(self, cloud):
        """It said "0 new close approaches" while 27 had in fact been found.

        Screening is a separate step; a summary reporting a count this object
        never held was worse than saying nothing.
        """
        c, _o = cloud
        assert "close approach" not in c.summary()
        assert "fragments" in c.summary()

    def test_screening_is_bounded_and_sorted(self, cloud):
        c, _o = cloud
        n_t = len(c.times_s)
        # A catalogue placed deliberately close to the cloud, so events exist.
        cat = np.repeat(c.positions_km[:5, :, :].mean(axis=0)[None, :, :],
                        6, axis=0)
        cat = cat + np.linspace(0.0, 12.0, 6)[:, None, None]
        events = FAIL.count_cascade_conjunctions(
            c, cat, list(range(6)), c.times_s, threshold_km=30.0,
            max_events=25)
        assert len(events) <= 25
        assert events == sorted(events, key=lambda e: e["distanceKm"])
        for e in events:
            assert e["distanceKm"] <= 30.0
            assert 0 <= e["fragment"] < c.fragment_count

    def test_reentered_fragments_hold_their_last_position(self):
        """Shapes stay rectangular; a re-entered fragment is not deleted."""
        origin = np.array([6500.0, 0.0, 0.0])
        vel = np.array([[0.0, 1.0, 0.0]])          # far too slow to stay up
        c = FAIL.propagate_fragments(origin, vel, 2400.0, step_s=120.0,
                                     integrator_step_s=20.0)
        assert c.reentered == 1
        assert np.all(np.isfinite(c.positions_km))
        assert np.allclose(c.positions_km[0, -1], c.positions_km[0, -2])


# -------------------------------------------------- evaluator reuse contract
class TestEvaluatorReuse:
    def test_refined_miss_matches_what_evaluate_reports(self):
        """The public primitive Phase 7 leans on must not drift from `evaluate`.

        If these ever disagree, the failure solver is optimising a different
        quantity from the one the mitigation ranking reports, and the two halves
        of the demonstration stop being comparable.
        """
        a, b, window = _pair()
        ev = EV.ManeuverEvaluator(epoch=T0, window_s=window, coarse_step_s=10.0,
                                  primary_threshold_km=80.0)
        base = ev.baseline(a, b)
        m = Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 2.0, 600.0)
        r0, _v0 = EV._state(a, T0, m.t_burn_s)
        n = mean_motion_rad_s(float(np.linalg.norm(r0)))
        dev = Deviation(m.t_burn_s, m.dv_rsw_km_s, n)

        direct = ev.refined_miss(a, b, dev)
        through = ev.evaluate(m, a, b, baseline=base)
        assert direct is not None
        assert direct[0] == pytest.approx(through.post_miss_km, rel=1e-12)
        assert direct[1] == pytest.approx(through.tca_offset_s, rel=1e-12)

    def test_refined_miss_with_no_deviation_is_the_baseline(self):
        a, b, window = _pair()
        ev = EV.ManeuverEvaluator(epoch=T0, window_s=window, coarse_step_s=10.0,
                                  primary_threshold_km=80.0)
        assert ev.refined_miss(a, b, None) == ev.baseline(a, b)


# ---------------------------------------------------------- full-chain flow
class TestEndToEndChain:
    """Ingestion -> propagation -> screening -> mitigation -> re-screening.

    One object, one engine, all the way through. The assertions are about the
    JOINS: that the mitigated miss is measured against the same baseline the
    threat assessment reported, and that re-screening after the manoeuvre uses
    the same propagator as before it.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def chain():
        a, b, window = _pair()
        ev = EV.ManeuverEvaluator(epoch=T0, window_s=window, coarse_step_s=10.0,
                                  primary_threshold_km=80.0,
                                  secondary_threshold_km=5.0)
        base = ev.baseline(a, b)
        evals = [ev.evaluate(m, a, b, baseline=base)
                 for m in candidate_grid(max(base[1] - 3600.0, 300.0),
                                         delta_v_m_s=(0.05, 0.5, 2.0, 10.0))]
        ranked = OPT.rank(evals, target_miss_km=max(3.0 * base[0], 15.0))
        return a, b, ev, base, evals, ranked

    def test_the_chain_produces_a_conjunction_at_all(self, chain):
        _a, _b, _ev, base, _e, _r = chain
        assert 0.0 < base[0] < 80.0
        assert base[1] > 0.0
        assert base[2] > 0.0

    def test_every_candidate_is_scored_against_the_same_baseline(self, chain):
        _a, _b, _ev, base, evals, _r = chain
        for e in evals:
            assert e.baseline_miss_km == pytest.approx(base[0], rel=1e-12)

    def test_the_null_manoeuvre_reproduces_the_baseline_exactly(self, chain):
        """Same engine before and after. A different propagator would show here."""
        _a, _b, _ev, base, evals, _r = chain
        null = [e for e in evals if e.maneuver.is_null]
        assert null, "the candidate grid must include doing nothing"
        assert null[0].post_miss_km == pytest.approx(base[0], rel=1e-12)

    def test_secondary_screening_ran_for_every_candidate(self, chain):
        _a, _b, _ev, _base, evals, _r = chain
        for e in evals:
            assert isinstance(e.secondary, tuple)

    def test_ranking_covers_every_candidate_and_explains_rejections(self, chain):
        _a, _b, _ev, _base, evals, ranked = chain
        assert len(ranked) == len(evals)
        for r in ranked:
            if not r.viable:
                assert r.rejected_reason

    def test_a_selected_option_actually_reaches_its_target(self, chain):
        _a, _b, _ev, base, _e, ranked = chain
        target = max(3.0 * base[0], 15.0)
        viable = [r for r in ranked
                  if r.viable and not r.evaluation.maneuver.is_null]
        for r in viable:
            assert r.evaluation.post_miss_km >= target

    def test_re_screening_is_reproducible(self, chain):
        """Running the same evaluation twice must give the same number.

        Not a triviality: the moment any part of this chain acquires unseeded
        randomness, a demonstration that reports one figure on stage and another
        in the report becomes possible.
        """
        a, b, ev, base, evals, _r = chain
        again = ev.evaluate(evals[1].maneuver, a, b, baseline=base)
        assert again.post_miss_km == pytest.approx(evals[1].post_miss_km,
                                                   rel=1e-12)


# ------------------------------------------------ exported bundle invariants
@pytest.mark.skipif(not (WEB_DATA / "manifest.json").exists(),
                    reason="scenario bundle not built")
class TestExportedBundle:
    """Checks on the artefact the frontend actually loads.

    The frontend has its own suite over the same files. These duplicate a few of
    those assertions ON PURPOSE: the Python and TypeScript sides must agree on
    the contract, and a check that only exists on one side of it does not prove
    they do.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def manifest():
        return json.loads((WEB_DATA / "manifest.json").read_text(encoding="utf-8"))

    def test_no_collision_probability_is_published_anywhere(self, manifest):
        """Phase 4's hardest rule, checked against the shipped artefact.

        Public element sets carry no covariance, so any Pc in this bundle would
        be fabricated. Searching the serialised text is crude and that is the
        point: it cannot be satisfied by renaming a field.
        """
        blob = json.dumps(manifest).lower()
        for banned in ('"pc"', "collisionprobability", "probabilityofcollision",
                       "collision_probability"):
            assert banned not in blob

    def test_the_failure_case_publishes_its_search(self, manifest):
        f = manifest["failure"]
        assert f["evaluations"] > 100
        assert f["deltaVMs"] == pytest.approx(
            float(np.linalg.norm(f["dvRswMs"])), rel=1e-5)
        assert f["impact"] == (f["minMissKm"] <= f["contactThresholdKm"])

    def test_the_margin_agrees_with_the_numbers_it_is_derived_from(self, manifest):
        """Published figures must be self-consistent to their own precision.

        They were not: `combinedKm` was rounded to four decimal places, which at
        0.03 km is two significant figures, and dividing the published numbers
        gave a different margin from the published one.
        """
        i = manifest["intelligence"]
        assert i["missKm"] / i["combinedKm"] == pytest.approx(
            i["marginRatio"], rel=1e-3)
        assert math.hypot(i["primary"]["pointKm"],
                          i["secondary"]["pointKm"]) == pytest.approx(
            i["combinedKm"], rel=1e-4)

    def test_the_cascade_names_its_propagator(self, manifest):
        assert "two-body + J2" in manifest["cascadeResult"]["propagator"]
        assert manifest["cascadeResult"]["startS"] == pytest.approx(
            manifest["failure"]["tcaOffsetS"], abs=0.01)

    def test_the_launch_refuses_the_word_model(self, manifest):
        assert manifest["launch"]["kinematic"] is True
        assert "not a validated trajectory" in manifest["launch"]["note"].lower()

    def test_the_fragment_sidecar_matches_its_declared_shape(self, manifest):
        cr = manifest["cascadeResult"]
        raw = (WEB_DATA / "fragments.f32").read_bytes()
        assert len(raw) // 4 == cr["fragmentCount"] * len(cr["timesS"]) * 3

    def test_the_timeline_is_ordered(self, manifest):
        steps = json.loads((WEB_DATA / "timeline.json").read_text(encoding="utf-8"))
        assert [s["tS"] for s in steps] == sorted(s["tS"] for s in steps)

    def test_every_phase_is_represented_in_the_provenance(self, manifest):
        prov = manifest["phaseProvenance"]
        assert set(prov.values()) >= {"Phase 1", "Phase 3", "Phase 4",
                                      "Phase 5", "Phase 7"}


# --------------------------------------- final integration: ADR and the ladder
@pytest.mark.skipif(not (WEB_DATA / "manifest.json").exists(),
                    reason="scenario bundle not built")
class TestFinalIntegration:
    """The two Phase 5/2 capabilities that existed but were never connected.

    `adr` was imported by the scenario builder and never called; the model
    ladder lived only in a Phase 2 experiment script. Both now ship in the
    artefact, so both get assertions that would fail if they silently stopped
    running.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def manifest():
        return json.loads((WEB_DATA / "manifest.json").read_text(encoding="utf-8"))

    # ---- ADR -------------------------------------------------------------
    def test_adr_ranks_real_debris_with_a_transfer_cost(self, manifest):
        adr = manifest["adr"]
        assert adr["targets"], "ADR produced no targets"
        assert adr["candidatesConsidered"] > len(adr["targets"])
        for t in adr["targets"]:
            assert t["apogeeAltKm"] >= t["perigeeAltKm"]
            assert t["targetPerigeeKm"] < t["perigeeAltKm"] or t["deltaVMs"] == 0
            assert t["deltaVMs"] >= 0
            assert t["lifetimeYears"] > 0

    def test_adr_ranking_is_ordered_and_its_weights_sum_to_one(self, manifest):
        adr = manifest["adr"]
        scores = [t["score"] for t in adr["targets"]]
        assert scores == sorted(scores, reverse=True)
        assert sum(adr["weights"].values()) == pytest.approx(1.0, abs=1e-9)

    def test_every_adr_score_is_reproducible_from_its_own_components(self, manifest):
        """The score must be the weighted sum it claims to be.

        A composite nobody can recompute is a number the UI displays and the
        reader cannot check, which is the failure mode this project exists to
        avoid.
        """
        w = manifest["adr"]["weights"]
        for t in manifest["adr"]["targets"]:
            recomputed = sum(w[k] * v for k, v in t["components"].items())
            assert recomputed == pytest.approx(t["score"], abs=5e-4)

    def test_adr_exposure_is_labelled_as_a_broad_phase_count(self, manifest):
        """It is a necessary condition for an encounter, not a conjunction."""
        adr = manifest["adr"]
        assert "NOT a confirmed" in adr["exposureBasis"]
        s = adr["screening"]
        # The filters must actually reduce: shell, then orbit path.
        assert s["afterOrbitPathFilter"] <= s["afterShellFilter"]
        assert s["afterShellFilter"] <= s["possiblePairs"]

    def test_adr_does_not_claim_to_be_a_mission_design(self, manifest):
        d = manifest["adr"]["disclaimer"].lower()
        assert "not a mission design" in d
        assert "rendezvous" in d and "capture" in d

    # ---- the model ladder ------------------------------------------------
    def test_the_learned_model_is_compared_against_a_physics_only_baseline(self, manifest):
        i = manifest["intelligence"]
        names = [m["name"] for m in i["ladder"]]
        assert len(i["ladder"]) >= 3
        assert any(m["isPhysicsOnly"] for m in i["ladder"]), names

    def test_the_learned_model_actually_beats_the_physics_baseline(self, manifest):
        """Phase 2's rule, checked against the shipped artefact.

        If this ever fails the honest response is to drop the model, not to
        weaken the test.
        """
        i = manifest["intelligence"]
        phys = next(m for m in i["ladder"] if m["isPhysicsOnly"])
        learned = i["ladder"][-1]
        assert learned["maeLogDex"] < phys["maeLogDex"]
        assert i["beatsPhysicsBaseline"] is True

    def test_the_reported_improvement_matches_the_ladder_it_came_from(self, manifest):
        i = manifest["intelligence"]
        phys = next(m for m in i["ladder"] if m["isPhysicsOnly"])
        learned = i["ladder"][-1]
        expected = 100.0 * (phys["maeLogDex"] - learned["maeLogDex"]) / phys["maeLogDex"]
        assert i["improvementOverPhysicsPct"] == pytest.approx(expected, abs=0.05)

    def test_the_physics_baseline_fitted_a_plausible_growth_exponent(self, manifest):
        """Along-track error grows with propagation time, so the slope is positive."""
        phys = next(m for m in manifest["intelligence"]["ladder"]
                    if m["isPhysicsOnly"])
        assert "fittedExponent" in phys
        assert 0.0 < phys["fittedExponent"] < 3.0

    def test_coverage_is_reported_on_the_held_out_test_fold(self, manifest):
        cov = manifest["intelligence"]["testCoverage"]
        assert cov["n"] > 0
        assert cov["gap"] == pytest.approx(cov["empirical"] - cov["nominal"], abs=1e-6)
        # Not asserting the verdict is "calibrated": that is a measurement, and
        # pinning it would turn a result into a requirement. Only that the
        # number is real and the gap is not absurd.
        assert abs(cov["gap"]) < 0.25

    # ---- per-object engine state ----------------------------------------
    def test_objects_carry_engine_computed_altitude_and_speed(self):
        objs = json.loads((WEB_DATA / "objects.json").read_text(encoding="utf-8"))
        withstate = [o for o in objs if o.get("speedKmS") is not None]
        assert len(withstate) > 0.9 * len(objs)
        for o in withstate:
            # Orbital speed at LEO through GEO, plus slack for eccentric orbits.
            assert 0.5 < o["speedKmS"] < 12.0
            assert o["altitudeKm"] > -50.0


# --------------------------------------------------- solar direction (lighting)
class TestSolarDirection:
    """The Sun's direction, which used to be a constant chosen for looks.

    Validated against the four points of the year whose answers are known from
    the definition of the seasons rather than from this implementation: the
    subsolar latitude is zero at the equinoxes and reaches the obliquity at the
    solstices. That is an external check, not a regression snapshot.
    """

    from noack.orbital import sun as SUN

    def test_direction_is_a_unit_vector(self):
        from noack.orbital.sun import sun_direction_teme
        for month in range(1, 13):
            s = sun_direction_teme(datetime(2026, month, 15, tzinfo=UTC))
            assert float(np.linalg.norm(s)) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("when,expected", [
        (datetime(2026, 3, 20, 14, 46, tzinfo=UTC), 0.0),
        (datetime(2026, 6, 21, 8, 25, tzinfo=UTC), 23.44),
        (datetime(2026, 9, 23, 0, 6, tzinfo=UTC), 0.0),
        (datetime(2026, 12, 21, 20, 50, tzinfo=UTC), -23.44),
    ])
    def test_subsolar_latitude_tracks_the_seasons(self, when, expected):
        from noack.orbital.sun import subsolar_point
        from noack.orbital.timescales import gmst_at
        lat, _lon = subsolar_point(when, gmst_at(when))
        assert lat == pytest.approx(expected, abs=0.05)

    def test_subsolar_latitude_never_leaves_the_tropics(self):
        from noack.orbital.sun import subsolar_point
        from noack.orbital.timescales import gmst_at
        for day in range(0, 365, 7):
            when = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=day)
            lat, lon = subsolar_point(when, gmst_at(when))
            assert -23.5 <= lat <= 23.5
            assert -180.0 <= lon <= 180.0

    def test_the_subsolar_point_circles_the_earth_once_a_day(self):
        """A sanity check on the GMST coupling, not on the Sun.

        Six hours must move the subsolar longitude by about 90 degrees westward.
        If the rotation were dropped the terminator would never sweep.
        """
        from noack.orbital.sun import subsolar_point
        from noack.orbital.timescales import gmst_at
        t0 = datetime(2026, 8, 29, tzinfo=UTC)
        _lat0, lon0 = subsolar_point(t0, gmst_at(t0))
        t1 = t0 + timedelta(hours=6)
        _lat1, lon1 = subsolar_point(t1, gmst_at(t1))
        moved = (lon0 - lon1) % 360.0
        assert moved == pytest.approx(90.0, abs=1.5)

    def test_direction_barely_moves_across_the_scenario_window(self):
        """Justifies exporting ONE vector for the whole three-hour window."""
        from noack.orbital.sun import sun_direction_teme
        a = sun_direction_teme(T0)
        b = sun_direction_teme(T0 + timedelta(hours=3))
        sep = math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))
        assert sep < 0.2


@pytest.mark.skipif(not (WEB_DATA / "manifest.json").exists(),
                    reason="scenario bundle not built")
class TestExportedSun:
    @staticmethod
    @pytest.fixture(scope="class")
    def manifest():
        return json.loads((WEB_DATA / "manifest.json").read_text(encoding="utf-8"))

    def test_the_manifest_carries_the_real_vector(self, manifest):
        from noack.orbital.sun import sun_direction_teme
        exported = np.array(manifest["sunDirTeme"])
        assert np.allclose(exported, sun_direction_teme(T0), atol=1e-8)
        assert float(np.linalg.norm(exported)) == pytest.approx(1.0, abs=1e-8)

    def test_the_subsolar_point_agrees_with_the_vector(self, manifest):
        lat, _lon = manifest["subsolarPointDeg"]
        x, y, z = manifest["sunDirTeme"]
        assert math.degrees(math.asin(z)) == pytest.approx(lat, abs=1e-3)
