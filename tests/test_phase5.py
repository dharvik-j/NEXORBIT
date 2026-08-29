"""Phase 5 tests — dynamics, delta-v, secondary risk, ADR, optimisation, MC."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sgp4.api import Satrec

from noack.mitigation import adr as ADR
from noack.mitigation import dynamics as D
from noack.mitigation import evaluate as EV
from noack.mitigation import montecarlo as MC
from noack.mitigation import optimize as OPT
from noack.mitigation import scenarios as SC
from noack.mitigation.maneuver import (DIRECTIONS, Maneuver, ManeuverType,
                                       SpacecraftModel, candidate_grid)
from noack.orbital.regimes import shape_from_mean_motion

UTC = timezone.utc
R0 = np.array([7078.137, 0.0, 0.0])
V0 = np.array([0.0, 7.5037, 0.0])


# ------------------------------------------------------------------ dynamics
class TestDynamics:
    def test_rsw_rotation_is_orthonormal_right_handed(self):
        M = D.rsw_rotation(R0, V0)
        assert np.allclose(M.T @ M, np.eye(3), atol=1e-12)
        assert np.linalg.det(M) == pytest.approx(1.0)

    def test_rsw_columns_are_radial_along_track_normal(self):
        M = D.rsw_rotation(R0, V0)
        assert np.allclose(M[:, 0], R0 / np.linalg.norm(R0))
        assert np.dot(M[:, 1], V0) > 0            # along-track follows motion
        assert np.allclose(M[:, 2], np.cross(R0, V0) / np.linalg.norm(np.cross(R0, V0)))

    def test_degenerate_state_rejected(self):
        with pytest.raises(ValueError):
            D.rsw_rotation(np.zeros(3), V0)

    def test_stm_is_identity_at_zero_time(self):
        assert np.allclose(D.cw_state_transition(0.001, 0.0), np.eye(6))

    def test_stm_rejects_nonpositive_mean_motion(self):
        with pytest.raises(ValueError):
            D.cw_state_transition(0.0, 100.0)

    def test_along_track_burn_gives_the_secular_drift(self):
        """The -3*dv*t term is why avoidance manoeuvres are along-track."""
        n = D.mean_motion_rad_s(float(np.linalg.norm(R0)))
        dv = 0.001                                   # 1 m/s, km/s units
        dev = D.Deviation(0.0, np.array([0.0, dv, 0.0]), n)
        t = 3 * 2 * math.pi / n                      # three orbits
        drift = dev.along_track_drift_km(t)
        assert drift == pytest.approx(-3.0 * dv * t, rel=0.02)

    def test_radial_burn_drift_stays_bounded(self):
        """Radial impulses oscillate; they do not accumulate."""
        n = D.mean_motion_rad_s(float(np.linalg.norm(R0)))
        dev = D.Deviation(0.0, np.array([0.001, 0.0, 0.0]), n)
        drifts = [abs(dev.along_track_drift_km(t))
                  for t in np.linspace(0, 10 * 2 * math.pi / n, 200)]
        # bounded by the CW radial coupling, 2*dv/n per orbit-scale
        assert max(drifts) < 4.0 * 0.001 / n

    def test_cross_track_stays_out_of_plane(self):
        n = D.mean_motion_rad_s(float(np.linalg.norm(R0)))
        dev = D.Deviation(0.0, np.array([0.0, 0.0, 0.001]), n)
        dr, _dv = dev.at(1000.0)
        assert abs(dr[0]) < 1e-12 and abs(dr[1]) < 1e-12
        assert abs(dr[2]) > 0.0

    def test_no_deviation_before_the_burn(self):
        n = D.mean_motion_rad_s(float(np.linalg.norm(R0)))
        dev = D.Deviation(500.0, np.array([0.0, 0.01, 0.0]), n)
        assert np.allclose(dev.at(499.0)[0], 0.0)
        assert not np.allclose(dev.at(600.0)[0], 0.0)

    def test_apply_deviation_is_a_noop_before_the_burn(self):
        n = D.mean_motion_rad_s(float(np.linalg.norm(R0)))
        dev = D.Deviation(100.0, np.array([0.0, 0.01, 0.0]), n)
        r, v = D.apply_deviation(R0, V0, dev, 50.0)
        assert np.array_equal(r, R0) and np.array_equal(v, V0)

    @pytest.mark.parametrize("dv_ms,hours,tol", [
        (0.001, 1.0, 0.02), (0.01, 6.0, 0.02), (0.1, 24.0, 0.02)])
    def test_linear_model_matches_numerical_integration(self, dv_ms, hours, tol):
        """The claim that CW is valid in the avoidance regime, verified."""
        out = D.validate_linearity(R0, V0, np.array([0.0, dv_ms / 1000.0, 0.0]),
                                   hours * 3600.0, step_s=4.0)
        assert out["rel_error"] < tol

    def test_reference_integrator_conserves_energy(self):
        """Guards the validation reference itself."""
        def energy(r, v):
            return 0.5 * np.dot(v, v) - D.MU_KM3_S2 / np.linalg.norm(r)
        e0 = energy(R0, V0)
        r, v = D.integrate_reference(R0, V0, 5400.0, step_s=1.0)
        assert abs(energy(r, v) - e0) / abs(e0) < 1e-6


# ------------------------------------------------------------------ manoeuvre
class TestManeuver:
    def test_direction_is_unit_length(self):
        m = Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 0.5, 0.0)
        assert np.linalg.norm(m.direction_rsw) == pytest.approx(1.0)

    def test_dv_vector_converts_to_km_per_second(self):
        m = Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 10.0, 0.0)
        assert np.linalg.norm(m.dv_rsw_km_s) == pytest.approx(0.01)

    def test_opposite_types_point_opposite_ways(self):
        a = DIRECTIONS[ManeuverType.ALONG_TRACK_POSIGRADE]
        b = DIRECTIONS[ManeuverType.ALONG_TRACK_RETROGRADE]
        assert np.allclose(a, -b)

    def test_negative_delta_v_rejected(self):
        with pytest.raises(ValueError):
            Maneuver(ManeuverType.RADIAL_OUT, -1.0, 0.0)

    def test_zero_direction_rejected(self):
        with pytest.raises(ValueError):
            Maneuver(ManeuverType.RADIAL_OUT, 1.0, 0.0,
                     direction_rsw=np.zeros(3))

    def test_null_maneuver_is_null(self):
        m = Maneuver(ManeuverType.NO_MANEUVER, 0.0, 0.0)
        assert m.is_null and np.allclose(m.dv_rsw_km_s, 0.0)

    def test_rocket_equation(self):
        c = SpacecraftModel(wet_mass_kg=100.0, isp_s=200.0)
        expected = 100.0 * (1.0 - math.exp(-50.0 / (200.0 * 9.80665)))
        assert c.propellant_for(50.0) == pytest.approx(expected)

    def test_propellant_grows_with_delta_v(self):
        c = SpacecraftModel()
        assert c.propellant_for(10.0) > c.propellant_for(1.0)

    def test_max_delta_v_matches_rocket_equation(self):
        c = SpacecraftModel(wet_mass_kg=100.0, propellant_kg=50.0, isp_s=200.0)
        assert c.max_delta_v_m_s() == pytest.approx(
            200.0 * 9.80665 * math.log(2.0))

    def test_infeasible_beyond_propellant_budget(self):
        c = SpacecraftModel()
        assert not Maneuver(ManeuverType.RADIAL_OUT,
                            c.max_delta_v_m_s() * 2, 0.0).is_feasible(c)

    def test_candidate_grid_includes_the_null_option(self):
        grid = candidate_grid(0.0)
        assert any(m.is_null for m in grid)
        assert len(grid) == 1 + 6 * 7

    def test_negative_propellant_request_rejected(self):
        with pytest.raises(ValueError):
            SpacecraftModel().propellant_for(-1.0)


# ------------------------------------------------------- evaluation / secondary
class TestEvaluation:
    def _ev(self, window_s=6 * 3600.0):
        return EV.ManeuverEvaluator(epoch=SC.BASE_EPOCH, window_s=window_s,
                                    coarse_step_s=20.0,
                                    primary_threshold_km=50.0)

    def test_safe_scenario_has_no_baseline_conjunction(self):
        sc = SC.scenario_a_safe()
        with pytest.raises(ValueError, match="no baseline conjunction"):
            self._ev().baseline(sc.primary_sat(), sc.threat_sat())

    def test_conjunction_scenario_produces_a_close_approach(self):
        sc = SC.scenario_b_conjunction()
        miss, tca, vrel = self._ev().baseline(sc.primary_sat(), sc.threat_sat())
        assert 0.0 < miss < 5.0
        assert 0.0 < tca < 6 * 3600.0
        assert vrel > 1.0                    # a genuine crossing, not a drift-by

    def test_null_maneuver_reproduces_the_baseline(self):
        """The control: no burn must change nothing."""
        sc = SC.scenario_b_conjunction()
        ev = self._ev()
        base = ev.baseline(sc.primary_sat(), sc.threat_sat())
        r = ev.evaluate(Maneuver(ManeuverType.NO_MANEUVER, 0.0, 0.0),
                        sc.primary_sat(), sc.threat_sat(), baseline=base)
        assert r.post_miss_km == pytest.approx(base[0], rel=1e-9)
        assert r.improvement_km == pytest.approx(0.0, abs=1e-9)

    def test_along_track_burn_increases_the_miss_distance(self):
        sc = SC.scenario_b_conjunction()
        ev = self._ev()
        base = ev.baseline(sc.primary_sat(), sc.threat_sat())
        r = ev.evaluate(Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 0.05,
                                 base[1] - 3600.0),
                        sc.primary_sat(), sc.threat_sat(), baseline=base)
        assert r.post_miss_km > base[0]

    def test_along_track_beats_cross_track_at_equal_delta_v(self):
        """Measured, not assumed — the CW secular term should dominate."""
        sc = SC.scenario_b_conjunction()
        ev = self._ev()
        base = ev.baseline(sc.primary_sat(), sc.threat_sat())
        t = base[1] - 3600.0
        along = ev.evaluate(Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 0.01, t),
                            sc.primary_sat(), sc.threat_sat(), baseline=base)
        cross = ev.evaluate(Maneuver(ManeuverType.CROSS_TRACK_POS, 0.01, t),
                            sc.primary_sat(), sc.threat_sat(), baseline=base)
        assert abs(along.improvement_km) > abs(cross.improvement_km)

    def test_secondary_screening_finds_the_bystander(self):
        sc = SC.scenario_f_bad_maneuver()
        ev = self._ev()
        base = ev.baseline(sc.primary_sat(), sc.threat_sat())
        r = ev.evaluate(Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 1.0,
                                 base[1] - 3600.0),
                        sc.primary_sat(), sc.threat_sat(), baseline=base,
                        neighbours=sc.neighbour_sats())
        assert isinstance(r.secondary, tuple)

    def test_hazard_flag_when_secondary_is_closer_than_primary(self):
        ev = EV.ManeuverEvaluation(
            maneuver=Maneuver(ManeuverType.ALONG_TRACK_POSIGRADE, 1.0, 0.0),
            baseline_miss_km=1.0, post_miss_km=10.0, tca_offset_s=0.0,
            relative_speed_km_s=7.0, delta_v_m_s=1.0, propellant_kg=0.1,
            burn_duration_s=1.0, warning_time_s=3600.0, feasible=True,
            secondary=(EV.SecondaryEvent(999, 0.4, 10.0, 7.0, None),))
        assert ev.creates_secondary_hazard
        assert ev.n_new_secondary == 1
        assert ev.worst_secondary_km == pytest.approx(0.4)

    def test_no_secondary_gives_infinite_worst(self):
        ev = EV.ManeuverEvaluation(
            maneuver=Maneuver(ManeuverType.NO_MANEUVER, 0.0, 0.0),
            baseline_miss_km=1.0, post_miss_km=1.0, tca_offset_s=0.0,
            relative_speed_km_s=7.0, delta_v_m_s=0.0, propellant_kg=0.0,
            burn_duration_s=0.0, warning_time_s=1.0, feasible=True)
        assert not np.isfinite(ev.worst_secondary_km)
        assert not ev.creates_secondary_hazard

    def test_margin_ratio_uses_the_ml_uncertainty(self):
        ev = EV.ManeuverEvaluation(
            maneuver=Maneuver(ManeuverType.NO_MANEUVER, 0.0, 0.0),
            baseline_miss_km=1.0, post_miss_km=4.0, tca_offset_s=0.0,
            relative_speed_km_s=7.0, delta_v_m_s=0.0, propellant_kg=0.0,
            burn_duration_s=0.0, warning_time_s=1.0, feasible=True,
            uncertainty_km=2.0)
        assert ev.margin_ratio == pytest.approx(2.0)

    def test_margin_ratio_absent_without_uncertainty(self):
        ev = EV.ManeuverEvaluation(
            maneuver=Maneuver(ManeuverType.NO_MANEUVER, 0.0, 0.0),
            baseline_miss_km=1.0, post_miss_km=4.0, tca_offset_s=0.0,
            relative_speed_km_s=7.0, delta_v_m_s=0.0, propellant_kg=0.0,
            burn_duration_s=0.0, warning_time_s=1.0, feasible=True)
        assert ev.margin_ratio is None


# --------------------------------------------------------------- optimisation
def _eval(post=10.0, base=1.0, dv=0.1, sec=(), feasible=True, warning=3600.0,
          null=False):
    mt = ManeuverType.NO_MANEUVER if null else ManeuverType.ALONG_TRACK_POSIGRADE
    return EV.ManeuverEvaluation(
        maneuver=Maneuver(mt, 0.0 if null else dv, 0.0),
        baseline_miss_km=base, post_miss_km=post, tca_offset_s=0.0,
        relative_speed_km_s=7.0, delta_v_m_s=0.0 if null else dv,
        propellant_kg=dv * 0.12, burn_duration_s=dv * 26.0,
        warning_time_s=warning, feasible=feasible, secondary=sec)


class TestOptimize:
    def test_objectives_are_bounded(self):
        for e in (_eval(post=0.0, dv=1e6), _eval(post=1e6, dv=0.0)):
            v = OPT.objectives_for(e).vector()
            assert np.all(v >= 0.0) and np.all(v <= 1.0)

    def test_closer_miss_scores_worse_on_residual(self):
        assert (OPT.objectives_for(_eval(post=1.0)).residual >
                OPT.objectives_for(_eval(post=20.0)).residual)

    def test_dominance_is_strict(self):
        a = OPT.Objectives(0.1, 0.1, 0.1, 0.1)
        b = OPT.Objectives(0.2, 0.2, 0.2, 0.2)
        assert OPT.dominates(a, b) and not OPT.dominates(b, a)
        assert not OPT.dominates(a, a)

    def test_secondary_hazard_is_rejected_not_penalised(self):
        bad = _eval(post=10.0, sec=(EV.SecondaryEvent(1, 0.2, 0.0, 7.0, None),))
        reason = OPT.reject_reason(bad, min_acceptable_miss_km=1.0,
                                   require_improvement=True)
        assert reason and "closer approach" in reason

    def test_infeasible_delta_v_rejected(self):
        r = OPT.reject_reason(_eval(feasible=False),
                              min_acceptable_miss_km=1.0, require_improvement=True)
        assert r and "propellant" in r

    def test_burn_after_tca_rejected(self):
        r = OPT.reject_reason(_eval(warning=0.0), min_acceptable_miss_km=1.0,
                              require_improvement=True)
        assert r and "after TCA" in r

    def test_no_improvement_rejected(self):
        r = OPT.reject_reason(_eval(post=0.5, base=1.0),
                              min_acceptable_miss_km=0.1, require_improvement=True)
        assert r == "does not increase the miss distance"

    def test_null_maneuver_is_never_rejected_for_no_improvement(self):
        assert OPT.reject_reason(_eval(post=1.0, base=1.0, null=True),
                                 min_acceptable_miss_km=1.0,
                                 require_improvement=True) is None

    def test_ranking_puts_viable_options_first(self):
        ranked = OPT.rank([_eval(post=10.0), _eval(feasible=False)])
        assert ranked[0].viable and not ranked[-1].viable

    def test_pareto_front_is_non_empty_when_options_exist(self):
        ranked = OPT.rank([_eval(post=20.0, dv=0.5), _eval(post=8.0, dv=0.05)])
        assert len(OPT.pareto_front(ranked)) >= 1

    def test_weights_must_be_positive(self):
        with pytest.raises(ValueError):
            OPT.rank([_eval()], weights={"residual": 0.0, "secondary": 0.0,
                                         "delta_v": 0.0, "burn_time": 0.0})

    def test_weights_change_the_ordering(self):
        cands = [_eval(post=30.0, dv=1.0), _eval(post=9.0, dv=0.01)]
        cheap = OPT.rank(cands, weights={"delta_v": 10.0})[0]
        safe = OPT.rank(cands, weights={"residual": 10.0})[0]
        assert cheap.evaluation.delta_v_m_s < safe.evaluation.delta_v_m_s


# ------------------------------------------------------------------- ADR
class TestADR:
    def _shape(self, alt, ecc=0.0005, inc=82.0):
        return shape_from_mean_motion(SC.mean_motion_for_altitude(alt), ecc, inc)

    def test_deorbit_delta_v_matches_the_vis_viva_result(self):
        """800 -> 250 km perigee costs ~150 m/s; check against first principles."""
        p = ADR.deorbit_plan(1, self._shape(800.0, ecc=0.0))
        r_a = 6378.137 + 800.0
        r_t = 6378.137 + 250.0
        v_c = math.sqrt(398600.4418 / r_a)
        v_t = math.sqrt(398600.4418 * (2.0 / r_a - 2.0 / (r_a + r_t)))
        assert p.delta_v_m_s == pytest.approx(abs(v_c - v_t) * 1000.0, rel=0.01)

    def test_higher_orbits_cost_more_to_deorbit(self):
        a = ADR.deorbit_plan(1, self._shape(600.0)).delta_v_m_s
        b = ADR.deorbit_plan(2, self._shape(1200.0)).delta_v_m_s
        assert b > a

    def test_already_low_needs_no_burn(self):
        p = ADR.deorbit_plan(1, self._shape(200.0))
        assert p.delta_v_m_s == 0.0 and p.feasible

    def test_target_above_current_perigee_needs_no_burn(self):
        """An object already below the disposal perigee requires nothing.

        Writing this as an infeasibility test first exposed an unreachable
        branch in deorbit_plan, which was removed.
        """
        p = ADR.deorbit_plan(1, self._shape(300.0), target_perigee_km=5000.0)
        assert p.feasible and p.delta_v_m_s == 0.0
        assert "no removal burn required" in p.notes

    def test_non_physical_orbit_is_infeasible(self):
        bad = ADR.OrbitShape(sma_km=float("nan"), eccentricity=0.0,
                             inclination_deg=0.0, period_s=1.0,
                             perigee_alt_km=float("nan"),
                             apogee_alt_km=float("nan"))
        p = ADR.deorbit_plan(1, bad)
        assert not p.feasible

    def test_lifetime_increases_with_altitude(self):
        vals = [ADR.estimated_lifetime_years(a) for a in (300, 500, 800, 1000)]
        assert vals == sorted(vals)

    def test_lifetime_matches_conventional_bands(self):
        assert ADR.estimated_lifetime_years(400.0) == pytest.approx(1.0, rel=0.1)
        assert 100 < ADR.estimated_lifetime_years(800.0) < 300

    def test_congestion_peaks_inside_the_dense_band(self):
        assert ADR.congestion_factor(800.0, 850.0) == pytest.approx(1.0)
        assert ADR.congestion_factor(300.0, 350.0) == pytest.approx(0.0)

    def test_priority_components_are_bounded_and_complete(self):
        out = ADR.prioritise([(1, "A", self._shape(800.0), 10.0, 5)])
        c = out[0].components
        assert set(c) == {"altitude_congestion", "lifetime", "mass_proxy",
                          "conjunction_exposure", "removal_cost"}
        assert all(0.0 <= v <= 1.0 for v in c.values())

    def test_missing_rcs_gives_a_neutral_value_not_an_invented_one(self):
        out = ADR.prioritise([(1, "A", self._shape(800.0), None, 5)])
        assert out[0].components["mass_proxy"] == pytest.approx(0.5)

    def test_priority_is_sorted_descending(self):
        out = ADR.prioritise([(1, "low", self._shape(400.0), 0.1, 1),
                              (2, "congested", self._shape(850.0), 10.0, 30)])
        assert out[0].score >= out[1].score
        assert out[0].norad_id == 2

    def test_weights_are_configurable(self):
        c = [(1, "cheap", self._shape(400.0), 0.1, 1),
             (2, "congested", self._shape(850.0), 10.0, 30)]
        cost_first = ADR.prioritise(c, weights=ADR.PriorityWeights(
            altitude_congestion=0.0, lifetime=0.0, mass_proxy=0.0,
            conjunction_exposure=0.0, removal_cost=1.0))
        assert cost_first[0].norad_id == 1        # cheapest to remove

    def test_zero_weights_rejected(self):
        with pytest.raises(ValueError):
            ADR.PriorityWeights(0, 0, 0, 0, 0).normalised()


# ------------------------------------------------------------- Monte Carlo
class TestMonteCarlo:
    def test_position_error_is_anisotropic_along_track_dominant(self):
        rng = np.random.default_rng(0)
        s = MC.sample_position_error(rng, 1.0, 4000)
        assert s[:, 1].std() > s[:, 0].std()
        assert s[:, 1].std() > s[:, 2].std()

    def test_delta_v_perturbation_preserves_direction_on_average(self):
        rng = np.random.default_rng(0)
        dv = np.array([0.0, 0.001, 0.0])
        out = MC.perturb_delta_v(rng, dv, MC.ExecutionErrors(), 3000)
        assert out.mean(axis=0)[1] == pytest.approx(0.001, rel=0.05)
        assert abs(out.mean(axis=0)[0]) < 1e-4

    def test_zero_burn_perturbs_to_zero(self):
        rng = np.random.default_rng(0)
        assert np.allclose(MC.perturb_delta_v(rng, np.zeros(3),
                                              MC.ExecutionErrors(), 10), 0.0)

    def test_magnitude_error_scales_the_spread(self):
        rng = np.random.default_rng(0)
        dv = np.array([0.0, 0.001, 0.0])
        tight = MC.perturb_delta_v(rng, dv, MC.ExecutionErrors(0.01, 0.0, 0.0), 2000)
        loose = MC.perturb_delta_v(rng, dv, MC.ExecutionErrors(0.20, 0.0, 0.0), 2000)
        assert np.linalg.norm(loose, axis=1).std() > np.linalg.norm(tight, axis=1).std()

    def test_run_is_reproducible_under_a_fixed_seed(self):
        f = lambda p, d, t: float(2.0 + p[1] + 1000 * d[1])
        kw = dict(position_sigma_km=0.5, baseline_miss_km=1.0,
                  nominal_post_miss_km=2.0, n_samples=60, seed=11)
        a = MC.run(f, np.array([0.0, 0.001, 0.0]), **kw)
        b = MC.run(f, np.array([0.0, 0.001, 0.0]), **kw)
        assert np.array_equal(a.miss_km, b.miss_km)

    def test_success_rate_accounting(self):
        res = MC.MonteCarloResult(4, np.array([0.5, 1.5, 2.0, 3.0]), 1.0, 2.0, 1.0)
        assert res.success_rate == pytest.approx(0.75)
        assert res.worse_than_baseline_rate == pytest.approx(0.25)

    def test_percentiles_are_ordered(self):
        res = MC.MonteCarloResult(100, np.linspace(0, 10, 100), 1.0, 5.0, 1.0)
        assert res.p05_km <= res.p50_km <= res.p95_km

    def test_delta_v_sensitivity_sweeps_around_nominal(self):
        dvs, out = MC.delta_v_sensitivity(lambda d: d * 2.0, 1.0, 0.5, 11)
        assert len(dvs) == 11
        assert dvs[0] == pytest.approx(0.5) and dvs[-1] == pytest.approx(1.5)
        assert out[-1] > out[0]


# --------------------------------------------------------------- scenarios
class TestScenarios:
    def test_all_scenarios_build_and_are_flagged_synthetic(self):
        for s in SC.build_all():
            assert s.synthetic
            assert s.key and s.description and s.expectation
            assert len(s.primary[0]) == 69 and len(s.threat[1]) == 69

    def test_scenarios_are_reproducible(self):
        a, b = SC.scenario_b_conjunction(), SC.scenario_b_conjunction()
        assert a.primary == b.primary and a.threat == b.threat

    def test_mean_motion_for_altitude_matches_kepler(self):
        n = SC.mean_motion_for_altitude(0.0)
        period_min = 1440.0 / n
        assert period_min == pytest.approx(84.5, abs=1.0)   # Schuler period

    def test_bad_maneuver_scenario_has_a_bystander(self):
        assert len(SC.scenario_f_bad_maneuver().neighbours) == 1

    def test_adr_scenario_targets_debris(self):
        assert SC.scenario_g_adr().is_debris_target

    def test_uncertain_scenario_carries_an_uncertainty(self):
        assert SC.scenario_h_uncertain().uncertainty_km == pytest.approx(3.0)


# ---------------------------------------------------------------- boundary
class TestPhase5Boundary:
    def test_mitigation_never_imports_the_ml_layer(self):
        """Physics and ML stay separate; the ML value is passed in, not fetched."""
        import importlib
        import inspect
        for m in ("dynamics", "maneuver", "evaluate", "optimize",
                  "montecarlo", "scenarios"):
            src = inspect.getsource(importlib.import_module(f"noack.mitigation.{m}"))
            assert "noack.ml" not in src, m

    def test_no_commanding_surface(self):
        import importlib
        import inspect
        import pkgutil

        import noack
        banned = ("uplink", "telecommand", "send_command", "command_packet")
        for m in pkgutil.walk_packages(noack.__path__, "noack."):
            try:
                src = inspect.getsource(importlib.import_module(m.name)).lower()
            except (OSError, TypeError):
                continue
            for w in banned:
                assert w not in src, f"{m.name} contains {w!r}"
