"""Baseline numerical tests for the NOACK orbital layer.

SDARC ships four test files totalling 0 bytes. These are the first tests in the
project, and they exist to pin the behaviours the Phase 1 audit found broken:
reference frames, time systems, and propagation validity.

Reference data is Vallado's published SGP4 verification case (object 00005 from
``sgp4-ver.tle``), which is the standard against which SGP4 implementations are
checked.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sgp4.api import Satrec

from noack.orbital import frames, timescales
from noack.orbital.frames import Frame, FrameMismatchError, StateVector
from noack.provenance import Provenance

# --------------------------------------------------------------------------
# Vallado SGP4 verification case, object 00005 (sgp4-ver.tle).
VALLADO_L1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
VALLADO_L2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
# Expected TEME state at tsince = 0.0 minutes (km, km/s).
VALLADO_R0 = np.array([7022.46529266, -1400.08296755, 0.03995155])
VALLADO_V0 = np.array([1.893841015, 6.405893759, 4.534807250])


# ============================================================ time systems
class TestTimescales:
    def test_julian_date_j2000(self):
        """J2000.0 is 2000-01-01 12:00:00 TT ~ JD 2451545.0."""
        jd, fr = timescales.julian_date(datetime(2000, 1, 1, 12, 0, 0,
                                                 tzinfo=timezone.utc))
        assert jd + fr == pytest.approx(2451545.0, abs=1e-9)

    def test_julian_date_rejects_naive(self):
        """Naive datetimes are the root of SDARC's time-system ambiguity."""
        with pytest.raises(ValueError, match="naive datetime"):
            timescales.julian_date(datetime(2025, 1, 16, 21, 19, 17))

    def test_julian_date_preserves_subseconds(self):
        """Sub-second precision survives in the fractional component.

        The (jd, fr) split exists precisely so that precision is not lost. The
        integer part is ~2.46e6, which leaves float64 roughly 1e-9 days
        (~86 us) of resolution — so the fraction must be compared on its own.
        """
        a = timescales.julian_date(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc))
        b = timescales.julian_date(datetime(2025, 1, 1, 0, 0, 0, 500_000,
                                            tzinfo=timezone.utc))
        assert a[0] == b[0], "same calendar day must share the integer part"
        assert (b[1] - a[1]) * 86400.0 == pytest.approx(0.5, abs=1e-9)

    def test_summing_jd_and_fr_loses_precision(self):
        """Documents WHY the split is kept: naive summation costs ~17 us.

        Harmless at SGP4's accuracy (0.13 mm at LEO speeds), but the habit of
        collapsing the pair is how sub-second precision quietly disappears.
        """
        a = timescales.julian_date(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc))
        b = timescales.julian_date(datetime(2025, 1, 1, 0, 0, 0, 500_000,
                                            tzinfo=timezone.utc))
        summed_error = abs(((b[0] + b[1]) - (a[0] + a[1])) * 86400.0 - 0.5)
        assert summed_error > 1e-6, "expected measurable loss when summing"
        assert summed_error < 1e-3, "loss should still be well under a millisecond"

    def test_gmst_advances_one_sidereal_day(self):
        """GMST advances 360.9856 deg per solar day."""
        t0 = datetime(2025, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
        g0 = timescales.gmst_at(t0)
        g1 = timescales.gmst_at(t0 + timedelta(days=1))
        advance = math.degrees((g1 - g0) % (2 * math.pi))
        assert advance == pytest.approx(360.9856 - 360.0, abs=1e-3)

    def test_gmst_in_range(self):
        for day in range(0, 365, 37):
            g = timescales.gmst_at(datetime(2025, 1, 1, tzinfo=timezone.utc)
                                   + timedelta(days=day))
            assert 0.0 <= g < 2 * math.pi

    def test_tle_epoch_parsing_post_2000(self):
        ep = timescales.parse_tle_epoch(VALLADO_L1)
        # 00179.78495062 -> year 2000, day 179.78495062
        assert ep.year == 2000
        expected = (datetime(2000, 1, 1, tzinfo=timezone.utc)
                    + timedelta(days=179.78495062 - 1))
        assert abs((ep - expected).total_seconds()) < 1e-3

    def test_tle_epoch_two_digit_year_convention(self):
        """57-99 -> 1957-1999. SDARC hardcodes '20'+yy and misplaces these."""
        line = "1 00005U 58002B   58179.78495062  .00000023  00000-0  28098-4 0  4753"
        assert timescales.parse_tle_epoch(line).year == 1958
        line99 = line.replace("58179", "99179")
        assert timescales.parse_tle_epoch(line99).year == 1999
        line00 = line.replace("58179", "00179")
        assert timescales.parse_tle_epoch(line00).year == 2000


# ================================================================== frames
class TestFrames:
    @staticmethod
    def _state(pos, vel, frame):
        return StateVector(
            position_km=np.asarray(pos, float),
            velocity_km_s=np.asarray(vel, float),
            frame=frame,
            provenance=Provenance(source="test", epoch=datetime(2025, 1, 1,
                                  tzinfo=timezone.utc), method="test",
                                  frame=frame.value),
        )

    def test_teme_ecef_roundtrip(self):
        r = np.array([7022.46529266, -1400.08296755, 0.03995155])
        v = np.array([1.893841015, 6.405893759, 4.534807250])
        g = 1.3345
        r2, v2 = frames.teme_to_ecef(r, v, g)
        r3, v3 = frames.ecef_to_teme(r2, v2, g)
        assert np.allclose(r, r3, atol=1e-9)
        assert np.allclose(v, v3, atol=1e-9)

    def test_rotation_preserves_radius(self):
        r = np.array([7022.465, -1400.083, 0.0399])
        r2, _ = frames.teme_to_ecef(r, None, 0.9876)
        assert np.linalg.norm(r2) == pytest.approx(np.linalg.norm(r), rel=1e-12)

    def test_zero_gmst_is_identity(self):
        r = np.array([1.0, 2.0, 3.0])
        r2, _ = frames.teme_to_ecef(r, None, 0.0)
        assert np.allclose(r, r2)

    def test_range_between_mismatched_frames_raises(self):
        """The guard that would have caught SDARC's central defect."""
        a = self._state([7000, 0, 0], [0, 7.5, 0], Frame.TEME)
        b = self._state([7000, 0, 0], [0, 7.5, 0], Frame.ECEF)
        with pytest.raises(FrameMismatchError):
            a.range_to(b)

    def test_range_within_same_frame_works(self):
        a = self._state([7000, 0, 0], [0, 7.5, 0], Frame.TEME)
        b = self._state([7003, 4, 0], [0, 7.5, 0], Frame.TEME)
        assert a.range_to(b) == pytest.approx(5.0)

    def test_provenance_frame_must_match_state_frame(self):
        with pytest.raises(ValueError, match="disagrees"):
            StateVector(
                position_km=np.zeros(3), velocity_km_s=np.zeros(3),
                frame=Frame.TEME,
                provenance=Provenance(source="t", epoch=datetime(2025, 1, 1,
                                      tzinfo=timezone.utc), method="t",
                                      frame="ECEF"),
            )

    def test_convert_records_provenance(self):
        s = self._state([7000, 0, 0], [0, 7.5, 0], Frame.TEME)
        c = frames.convert(s, Frame.ECEF, 0.5)
        assert c.frame is Frame.ECEF
        assert c.provenance.frame == "ECEF"
        assert any("TEME->ECEF" in n for n in c.provenance.notes)

    def test_gcrf_conversion_refuses_rather_than_approximates(self):
        s = self._state([7000, 0, 0], [0, 7.5, 0], Frame.TEME)
        with pytest.raises(NotImplementedError):
            frames.convert(s, Frame.GCRF, 0.5)

    def test_geodetic_to_ecef_equator_prime_meridian(self):
        r = frames.geodetic_to_ecef(0.0, 0.0, 0.0)
        assert r[0] == pytest.approx(6378.137, abs=1e-6)
        assert abs(r[1]) < 1e-9 and abs(r[2]) < 1e-9

    def test_geodetic_to_ecef_pole_uses_polar_radius(self):
        """WGS-84 polar radius 6356.752 km — SDARC's sphere gives 6371."""
        r = frames.geodetic_to_ecef(90.0, 0.0, 0.0)
        assert np.linalg.norm(r) == pytest.approx(6356.752, abs=1e-3)

    def test_frame_error_magnitude_matches_audit(self):
        """Regression pin for audit finding A1.

        A LEO object at 7000 km, differenced across an unapplied 76.4 deg GMST
        rotation, must show a multi-thousand-km error. If this ever shrinks,
        the rotation has been silently dropped somewhere.
        """
        r_teme = np.array([7000.0, 0.0, 0.0])
        gmst = math.radians(76.3808)
        r_ecef, _ = frames.teme_to_ecef(r_teme, None, gmst)
        err = float(np.linalg.norm(r_teme - r_ecef))
        assert err > 1000.0
        # Chord length for a rotation of theta about the axis: 2*R*sin(theta/2)
        expected = 2 * 7000.0 * math.sin(gmst / 2)
        assert err == pytest.approx(expected, rel=1e-9)


# ============================================================= propagation
class TestSgp4Reference:
    """Validate against Vallado's published verification vector."""

    def test_vallado_case_at_epoch(self):
        sat = Satrec.twoline2rv(VALLADO_L1, VALLADO_L2)
        e, r, v = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF)
        assert e == 0
        assert np.allclose(r, VALLADO_R0, atol=1e-6), f"r={r}"
        assert np.allclose(v, VALLADO_V0, atol=1e-8), f"v={v}"

    def test_our_julian_date_reproduces_sgp4_epoch(self):
        """Our timescale code must agree with sgp4's own epoch to sub-ms."""
        sat = Satrec.twoline2rv(VALLADO_L1, VALLADO_L2)
        epoch = timescales.parse_tle_epoch(VALLADO_L1)
        jd, fr = timescales.julian_date(epoch)
        delta_s = ((jd + fr) - (sat.jdsatepoch + sat.jdsatepochF)) * 86400.0
        assert abs(delta_s) < 1e-3, f"epoch disagreement {delta_s} s"

    def test_propagating_through_our_stack_matches_reference(self):
        """End-to-end: our epoch parse + JD conversion -> reference vector."""
        sat = Satrec.twoline2rv(VALLADO_L1, VALLADO_L2)
        jd, fr = timescales.julian_date(timescales.parse_tle_epoch(VALLADO_L1))
        e, r, v = sat.sgp4(jd, fr)
        assert e == 0
        assert np.linalg.norm(np.array(r) - VALLADO_R0) < 1e-3
        assert np.linalg.norm(np.array(v) - VALLADO_V0) < 1e-6
