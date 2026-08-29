"""Time systems and sidereal time.

Phase 1 audit finding (orbital_audit.md, O-2): SDARC builds naive datetimes,
feeds them to ``sgp4.api.jday`` as if they were UTC, and never records which
time system is in play. It also drops sub-second precision entirely
(``timestamp.second`` is passed as an integer).

Scope note: at SGP4's own accuracy (kilometres) the UTC/UT1 difference (|DUT1|
< 0.9 s, ~0.4 km of Earth rotation at the equator) is small but not negligible
relative to a 1 km screening threshold. This module keeps UTC and UT1 distinct
so a future phase can supply real DUT1 without reworking call sites.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

# Seconds of UT1-UTC. Real values come from IERS Bulletin A. Phase 1 uses 0.0
# and records the assumption rather than hiding it.
DEFAULT_DUT1_S = 0.0

SECONDS_PER_DAY = 86400.0
JD_J2000 = 2451545.0


def _require_utc(t: datetime) -> datetime:
    if t.tzinfo is None:
        raise ValueError(
            "naive datetime rejected: pass a timezone-aware UTC datetime. "
            "SDARC's naive datetimes are the root of its time-system ambiguity."
        )
    return t.astimezone(timezone.utc)


def julian_date(t: datetime) -> tuple[float, float]:
    """UTC datetime -> (jd, fr) split, preserving sub-second precision.

    Returns the integer-ish Julian Date and the fractional day separately, which
    is the form ``sgp4`` wants and which avoids losing microseconds to float64
    rounding on a ~2.46e6 magnitude number.
    """
    t = _require_utc(t)
    y, m = t.year, t.month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    jd = (math.floor(365.25 * (y + 4716))
          + math.floor(30.6001 * (m + 1))
          + t.day + b - 1524.5)
    fr = (t.hour * 3600.0 + t.minute * 60.0 + t.second
          + t.microsecond * 1e-6) / SECONDS_PER_DAY
    return jd, fr


def julian_centuries_ut1(jd: float, fr: float, dut1_s: float = DEFAULT_DUT1_S) -> float:
    """Julian centuries of UT1 since J2000.0."""
    jd_ut1 = jd + fr + dut1_s / SECONDS_PER_DAY
    return (jd_ut1 - JD_J2000) / 36525.0


def gmst(jd: float, fr: float, dut1_s: float = DEFAULT_DUT1_S) -> float:
    """Greenwich Mean Sidereal Time in radians, [0, 2pi).

    IAU-82 / Vallado Algorithm 15 — the same model SGP4's TEME frame is
    defined against, so it is the correct rotation to pair with SGP4 output.

    This is the quantity SDARC omits entirely: ``collision_detector.py``
    subtracts an Earth-fixed vector from a TEME vector as though this angle
    were always zero.
    """
    t = julian_centuries_ut1(jd, fr, dut1_s)
    seconds = (67310.54841
               + (876600.0 * 3600.0 + 8640184.812866) * t
               + 0.093104 * t * t
               - 6.2e-6 * t * t * t)
    # 240 seconds of GMST per degree of rotation.
    degrees = (seconds % SECONDS_PER_DAY) / 240.0
    return math.radians(degrees) % (2.0 * math.pi)


def gmst_at(t: datetime, dut1_s: float = DEFAULT_DUT1_S) -> float:
    """GMST in radians directly from a timezone-aware UTC datetime."""
    jd, fr = julian_date(t)
    return gmst(jd, fr, dut1_s)


def parse_tle_epoch(line1: str) -> datetime:
    """TLE line 1 epoch field (columns 19-32, ``YYDDD.DDDDDDDD``) -> UTC.

    Uses the two-digit-year convention from the TLE format definition:
    57-99 -> 1957-1999, 00-56 -> 2000-2056.

    SDARC's version (``timestamp_selector.py:28``) hardcodes ``"20" + yy``,
    so every pre-2000 object silently lands in the wrong century.
    """
    field = line1[18:32]
    raw = float(field)
    yy = int(raw // 1000)
    year = 1900 + yy if yy >= 57 else 2000 + yy
    day_of_year = raw % 1000.0
    if not (1.0 <= day_of_year < 367.0):
        raise ValueError(f"TLE epoch day-of-year out of range: {day_of_year}")
    base = datetime(year, 1, 1, tzinfo=timezone.utc)
    return base + _days(day_of_year - 1.0)


def _days(d: float):
    from datetime import timedelta
    return timedelta(days=d)
