"""Solar direction — the missing piece for physically meaningful lighting.

WHY THIS EXISTS
    The scene lit the Earth with a hard-coded direction chosen because it made
    the terminator cross the visible disc. That is a lighting cue, and it was
    labelled as one, but it means the day/night boundary sat wherever looked
    best rather than where the Sun actually is. A day/night mode built on top of
    that would be a filter pretending to be physics.

    This computes the real thing.

ACCURACY, STATED
    The low-precision formulae from the Astronomical Almanac (the USNO
    "Approximate Solar Coordinates" algorithm). Better than 0.01 deg in ecliptic
    longitude over 1950-2050, which is far beyond what a rendered terminator can
    show. It neglects nutation and aberration and returns a direction in the
    true equator and equinox of date.

    That frame is treated as TEME here. TEME differs from the true equinox of
    date by the equation of the equinoxes, at most about 0.005 deg, and the
    Sun's own position uncertainty at this precision is larger. For lighting a
    globe the difference is not representable.

WHAT IT IS NOT
    Not an ephemeris for navigation, and nothing in the orbital pipeline
    consumes it. It affects illumination only, which is why an approximation
    good to a hundredth of a degree is the right amount of effort.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from noack.orbital.timescales import julian_date

#: Julian date of J2000.0.
J2000 = 2451545.0


def sun_direction_teme(when: datetime) -> np.ndarray:
    """Unit vector from Earth to the Sun, in TEME.

    Returns a 3-vector of unit length. See the module docstring for the accuracy
    this is and is not good for.
    """
    jd, fr = julian_date(when)
    n = (jd - J2000) + fr

    # Mean longitude and mean anomaly of the Sun, degrees.
    mean_longitude = (280.460 + 0.9856474 * n) % 360.0
    mean_anomaly = math.radians((357.528 + 0.9856003 * n) % 360.0)

    # Ecliptic longitude: the equation of the centre to second order. The Sun
    # has no meaningful ecliptic latitude at this precision.
    ecliptic_longitude = math.radians(
        mean_longitude
        + 1.915 * math.sin(mean_anomaly)
        + 0.020 * math.sin(2.0 * mean_anomaly)
    )
    obliquity = math.radians(23.439 - 0.0000004 * n)

    return np.array([
        math.cos(ecliptic_longitude),
        math.cos(obliquity) * math.sin(ecliptic_longitude),
        math.sin(obliquity) * math.sin(ecliptic_longitude),
    ])


def subsolar_point(when: datetime, gmst_rad: float) -> tuple[float, float]:
    """(latitude, longitude) in degrees of the point directly under the Sun.

    Useful as a check on the direction above: the subsolar latitude must track
    the seasons, running between the tropics over a year.
    """
    s = sun_direction_teme(when)
    lat = math.degrees(math.asin(max(-1.0, min(1.0, float(s[2])))))
    # TEME -> Earth-fixed is a rotation about +Z by -GMST.
    lon = math.degrees(math.atan2(float(s[1]), float(s[0])) - gmst_rad)
    return lat, (lon + 180.0) % 360.0 - 180.0
