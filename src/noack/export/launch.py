"""Kinematic ascent profile for the launch demonstration.

WHAT THIS IS, STATED PLAINLY
    A LAUNCH IS NOT ORBITAL MECHANICS. Powered ascent through an atmosphere
    involves thrust, staging, drag, steering and mass flow, none of which this
    project models or validates. What follows is a KINEMATIC PROFILE: a smooth
    path from a launch site to a known insertion state, shaped to look like an
    ascent, and it is labelled `simulated` and `kinematic` everywhere it appears.

    Phase 1 found the reference project's ascent physics claimed to be a rocket
    trajectory while producing 186 km/s average speeds and reaching "500 km" at
    5,611 km altitude. The lesson taken is not to build a better fake — it is to
    refuse to call this a trajectory model at all.

WHAT IS REAL ABOUT IT
    The END of the profile is exactly the SGP4 state of the demonstration
    satellite at insertion, so the handoff into the orbital phase is continuous
    and everything after insertion is canonical propagation. The launch site is
    a real geodetic coordinate converted through the Phase 1 frame module.

    The profile therefore interpolates between two real endpoints. Only the
    shape between them is invented, and that shape is a display choice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from noack.orbital.frames import geodetic_to_ecef
from noack.orbital.timescales import gmst_at

R_EARTH_KM = 6378.137


@dataclass(frozen=True, slots=True)
class LaunchSite:
    """A real launch site. Coordinates are published values."""

    name: str
    latitude_deg: float
    longitude_deg: float
    altitude_km: float = 0.0


#: Real sites, published coordinates. Used only to place the start of the
#: kinematic profile; nothing about the launch itself is claimed to be real.
SITES = {
    "KOUROU": LaunchSite("Guiana Space Centre, Kourou", 5.236, -52.768),
    "CANAVERAL": LaunchSite("Cape Canaveral SFS", 28.392, -80.608),
    "BAIKONUR": LaunchSite("Baikonur Cosmodrome", 45.964, 63.305),
    "VANDENBERG": LaunchSite("Vandenberg SFB", 34.742, -120.572),
    "SRIHARIKOTA": LaunchSite("Satish Dhawan Space Centre", 13.719, 80.230),
}


def site_position_teme_km(site: LaunchSite, when: datetime) -> np.ndarray:
    """Launch-site position in TEME at a given time.

    The site is fixed in the Earth-FIXED frame and the scene is in TEME, so the
    Earth-rotation angle must be applied. This is exactly the conversion Phase 1
    found missing in the reference project, where an Earth-fixed rocket position
    was differenced against TEME debris with a median error of 7,319 km.
    """
    ecef = geodetic_to_ecef(site.latitude_deg, site.longitude_deg,
                            site.altitude_km)
    theta = gmst_at(when)
    c, s = math.cos(theta), math.sin(theta)
    # ECEF -> TEME is a rotation about +Z by +GMST (the inverse of TEME -> ECEF).
    return np.array([c * ecef[0] - s * ecef[1],
                     s * ecef[0] + c * ecef[1],
                     ecef[2]])


def ascent_profile(site: LaunchSite, insertion_pos_km: np.ndarray,
                   insertion_vel_km_s: np.ndarray, t_insertion_s: float,
                   epoch: datetime, *, duration_s: float = 600.0,
                   samples: int = 90) -> tuple[np.ndarray, np.ndarray]:
    """A smooth kinematic path from the pad to the insertion state.

    Shape: a cubic Hermite in position, with the launch-site outward normal as
    the departure tangent and the actual orbital velocity as the arrival
    tangent. That gives a vertical rise that bends over into the orbital
    direction — the visual signature of a gravity turn — while guaranteeing the
    endpoint and its velocity direction match the canonical state exactly.

    Returns (times_s, positions_km). The times run from
    ``t_insertion_s - duration_s`` to ``t_insertion_s``.
    """
    if duration_s <= 0 or samples < 2:
        raise ValueError("duration must be positive and samples at least 2")

    t_start = t_insertion_s - duration_s
    pad = site_position_teme_km(site, epoch + timedelta(seconds=t_start))
    end = np.asarray(insertion_pos_km, dtype=np.float64)
    v_end = np.asarray(insertion_vel_km_s, dtype=np.float64)

    # Departure tangent: straight up from the pad, scaled so the early path is
    # dominated by the vertical rise.
    up = pad / np.linalg.norm(pad)
    m0 = up * (np.linalg.norm(end) - np.linalg.norm(pad)) * 2.2
    # Arrival tangent: the real orbital velocity over the profile duration.
    m1 = v_end * duration_s

    ts = np.linspace(0.0, 1.0, samples)
    pos = np.empty((samples, 3))
    for i, u in enumerate(ts):
        u2, u3 = u * u, u * u * u
        h00 = 2 * u3 - 3 * u2 + 1
        h10 = u3 - 2 * u2 + u
        h01 = -2 * u3 + 3 * u2
        h11 = u3 - u2
        pos[i] = h00 * pad + h10 * m0 + h01 * end + h11 * m1

    # Keep the INTERIOR of the path outside the planet. A Hermite can dip below
    # the surface between endpoints; clamping the radius is a display fix and is
    # honest about being one, because the profile is not a trajectory model
    # anyway. The equatorial radius is the conservative floor: it is the largest
    # surface radius, so a clamped point cannot end up underground at any
    # latitude.
    #
    # BOTH ENDPOINTS ARE EXEMPT, because both are real. The pad is a geodetic
    # position on the WGS84 ellipsoid, and the ellipsoid is BELOW the equatorial
    # radius everywhere off the equator — 5 km below at Cape Canaveral. Clamping
    # it to a spherical floor moved the profile off the actual launch site by
    # that much, which is the one thing about this profile that is supposed to be
    # exact. The insertion point is the canonical SGP4 state and must not move at
    # all.
    for i in range(1, samples - 1):
        r = float(np.linalg.norm(pos[i]))
        floor = R_EARTH_KM + 0.5 + (i / (samples - 1)) * 2.0
        if r < floor:
            pos[i] *= floor / r

    return t_start + ts * duration_s, pos


def altitude_series_km(positions_km: np.ndarray) -> np.ndarray:
    """Altitude above the reference sphere, for the ascent readout."""
    return np.linalg.norm(positions_km, axis=1) - R_EARTH_KM
