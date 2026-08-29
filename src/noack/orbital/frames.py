"""Reference frames, made explicit and type-enforced.

Phase 1 audit finding (orbital_audit.md, O-1) — the single most damaging defect
in the reference implementation:

    src/core/trajectory_calculator.py:31-33   builds an EARTH-FIXED position
    src/core/collision_detector.py:54         SGP4 returns a TEME position
    src/core/collision_detector.py:58         subtracts one from the other

Measured consequence: a median position error of 7,319 km against a 1.0 km
detection threshold, across 24,640 catalogue objects. Every object in the
catalogue exceeds the threshold from frame mismatch alone; the smallest error
observed was 64 km.

The design response here is not "remember to convert". It is to make an
unconverted subtraction impossible to express: a :class:`StateVector` carries
its :class:`Frame`, and differencing two states in different frames raises.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from ..provenance import Provenance


class Frame(str, Enum):
    """Reference frames this project distinguishes.

    TEME  — True Equator, Mean Equinox. What SGP4 outputs. Quasi-inertial.
    ECEF  — Earth-Centred Earth-Fixed (ITRF-like). Rotates with the planet.
    GCRF  — Geocentric Celestial Reference Frame (J2000-like). Inertial.

    GCRF is declared but not yet implemented: converting TEME->GCRF needs
    precession/nutation, which Phase 1 does not require. Attempting it raises
    rather than silently returning an approximation.
    """

    TEME = "TEME"
    ECEF = "ECEF"
    GCRF = "GCRF"


@dataclass(frozen=True, slots=True)
class StateVector:
    """A position/velocity pair that knows its own frame and epoch.

    Units are kilometres and kilometres per second throughout this package.
    SDARC mixed metres and kilometres across module boundaries
    (``collision_detector.py:57-58`` converts twice in three lines); fixing the
    unit convention at the type boundary removes that class of error.
    """

    position_km: np.ndarray
    velocity_km_s: np.ndarray
    frame: Frame
    provenance: Provenance

    def __post_init__(self) -> None:
        for name, v in (("position_km", self.position_km),
                        ("velocity_km_s", self.velocity_km_s)):
            if v.shape != (3,):
                raise ValueError(f"{name} must have shape (3,), got {v.shape}")
        if self.provenance.frame != self.frame.value:
            raise ValueError(
                f"provenance.frame={self.provenance.frame!r} disagrees with "
                f"state frame={self.frame.value!r}"
            )

    @property
    def radius_km(self) -> float:
        return float(np.linalg.norm(self.position_km))

    @property
    def speed_km_s(self) -> float:
        return float(np.linalg.norm(self.velocity_km_s))

    def range_to(self, other: "StateVector") -> float:
        """Distance to another state, in km.

        Raises if the frames differ. This is the guard that would have caught
        SDARC's central defect at the first call site.
        """
        if self.frame is not other.frame:
            raise FrameMismatchError(
                f"cannot compute a range between {self.frame.value} and "
                f"{other.frame.value} states: convert to a common frame first. "
                f"Subtracting these directly is the SDARC defect that produced "
                f"a median 7,319 km error against a 1 km threshold."
            )
        return float(np.linalg.norm(self.position_km - other.position_km))


class FrameMismatchError(ValueError):
    """Raised when vectors in different reference frames would be combined."""


def _rotation_z(theta: float) -> np.ndarray:
    """Rotation about +Z by ``theta`` radians (rotates the frame, not the vector)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s, 0.0],
                     [-s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def teme_to_ecef(position_km: np.ndarray,
                 velocity_km_s: Optional[np.ndarray],
                 gmst_rad: float,
                 omega_earth_rad_s: float = 7.292115146706979e-5):
    """Rotate TEME -> ECEF about the polar axis by GMST.

    Polar motion is neglected (sub-metre at these accuracies) and recorded as an
    assumption rather than omitted silently.

    The velocity transform includes the transport term ``-omega x r_ecef``;
    dropping it is a common error that produces a ~0.46 km/s velocity bias at
    LEO — which matters for relative-velocity and TCA work in Phase 4.
    """
    rot = _rotation_z(gmst_rad)
    r_ecef = rot @ position_km
    if velocity_km_s is None:
        return r_ecef, None
    omega = np.array([0.0, 0.0, omega_earth_rad_s])
    v_ecef = rot @ velocity_km_s - np.cross(omega, r_ecef)
    return r_ecef, v_ecef


def ecef_to_teme(position_km: np.ndarray,
                 velocity_km_s: Optional[np.ndarray],
                 gmst_rad: float,
                 omega_earth_rad_s: float = 7.292115146706979e-5):
    """Inverse of :func:`teme_to_ecef`."""
    rot = _rotation_z(-gmst_rad)
    r_teme = rot @ position_km
    if velocity_km_s is None:
        return r_teme, None
    omega = np.array([0.0, 0.0, omega_earth_rad_s])
    v_teme = rot @ (velocity_km_s + np.cross(omega, position_km))
    return r_teme, v_teme


def convert(state: StateVector, target: Frame, gmst_rad: float) -> StateVector:
    """Convert a :class:`StateVector` into ``target``.

    Raises :class:`NotImplementedError` for GCRF rather than approximating it.
    """
    if state.frame is target:
        return state

    pair = (state.frame, target)
    if pair == (Frame.TEME, Frame.ECEF):
        r, v = teme_to_ecef(state.position_km, state.velocity_km_s, gmst_rad)
    elif pair == (Frame.ECEF, Frame.TEME):
        r, v = ecef_to_teme(state.position_km, state.velocity_km_s, gmst_rad)
    else:
        raise NotImplementedError(
            f"{state.frame.value} -> {target.value} is not implemented. "
            "TEME<->GCRF requires precession and nutation; Phase 1 does not "
            "need it, and returning an approximation unlabelled would repeat "
            "the reference implementation's central mistake."
        )

    prov = state.provenance.with_note(
        f"converted {state.frame.value}->{target.value} "
        f"with GMST={math.degrees(gmst_rad):.6f} deg; polar motion neglected"
    )
    return StateVector(
        position_km=r, velocity_km_s=v, frame=target,
        provenance=Provenance(
            source=prov.source, epoch=prov.epoch, method=prov.method,
            frame=target.value, time_system=prov.time_system,
            data_version=prov.data_version, model_version=prov.model_version,
            notes=prov.notes,
        ),
    )


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_km: float = 0.0,
                     a_km: float = 6378.137, f: float = 1.0 / 298.257223563):
    """Geodetic latitude/longitude/altitude -> ECEF position (km), WGS-84.

    SDARC (``trajectory_calculator.py:31-33``) uses a *spherical* Earth of
    radius 6371 km for this, then compares the result against SGP4 output built
    on WGS-72's 6378.135 km equatorial radius. That inconsistency alone is
    worth up to ~21 km at the poles, before the frame error is considered.
    """
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    e2 = f * (2.0 - f)
    sin_lat = math.sin(lat)
    n = a_km / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    x = (n + alt_km) * math.cos(lat) * math.cos(lon)
    y = (n + alt_km) * math.cos(lat) * math.sin(lon)
    z = (n * (1.0 - e2) + alt_km) * sin_lat
    return np.array([x, y, z])
