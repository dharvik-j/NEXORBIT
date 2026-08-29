"""Post-manoeuvre trajectory propagation.

THE PROBLEM THIS SOLVES, STATED PLAINLY
    SGP4 is a *mean-element* theory. It propagates a TLE, not an arbitrary
    Cartesian state. Once a burn changes the velocity there is no TLE describing
    the new orbit, so SGP4 cannot be called on the post-manoeuvre state.

    Three ways out, and why this one:

      (a) refit the post-burn state to a new TLE — lossy, and the fit error
          (kilometres) would swamp the manoeuvre effect (metres to km).
      (b) numerically integrate the post-burn state — accurate, but it is a
          SECOND propagator with a different force model, so the before/after
          comparison would partly measure the propagator change rather than the
          manoeuvre. The brief forbids exactly this (§4).
      (c) keep SGP4 as the only trajectory source and propagate the manoeuvre as
          a PERTURBATION about it.

    (c) is implemented. The post-manoeuvre trajectory is

        r_post(t) = r_sgp4(t) + R_rsw->eci(t) . Phi(t - t_burn) . dx

    where Phi is the Clohessy-Wiltshire state transition matrix. The nominal
    trajectory is still pure SGP4, so any measured difference is caused by the
    burn and nothing else. This is also standard practice in collision
    avoidance, where avoidance delta-v is small and the linear regime holds.

VALIDITY, AND HOW IT IS CHECKED
    CW assumes a near-circular reference orbit and a deviation small compared to
    the orbit radius. `validate_linearity` measures the error against a
    numerical two-body + J2 integration, which exists ONLY as a reference
    implementation for validation (permitted by the Phase 4 code-quality rule)
    and is never used to produce a result.

WHY THE ALONG-TRACK DIRECTION DOMINATES
    Fall out of the equations rather than assumption: an along-track impulse
    produces an along-track displacement with a SECULAR term, -3*dv*t, growing
    without bound. Radial and cross-track impulses produce only bounded
    oscillations at the orbital frequency. That is why avoidance manoeuvres are
    along-track, and Phase 5 measures it rather than assuming it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

MU_KM3_S2 = 398600.4418
R_EARTH_KM = 6378.137
J2 = 1.08262668e-3


def mean_motion_rad_s(radius_km: float) -> float:
    """Circular mean motion at a given radius."""
    if radius_km <= 0:
        raise ValueError("radius must be positive")
    return math.sqrt(MU_KM3_S2 / radius_km ** 3)


def rsw_rotation(position_km: np.ndarray,
                 velocity_km_s: np.ndarray) -> np.ndarray:
    """Rotation matrix whose COLUMNS are the RSW basis in inertial coordinates.

    Multiplying an RSW vector by this matrix gives the inertial vector; the
    transpose does the reverse. Keeping the direction explicit here is what
    stops the silent frame mixing Phase 1 found in the reference project.
    """
    r = np.asarray(position_km, dtype=np.float64)
    v = np.asarray(velocity_km_s, dtype=np.float64)
    rn = np.linalg.norm(r)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    if rn == 0.0 or hn == 0.0:
        raise ValueError("degenerate state: cannot form an RSW basis")
    R = r / rn
    W = h / hn
    S = np.cross(W, R)
    return np.column_stack([R, S, W])


def cw_state_transition(n: float, dt: float) -> np.ndarray:
    """Clohessy-Wiltshire 6x6 state transition matrix in the RSW frame.

    State ordering is [x, y, z, vx, vy, vz] with x radial, y along-track,
    z cross-track. Standard Hill/CW solution for a circular reference orbit.
    """
    if n <= 0:
        raise ValueError("mean motion must be positive")
    s, c = math.sin(n * dt), math.cos(n * dt)
    nt = n * dt

    phi = np.zeros((6, 6))
    # position from initial position
    phi[0, 0] = 4.0 - 3.0 * c
    phi[1, 0] = 6.0 * (s - nt)
    phi[1, 1] = 1.0
    phi[2, 2] = c
    # position from initial velocity
    phi[0, 3] = s / n
    phi[0, 4] = 2.0 * (1.0 - c) / n
    phi[1, 3] = -2.0 * (1.0 - c) / n
    phi[1, 4] = (4.0 * s - 3.0 * nt) / n
    phi[2, 5] = s / n
    # velocity from initial position
    phi[3, 0] = 3.0 * n * s
    phi[4, 0] = 6.0 * n * (c - 1.0)
    phi[5, 2] = -n * s
    # velocity from initial velocity
    phi[3, 3] = c
    phi[3, 4] = 2.0 * s
    phi[4, 3] = -2.0 * s
    phi[4, 4] = 4.0 * c - 3.0
    phi[5, 5] = c
    return phi


@dataclass(frozen=True, slots=True)
class Deviation:
    """A trajectory deviation caused by an impulsive burn.

    ``dv_rsw_km_s`` is the impulse in the RSW frame at ``t_burn_s`` seconds
    after the screening epoch. The deviation at any later time follows from the
    CW state transition matrix.
    """

    t_burn_s: float
    dv_rsw_km_s: np.ndarray
    mean_motion_rad_s: float

    def at(self, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        """(position, velocity) deviation in RSW at ``t_s``, both zero before the burn."""
        if t_s < self.t_burn_s:
            return np.zeros(3), np.zeros(3)
        dx = np.concatenate([np.zeros(3), np.asarray(self.dv_rsw_km_s, dtype=np.float64)])
        out = cw_state_transition(self.mean_motion_rad_s, t_s - self.t_burn_s) @ dx
        return out[:3], out[3:]

    def along_track_drift_km(self, t_s: float) -> float:
        """Signed along-track displacement — the term that actually separates objects."""
        return float(self.at(t_s)[0][1])


def apply_deviation(nominal_r_km: np.ndarray, nominal_v_km_s: np.ndarray,
                    deviation: Deviation, t_s: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Add a CW deviation to a nominal SGP4 state, in the inertial frame.

    THE ROTATION EPOCH MATTERS, AND IT IS THE CURRENT ONE.
        The CW solution is expressed in the local-vertical/local-horizontal
        frame that ROTATES WITH THE REFERENCE ORBIT. Its components at time t
        are therefore components in the frame as it is oriented at time t, so
        the conversion to inertial uses the RSW basis of the nominal state at t.

        Using the basis at the burn epoch instead leaves the deviation fixed in
        inertial space while the orbit rotates underneath it. Measured against a
        numerical integration that produces the right magnitude with a nearly
        reversed direction — a 178% vector error at one orbit — which is exactly
        the class of silent frame fault Phase 1 found in the reference project.
    """
    dr_rsw, dv_rsw = deviation.at(t_s)
    if not dr_rsw.any() and not dv_rsw.any():
        return np.asarray(nominal_r_km), np.asarray(nominal_v_km_s)
    rot = rsw_rotation(nominal_r_km, nominal_v_km_s)
    return (np.asarray(nominal_r_km) + rot @ dr_rsw,
            np.asarray(nominal_v_km_s) + rot @ dv_rsw)


# --------------------------------------------------------------------------
# Reference implementation — VALIDATION ONLY, never used to produce a result.
# --------------------------------------------------------------------------

def _accel_two_body_j2(r: np.ndarray) -> np.ndarray:
    """Two-body plus J2 acceleration. Reference model for validating CW."""
    x, y, z = r
    rn = float(np.linalg.norm(r))
    a_kep = -MU_KM3_S2 * r / rn ** 3
    k = 1.5 * J2 * MU_KM3_S2 * R_EARTH_KM ** 2 / rn ** 5
    zr2 = 5.0 * (z / rn) ** 2
    a_j2 = -k * np.array([x * (1.0 - zr2), y * (1.0 - zr2), z * (3.0 - zr2)])
    return a_kep + a_j2


def integrate_reference(r0_km: np.ndarray, v0_km_s: np.ndarray, t_s: float,
                        step_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """RK4 integration of two-body + J2. Validation reference only."""
    r = np.asarray(r0_km, dtype=np.float64).copy()
    v = np.asarray(v0_km_s, dtype=np.float64).copy()
    n = max(int(abs(t_s) / step_s), 1)
    h = t_s / n
    for _ in range(n):
        k1v, k1a = v, _accel_two_body_j2(r)
        k2v, k2a = v + 0.5 * h * k1a, _accel_two_body_j2(r + 0.5 * h * k1v)
        k3v, k3a = v + 0.5 * h * k2a, _accel_two_body_j2(r + 0.5 * h * k2v)
        k4v, k4a = v + h * k3a, _accel_two_body_j2(r + h * k3v)
        r = r + (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        v = v + (h / 6.0) * (k1a + 2 * k2a + 2 * k3a + k4a)
    return r, v


def validate_linearity(r0_km: np.ndarray, v0_km_s: np.ndarray,
                       dv_rsw_km_s: np.ndarray, horizon_s: float,
                       step_s: float = 1.0) -> dict[str, float]:
    """Compare the CW deviation with a numerically integrated one.

    Returns the absolute and relative disagreement, so the linear model's
    validity is measured for the actual delta-v and horizon in use rather than
    assumed.
    """
    rot = rsw_rotation(r0_km, v0_km_s)
    dv_eci = rot @ np.asarray(dv_rsw_km_s, dtype=np.float64)

    r_nom, v_nom = integrate_reference(r0_km, v0_km_s, horizon_s, step_s)
    r_pert, _v_pert = integrate_reference(r0_km, np.asarray(v0_km_s) + dv_eci,
                                          horizon_s, step_s)
    truth = r_pert - r_nom

    n = mean_motion_rad_s(float(np.linalg.norm(r0_km)))
    dev = Deviation(0.0, np.asarray(dv_rsw_km_s, dtype=np.float64), n)
    # Rotate with the basis of the NOMINAL state at the evaluation time: the CW
    # components rotate with the orbit (see apply_deviation).
    linear = rsw_rotation(r_nom, v_nom) @ dev.at(horizon_s)[0]

    err = float(np.linalg.norm(linear - truth))
    mag = float(np.linalg.norm(truth))
    return {"horizon_s": float(horizon_s),
            "dv_m_s": float(np.linalg.norm(dv_rsw_km_s) * 1000.0),
            "truth_km": mag, "linear_km": float(np.linalg.norm(linear)),
            "abs_error_km": err,
            "rel_error": err / mag if mag > 0 else float("nan")}
