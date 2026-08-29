"""Freeze Phase 1-5 outputs into a bundle the 3D frontend can render.

ARCHITECTURAL RULE (Phase 6 brief §19, §23)
    The browser must NOT become a second orbital engine. So the backend exports
    PRECOMPUTED STATE SAMPLES and the frontend does nothing but interpolate
    between them for display.

    Every position in the bundle came from the canonical SGP4 engine, in TEME,
    at an explicit epoch. The frontend never propagates, never converts a frame,
    and never invents a coordinate.

    Linear interpolation between 60 s samples introduces a sagitta error of
    about 1 km at LEO radius - 0.015% of the orbit radius, invisible at the
    presentation camera scale, and it is display smoothing, not physics.

WHAT IS REAL AND WHAT IS SIMULATED
    Every object carries `simulated: true|false`. Real objects come from the
    Phase 4 CelesTrak catalogue with their provenance attached. The demo
    satellite and any fragments are simulated and say so. The frontend is
    required to show that distinction (brief §15).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sgp4.api import Satrec, SatrecArray

from noack.data.catalog import SpaceObject
from noack.orbital import regimes as rg
from noack.orbital.timescales import julian_date

SCHEMA_VERSION = "noack-scenario-v1"
R_EARTH_KM = 6378.137

MIN_RADIUS_KM = 6400.0
MAX_RADIUS_KM = 1e5

#: Earth's sidereal rotation rate. Exported so the frontend can orient the
#: globe against the inertial TEME frame the objects live in. Without this the
#: continents would be fixed in inertial space and every ground track wrong.
EARTH_ROTATION_RATE_RAD_S = 7.2921158553e-5


@dataclass
class TrackSet:
    """Sampled positions for a set of objects over a common time grid."""

    epochs_s: np.ndarray                 # (T,) seconds from scenario t0
    positions_km: np.ndarray             # (N, T, 3) TEME
    valid: np.ndarray                    # (N, T) bool
    ids: list[int]

    def to_float32(self) -> np.ndarray:
        """Flatten to the layout the frontend expects: object-major, then time."""
        out = np.nan_to_num(self.positions_km, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)


def sample_states(satrecs: Sequence[Satrec], t0: datetime,
                  duration_s: float, step_s: float) -> TrackSet:
    """Propagate a set of objects onto a uniform time grid, vectorised."""
    n_steps = int(duration_s / step_s) + 1
    offsets = np.arange(n_steps, dtype=np.float64) * step_s
    times = [t0 + timedelta(seconds=float(s)) for s in offsets]
    jd = np.array([julian_date(t)[0] for t in times])
    fr = np.array([julian_date(t)[1] for t in times])

    arr = SatrecArray(list(satrecs))
    err, pos, _vel = arr.sgp4(jd, fr)
    radii = np.linalg.norm(pos, axis=2)
    valid = ((err == 0) & np.isfinite(radii)
             & (radii > MIN_RADIUS_KM) & (radii < MAX_RADIUS_KM))
    return TrackSet(offsets, pos, valid, list(range(len(satrecs))))


def sample_one(sat: Satrec, t0: datetime, duration_s: float,
               step_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities for a single object on the grid."""
    n = int(duration_s / step_s) + 1
    offsets = np.arange(n, dtype=np.float64) * step_s
    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    for i, s in enumerate(offsets):
        jd, fr = julian_date(t0 + timedelta(seconds=float(s)))
        e, r, v = sat.sgp4(jd, fr)
        if e == 0 and np.all(np.isfinite(r)):
            pos[i] = r
            vel[i] = v
    return pos, vel


def object_record(obj: SpaceObject, shape: rg.OrbitShape,
                  now: datetime, simulated: bool = False,
                  state: Optional[tuple[float, float]] = None) -> dict:
    """Metadata for one object. Position is never stored here.

    ``state`` is an optional (altitude_km, speed_km_s) pair AT THE SCENARIO
    EPOCH, computed by the caller from the canonical engine. It is carried here
    rather than derived in the browser: differencing the exported position
    buffer would work, but it would make the presentation layer compute a
    physical quantity, which is exactly the boundary this architecture keeps.
    """
    extra = {}
    if state is not None:
        alt, speed = state
        extra = {"altitudeKm": None if not math.isfinite(alt) else round(alt, 3),
                 "speedKmS": None if not math.isfinite(speed) else round(speed, 5)}
    return {
        **extra,
        "noradId": obj.norad_id,
        "name": obj.name,
        "objectType": obj.object_type.value,
        "opsStatus": obj.ops_status.value,
        "regime": rg.classify(shape).value,
        "subClasses": sorted(s.value for s in rg.sub_classes(shape)),
        "perigeeAltKm": round(shape.perigee_alt_km, 2),
        "apogeeAltKm": round(shape.apogee_alt_km, 2),
        "inclinationDeg": round(shape.inclination_deg, 3),
        "eccentricity": round(shape.eccentricity, 6),
        "periodMin": round(shape.period_s / 60.0, 3),
        "epoch": obj.epoch.isoformat(),
        "ageDays": round(obj.age_days(now), 3),
        "freshness": obj.freshness(now).value,
        "source": obj.provenance.source,
        "sourceUrl": obj.provenance.source_url,
        "dataFormat": obj.provenance.data_format,
        "simulated": simulated,
    }


def trajectory_record(name: str, kind: str, positions_km: np.ndarray,
                      epochs_s: np.ndarray, colour: str,
                      simulated: bool = True, note: str = "") -> dict:
    """A polyline the frontend draws. Coordinates come from the engine."""
    ok = np.all(np.isfinite(positions_km), axis=1)
    pts = positions_km[ok]
    return {
        "name": name, "kind": kind, "colour": colour,
        "simulated": simulated, "note": note,
        "frame": "TEME", "count": int(pts.shape[0]),
        "epochsS": [round(float(t), 2) for t in epochs_s[ok]],
        "pointsKm": [[round(float(c), 3) for c in p] for p in pts],
    }


@dataclass
class ScenarioBundle:
    """Everything the frontend needs, with provenance intact."""

    manifest: dict
    objects: list[dict]
    tracks: TrackSet
    trajectories: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    mitigation: list[dict] = field(default_factory=list)
    timeline: list[dict] = field(default_factory=list)
    #: (n_fragment, n_time, 3) propagated fragment positions in TEME km, or
    #: None. Written as a binary sidecar for the same reason `states.f32` is:
    #: 120 fragments x 61 epochs is 22,000 numbers, and JSON would cost roughly
    #: three times the bytes to say the same thing less precisely.
    fragments: Optional[np.ndarray] = None

    def write(self, out_dir: Path) -> dict[str, int]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sizes: dict[str, int] = {}

        arr = self.tracks.to_float32()
        n_obj, n_t, _ = arr.shape
        (out_dir / "states.f32").write_bytes(arr.tobytes())
        sizes["states.f32"] = (out_dir / "states.f32").stat().st_size

        self.manifest.update({
            "schemaVersion": SCHEMA_VERSION,
            "earthRotationRateRadS": EARTH_ROTATION_RATE_RAD_S,
            "objectCount": n_obj,
            "epochCount": n_t,
            "stateLayout": "objectMajor:[object][epoch][xyz] float32 km TEME",
            "epochStepS": float(self.tracks.epochs_s[1] - self.tracks.epochs_s[0])
            if n_t > 1 else 0.0,
            "durationS": float(self.tracks.epochs_s[-1]) if n_t else 0.0,
        })

        if self.fragments is not None:
            frag = np.nan_to_num(np.asarray(self.fragments, dtype=np.float32),
                                 nan=0.0, posinf=0.0, neginf=0.0)
            (out_dir / "fragments.f32").write_bytes(frag.tobytes())
            sizes["fragments.f32"] = (out_dir / "fragments.f32").stat().st_size
            self.manifest.setdefault("cascadeResult", {}).update({
                "stateLayout":
                    "fragmentMajor:[fragment][epoch][xyz] float32 km TEME",
            })

        for name, payload in (("manifest.json", self.manifest),
                              ("objects.json", self.objects),
                              ("trajectories.json", self.trajectories),
                              ("events.json", self.events),
                              ("mitigation.json", self.mitigation),
                              ("timeline.json", self.timeline)):
            p = out_dir / name
            p.write_text(json.dumps(payload, separators=(",", ":")),
                         encoding="utf-8")
            sizes[name] = p.stat().st_size
        return sizes
