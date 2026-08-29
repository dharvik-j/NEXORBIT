"""
NOACK Phase 1 — Step 11 baseline validation figures.

These are engineering/diagnostic plots that evidence the Phase 1 audit findings.
They are NOT the NOACK interface.

Outputs -> noack/outputs/figures/
"""
import math
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sgp4.api import Satrec, jday

SDARC = Path(r"C:\Users\Saimaithreya\gdg\sdarc")
OUT = Path(r"C:\Users\Saimaithreya\gdg\noack\outputs\figures")
OUT.mkdir(parents=True, exist_ok=True)

TLE_PATH = SDARC / "data" / "tle_data.txt"
ROCKET_CSV = SDARC / "data" / "rocket_parameters.csv"
LAUNCH = datetime(2025, 1, 16, 21, 19, 17, tzinfo=timezone.utc)
R_EARTH = 6371.0

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
})
RED, BLUE, ORANGE, GREY = "#c1121f", "#14213d", "#e07a00", "#6b7280"


def gmst_rad(jd, fr):
    tut1 = ((jd - 2451545.0) + fr) / 36525.0
    s = (67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * tut1
         + 0.093104 * tut1 ** 2 - 6.2e-6 * tut1 ** 3)
    return math.radians((s % 86400.0) / 240.0) % (2 * math.pi)


def parse_epoch(l1):
    raw = float(l1[18:32])
    yy = int(raw // 1000)
    year = 2000 + yy if yy < 57 else 1900 + yy
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=raw % 1000 - 1)


def read_tles():
    lines = TLE_PATH.read_text().splitlines()
    recs = []
    for i in range(0, len(lines) - 1, 2):
        l1, l2 = lines[i], lines[i + 1]
        if l1.startswith("1 ") and l2.startswith("2 "):
            recs.append((l1[2:7].strip(), l1, l2))
    return recs


# ---------------------------------------------------------------- figure 1
def fig_frame_error(recs):
    jd, fr = jday(LAUNCH.year, LAUNCH.month, LAUNCH.day,
                  LAUNCH.hour, LAUNCH.minute, LAUNCH.second)
    th = gmst_rad(jd, fr)
    c, s = math.cos(th), math.sin(th)

    err, alt, seen = [], [], set()
    for nid, l1, l2 in recs:
        if nid in seen:
            continue
        seen.add(nid)
        try:
            sat = Satrec.twoline2rv(l1, l2)
        except Exception:
            continue
        e, r, _ = sat.sgp4(jd, fr)
        if e != 0:
            continue
        x, y, z = r
        ecef = np.array([c * x + s * y, -s * x + c * y, z])
        err.append(np.linalg.norm(np.array(r) - ecef))
        alt.append(np.linalg.norm(r) - 6378.137)
        if len(err) >= 6000:
            break
    err, alt = np.array(err), np.array(alt)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.hist(err, bins=70, color=BLUE, alpha=0.85)
    a1.axvline(1.0, color=RED, lw=2, label="SDARC threshold = 1 km")
    a1.axvline(np.median(err), color=ORANGE, lw=2, ls="--",
               label=f"median = {np.median(err):,.0f} km")
    a1.set_xscale("log")
    a1.set_xlabel("|r_TEME − r_ECEF|  (km, log scale)")
    a1.set_ylabel("objects")
    a1.set_title("A1 · Frame-mismatch error per object", fontweight="bold")
    a1.legend(fontsize=8)

    a2.scatter(alt, err, s=3, alpha=0.25, color=BLUE, edgecolors="none")
    a2.axhline(1.0, color=RED, lw=2, label="SDARC threshold = 1 km")
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.set_xlabel("altitude (km)"); a2.set_ylabel("frame error (km)")
    a2.set_title("A1 · Error grows with orbital radius", fontweight="bold")
    a2.legend(fontsize=8)

    fig.suptitle("SDARC compares an Earth-FIXED rocket position against TEME debris positions",
                 fontsize=10.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(OUT / "01_frame_error.png", bbox_inches="tight")
    plt.close(fig)
    return float(np.median(err))


# ---------------------------------------------------------------- figure 2
def fig_sampling():
    step, thr = 10.0, 1.0
    v = np.linspace(1, 16, 400)
    duty = (2 * thr / v) / step * 100

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(v, duty, color=BLUE, lw=2)
    a1.fill_between(v, 0, duty, color=BLUE, alpha=0.15)
    for lbl, vv in [("GEO\n3.1", 3.1), ("MEO\n4.8", 4.8), ("LEO\n7.6", 7.6),
                    ("head-on\n15.2", 15.2)]:
        d = (2 * thr / vv) / step * 100
        a1.plot([vv], [d], "o", color=RED, ms=6)
        a1.annotate(f"{lbl} km/s\n{d:.1f}%", (vv, d), textcoords="offset points",
                    xytext=(6, 10), fontsize=7.5, color=RED)
    a1.set_xlabel("relative velocity (km/s)")
    a1.set_ylabel("detection duty cycle (%)")
    a1.set_title("A2 · Probability a sample lands inside the 1 km sphere",
                 fontweight="bold")

    steps = np.array([0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10])
    miss = np.clip(1 - (2 * thr / 7.6) / steps, 0, 1) * 100
    a2.plot(steps, miss, "o-", color=RED, lw=2, ms=5)
    a2.axvline(10.0, color=GREY, ls="--", lw=1.5)
    a2.annotate("SDARC = 10 s\n97.4% missed", (10, miss[-1]),
                textcoords="offset points", xytext=(-92, -6), fontsize=8,
                color=RED, fontweight="bold")
    a2.set_xscale("log")
    a2.set_xlabel("sampling step (s, log scale)")
    a2.set_ylabel("missed conjunctions (%)")
    a2.set_title("A2 · Miss rate vs sampling step (LEO, 7.6 km/s)",
                 fontweight="bold")

    fig.suptitle("A 10 s step cannot resolve a 1 km threshold: objects move 76 km between samples",
                 fontsize=10.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(OUT / "02_sampling_adequacy.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_data_quality(recs):
    epochs = np.array([parse_epoch(l1) for _, l1, _ in recs])
    ages = np.array([(LAUNCH - e).total_seconds() / 86400.0 for e in epochs])
    counts = Counter(nid for nid, _, _ in recs)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.hist(ages, bins=70, color=BLUE, alpha=0.85)
    a1.axvspan(-3, 3, color="green", alpha=0.18, label="±3 d nominal SGP4 validity")
    a1.axvline(np.median(ages), color=RED, lw=2, ls="--",
               label=f"median = {np.median(ages):.0f} d")
    a1.set_xlabel("propagation age at launch epoch (days; negative = backwards)")
    a1.set_ylabel("TLE records")
    a1.set_title("A3 · 100% of TLEs propagated outside validity", fontweight="bold")
    a1.legend(fontsize=8)

    dist = Counter(counts.values())
    ks = sorted(dist)
    a2.bar([str(k) for k in ks], [dist[k] for k in ks], color=BLUE, alpha=0.85)
    a2.set_xlabel("TLE records per NORAD ID")
    a2.set_ylabel("objects")
    n_rec, n_uni = len(recs), len(counts)
    a2.set_title(f"A4 · {n_rec:,} records → {n_uni:,} real objects "
                 f"({(n_rec-n_uni)/n_rec*100:.0f}% phantom)", fontweight="bold")

    fig.suptitle("Catalogue quality: stale epochs and undeduplicated records",
                 fontsize=10.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(OUT / "03_data_quality.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig_trajectory():
    """Reproduce SDARC's own trajectory model and show it is not physical."""
    sys.path.insert(0, str(SDARC))
    from src.core.trajectory_calculator import TrajectoryCalculator  # noqa: E402

    tc = TrajectoryCalculator()
    eq, t_climb, _f, _i, v_orbit, burn = tc.calculate("Electron", 500, (-39.261, 177.864, 0))

    t = np.linspace(0, t_climb, 600)
    x = np.array([eq["x"](v) for v in t]) / 1000
    y = np.array([eq["y"](v) for v in t]) / 1000
    z = np.array([eq["z"](v) for v in t]) / 1000
    radius = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    alt_true = radius - R_EARTH
    alt_z = z - R_EARTH
    speed = np.gradient(np.sqrt(x ** 2 + y ** 2 + z ** 2), t)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.5, 4.0))

    a1.plot(t, alt_z, color=ORANGE, lw=2, label="z − R  (what SDARC solves for)")
    a1.plot(t, alt_true, color=BLUE, lw=2, label="|r| − R  (true altitude)")
    a1.axhline(500, color=RED, ls="--", lw=1.5, label="requested 500 km")
    a1.axvline(burn, color=GREY, ls=":", lw=1.5)
    a1.annotate("burn end", (burn, a1.get_ylim()[1] * 0.45), fontsize=7.5, color=GREY)
    a1.set_xlabel("time (s)"); a1.set_ylabel("altitude (km)")
    a1.set_title("Target constraint applied to z only", fontweight="bold")
    a1.legend(fontsize=7.5)

    a2.plot(t, speed, color=RED, lw=2)
    a2.axhline(7.6, color=BLUE, ls="--", lw=1.5, label="LEO orbital 7.6 km/s")
    a2.axhline(11.2, color=GREY, ls=":", lw=1.5, label="escape 11.2 km/s")
    a2.set_xlabel("time (s)"); a2.set_ylabel("radial speed (km/s)")
    a2.set_title(f"Peak speed {speed.max():,.0f} km/s", fontweight="bold")
    a2.legend(fontsize=7.5)

    th = np.linspace(0, 2 * np.pi, 200)
    a3.plot(R_EARTH * np.cos(th), R_EARTH * np.sin(th), color=GREY, lw=1.5)
    a3.fill(R_EARTH * np.cos(th), R_EARTH * np.sin(th), color=GREY, alpha=0.15)
    a3.plot((R_EARTH + 500) * np.cos(th), (R_EARTH + 500) * np.sin(th),
            color=RED, ls="--", lw=1.2, label="500 km target shell")
    a3.plot(x, z, color=ORANGE, lw=2.2, label="SDARC trajectory (x–z)")
    a3.plot([x[0]], [z[0]], "o", color="green", ms=7, label="launch")
    a3.plot([x[-1]], [z[-1]], "o", color=RED, ms=7,
            label=f"end: {radius[-1]-R_EARTH:,.0f} km alt")
    a3.set_aspect("equal")
    a3.set_xlabel("x (km)"); a3.set_ylabel("z (km)")
    a3.set_title("Ascent geometry", fontweight="bold")
    a3.legend(fontsize=7)

    fig.suptitle(f"SDARC baseline trajectory — Electron → 'LEO 500 km' "
                 f"(t_climb = {t_climb:.1f} s, actual final altitude = {radius[-1]-R_EARTH:,.0f} km)",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "04_trajectory_physics.png", bbox_inches="tight")
    plt.close(fig)
    return t_climb, radius[-1] - R_EARTH, speed.max()


# ---------------------------------------------------------------- figure 5
def fig_rocket_data():
    df = pd.read_csv(ROCKET_CSV)
    # Published liftoff masses (kg) for cross-checking the Mass_kg column.
    truth = {"Electron": 13000, "Falcon 9": 549054, "Falcon Heavy": 1420788,
             "Saturn V": 2970000, "Ariane 5": 780000, "PSLV": 320000,
             "Atlas V": 334500, "Long March 5": 869000, "Proton-M": 705000,
             "Space Shuttle": 2030000}
    rows = [(k, float(df.loc[df.Rocket_Type == k, "Mass_kg"].iloc[0]), v)
            for k, v in truth.items() if (df.Rocket_Type == k).any()]
    names = [r[0] for r in rows]
    claimed = np.array([r[1] for r in rows])
    actual = np.array([r[2] for r in rows])
    ratio = actual / claimed

    twr = df["Thrust_N"] / (df["Mass_kg"] * 9.81)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    idx = np.arange(len(names))
    a1.barh(idx - 0.2, claimed, 0.4, color=RED, label="Mass_kg in CSV")
    a1.barh(idx + 0.2, actual, 0.4, color=BLUE, label="published liftoff mass")
    a1.set_yticks(idx); a1.set_yticklabels(names, fontsize=7.5)
    a1.set_xscale("log"); a1.set_xlabel("mass (kg, log scale)")
    a1.set_title(f"Mass_kg understated by {ratio.min():.0f}×–{ratio.max():.0f}×",
                 fontweight="bold")
    a1.legend(fontsize=8)

    a2.hist(twr, bins=30, color=BLUE, alpha=0.85)
    a2.axvline(1.0, color=GREY, ls=":", lw=1.5)
    a2.annotate("TWR = 1\n(hover)", (1.0, a2.get_ylim()[1] * 0.75),
                fontsize=7.5, color=GREY)
    a2.axvline(np.median(twr), color=RED, lw=2, ls="--",
               label=f"median = {np.median(twr):.0f}")
    a2.set_xlabel("thrust-to-weight ratio implied by CSV")
    a2.set_ylabel("rockets")
    a2.set_title("Implied TWR (real launchers: 1.2–1.8)", fontweight="bold")
    a2.legend(fontsize=8)

    fig.suptitle("rocket_parameters.csv — Mass_kg holds payload-scale values, "
                 "driving unphysical accelerations",
                 fontsize=10.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(OUT / "05_rocket_dataset.png", bbox_inches="tight")
    plt.close(fig)
    return float(np.median(twr))


if __name__ == "__main__":
    recs = read_tles()
    print(f"loaded {len(recs):,} TLE records")
    med = fig_frame_error(recs);      print(f"  01 frame error      median {med:,.0f} km")
    fig_sampling();                    print("  02 sampling")
    fig_data_quality(recs);            print("  03 data quality")
    tc, alt, sp = fig_trajectory();    print(f"  04 trajectory       t_climb {tc:.1f}s "
                                             f"final alt {alt:,.0f} km peak {sp:,.0f} km/s")
    twr = fig_rocket_data();           print(f"  05 rocket dataset   median TWR {twr:,.0f}")
    print(f"figures -> {OUT}")
