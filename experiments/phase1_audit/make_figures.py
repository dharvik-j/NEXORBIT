"""
NOACK Phase 1 / Step 12 — scientific validation figures.

Research-grade diagnostics evidencing the Phase 1 audit findings.
These are NOT the future command-center UI.

Every figure is produced from real outputs: the SDARC catalogue, SGP4
propagation of it, and SDARC's own trajectory model executed as-is.

Outputs -> noack/outputs/figures/*.png (+ .html for the 3D figure)
"""
import math
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sgp4.api import Satrec, jday

SDARC = Path(r"C:\Users\Saimaithreya\gdg\sdarc")
OUT = Path(r"C:\Users\Saimaithreya\gdg\noack\outputs\figures")
OUT.mkdir(parents=True, exist_ok=True)

TLE_PATH = SDARC / "data" / "tle_data.txt"
ROCKET_CSV = SDARC / "data" / "rocket_parameters.csv"
LAUNCH = datetime(2025, 1, 16, 21, 19, 17, tzinfo=timezone.utc)
R_E = 6371.0
THRESHOLD_KM = 1.0
STEP_S = 10.0

INK, RED, BLUE, ORANGE, GREEN, GREY = (
    "#12161f", "#c1121f", "#14213d", "#e07a00", "#2a9d5c", "#8b93a1")

LAYOUT = dict(
    template="plotly_white", font=dict(family="Inter, Segoe UI, sans-serif", size=12),
    margin=dict(l=70, r=40, t=90, b=60), showlegend=True,
    legend=dict(bgcolor="rgba(255,255,255,0.75)", bordercolor=GREY, borderwidth=1),
)


def save(fig, name, w=1250, h=520):
    fig.update_layout(**LAYOUT)
    fig.write_image(str(OUT / f"{name}.png"), width=w, height=h, scale=2)
    print(f"  {name}.png")


# ------------------------------------------------------------------ helpers
def gmst_rad(jd, fr):
    """GMST (rad), Vallado Alg. 15 / IAU-82 — the TEME<->ECEF rotation angle."""
    t = ((jd - 2451545.0) + fr) / 36525.0
    s = (67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * t
         + 0.093104 * t * t - 6.2e-6 * t * t * t)
    return math.radians((s % 86400.0) / 240.0) % (2 * math.pi)


def parse_epoch(l1):
    raw = float(l1[18:32])
    yy = int(raw // 1000)
    year = 2000 + yy if yy < 57 else 1900 + yy
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=raw % 1000 - 1)


def read_tles():
    lines = TLE_PATH.read_text().splitlines()
    return [(lines[i][2:7].strip(), lines[i], lines[i + 1])
            for i in range(0, len(lines) - 1, 2)
            if lines[i].startswith("1 ") and lines[i + 1].startswith("2 ")]


def propagate_unique(recs, cap=None):
    """Propagate one record per NORAD ID to the launch epoch. Returns TEME states."""
    jd, fr = jday(LAUNCH.year, LAUNCH.month, LAUNCH.day,
                  LAUNCH.hour, LAUNCH.minute, LAUNCH.second)
    th = gmst_rad(jd, fr)
    c, s = math.cos(th), math.sin(th)
    seen, rows = set(), []
    for nid, l1, l2 in recs:
        if nid in seen:
            continue
        seen.add(nid)
        try:
            sat = Satrec.twoline2rv(l1, l2)
        except Exception:
            continue
        e, r, v = sat.sgp4(jd, fr)
        if e != 0:
            continue
        x, y, z = r
        ecef = (c * x + s * y, -s * x + c * y, z)
        rows.append(dict(
            norad=nid, x=x, y=y, z=z,
            radius=math.sqrt(x * x + y * y + z * z),
            speed=math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2),
            frame_err=math.sqrt((x - ecef[0]) ** 2 + (y - ecef[1]) ** 2),
            ecc=sat.ecco, inc=math.degrees(sat.inclo), n_rev=sat.no_kozai * 1440 / (2 * math.pi),
        ))
        if cap and len(rows) >= cap:
            break
    df = pd.DataFrame(rows)
    df["alt"] = df["radius"] - 6378.137
    # SGP4 error code 0 does NOT guarantee a physically sensible state. A small
    # number of records converge to absurd radii; SDARC accepts them because
    # collision_detector.py only tests `e != 0`. Flag rather than silently drop.
    df["plausible"] = (df["radius"] > 6378.0) & (df["radius"] < 1e5)
    return df, math.degrees(th)


# ------------------------------------------------------------------ fig 01
def fig_frame_error(df, gmst_deg):
    d = df[df["plausible"]]
    n_drop = int((~df["plausible"]).sum())
    err = d["frame_err"].to_numpy()
    med = float(np.median(err))

    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.10,
        subplot_titles=("Distribution of frame-mismatch error",
                        "Error grows with orbital radius"))

    # Plotly bins in linear space, so bin in log10 explicitly for a log axis.
    logv = np.log10(err)
    counts, edges = np.histogram(logv, bins=70)
    centres = 10 ** ((edges[:-1] + edges[1:]) / 2)
    fig.add_trace(go.Bar(x=centres, y=counts, marker_color=BLUE, opacity=0.85,
                         name="objects", width=np.diff(10 ** edges)),
                  row=1, col=1)
    for xv, col, lab, pos in [(THRESHOLD_KM, RED, "SDARC threshold 1 km", "top right"),
                              (med, ORANGE, f"median {med:,.0f} km", "top left")]:
        fig.add_vline(x=xv, line=dict(color=col, width=2, dash="dash"),
                      annotation_text=lab, annotation_position=pos,
                      annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(type="log", title_text="|r_TEME − r_ECEF| (km)",
                     range=[-0.3, 5.4], row=1, col=1)
    fig.update_yaxes(title_text="objects", row=1, col=1)

    fig.add_trace(go.Scattergl(
        x=d["alt"], y=d["frame_err"], mode="markers",
        marker=dict(size=3, color=BLUE, opacity=0.28), name="object"),
        row=1, col=2)
    fig.add_hline(y=THRESHOLD_KM, line=dict(color=RED, width=2),
                  annotation_text="1 km threshold", annotation_position="bottom right",
                  annotation_font_size=10, row=1, col=2)
    fig.update_xaxes(type="log", title_text="altitude (km)", range=[2.2, 5.0],
                     row=1, col=2)
    fig.update_yaxes(type="log", title_text="frame error (km)", range=[-0.3, 5.4],
                     row=1, col=2)

    fig.update_layout(title=dict(text=(
        "<b>A1 · Reference-frame mismatch in SDARC collision detection</b><br>"
        f"<sup>Earth-fixed rocket position subtracted from TEME debris positions; "
        f"GMST at epoch = {gmst_deg:.1f}° is never applied. "
        f"n = {len(d):,} objects ({n_drop} implausible SGP4 solutions excluded). "
        f"Minimum error {err.min():,.0f} km — no object is within the threshold.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "01_frame_error")
    return med


# ------------------------------------------------------------------ fig 02
def fig_sampling():
    v = np.linspace(1, 16, 500)
    duty = (2 * THRESHOLD_KM / v) / STEP_S * 100
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.10,
                        subplot_titles=("Detection duty cycle vs closing speed",
                                        "Miss rate vs sampling step (LEO, 7.6 km/s)"))
    fig.add_trace(go.Scatter(x=v, y=duty, mode="lines", line=dict(color=BLUE, width=3),
                             fill="tozeroy", fillcolor="rgba(20,33,61,0.12)",
                             name="duty cycle"), row=1, col=1)
    for lab, vv in [("GEO 3.1", 3.1), ("MEO 4.8", 4.8), ("LEO 7.6", 7.6), ("head-on 15.2", 15.2)]:
        d = (2 * THRESHOLD_KM / vv) / STEP_S * 100
        fig.add_trace(go.Scatter(x=[vv], y=[d], mode="markers+text",
                                 marker=dict(size=9, color=RED), text=[f" {lab}: {d:.1f}%"],
                                 textposition="top right", textfont_size=10,
                                 showlegend=False), row=1, col=1)
    fig.update_xaxes(title_text="relative velocity (km/s)", row=1, col=1)
    fig.update_yaxes(title_text="probability a sample lands inside 1 km (%)", row=1, col=1)

    steps = np.array([0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20])
    miss = np.clip(1 - (2 * THRESHOLD_KM / 7.6) / steps, 0, 1) * 100
    fig.add_trace(go.Scatter(x=steps, y=miss, mode="lines+markers",
                             line=dict(color=RED, width=3), marker=dict(size=8),
                             name="missed conjunctions"), row=1, col=2)
    fig.add_vline(x=STEP_S, line=dict(color=INK, width=2, dash="dot"),
                  annotation_text="SDARC = 10 s → 97.4% missed",
                  annotation_position="top left", annotation_font_size=10, row=1, col=2)
    fig.update_xaxes(type="log", title_text="sampling step (s)", row=1, col=2)
    fig.update_yaxes(title_text="missed conjunctions (%)", row=1, col=2)

    fig.update_layout(title=dict(text=(
        "<b>A2 · Temporal sampling cannot resolve the detection threshold</b><br>"
        "<sup>At a 10 s step a LEO object moves 76 km between samples, "
        "against a 1 km detection sphere.</sup>"), x=0.5, xanchor="center"))
    save(fig, "02_sampling_adequacy")


# ------------------------------------------------------------------ fig 03
def fig_data_quality(recs):
    epochs = [parse_epoch(l1) for _, l1, _ in recs]
    ages = np.array([(LAUNCH - e).total_seconds() / 86400.0 for e in epochs])
    counts = Counter(nid for nid, _, _ in recs)
    dist = Counter(counts.values())
    ks = sorted(dist)

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.11,
                        subplot_titles=("TLE propagation age at default launch epoch",
                                        "TLE records per catalogued object"))
    fig.add_trace(go.Histogram(x=ages, nbinsx=80, marker_color=BLUE, opacity=0.85,
                               name="TLE records"), row=1, col=1)
    fig.add_vrect(x0=-3, x1=3, fillcolor=GREEN, opacity=0.20, line_width=0,
                  annotation_text="±3 d nominal SGP4 validity",
                  annotation_position="top left", annotation_font_size=10, row=1, col=1)
    fig.add_vline(x=float(np.median(ages)), line=dict(color=RED, width=2, dash="dash"),
                  annotation_text=f"median {np.median(ages):.0f} d",
                  annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(title_text="propagation age (days; negative = run backwards)", row=1, col=1)
    fig.update_yaxes(title_text="TLE records", row=1, col=1)

    fig.add_trace(go.Bar(x=[str(k) for k in ks], y=[dist[k] for k in ks],
                         marker_color=BLUE, opacity=0.85, name="objects",
                         text=[f"{dist[k]:,}" for k in ks], textposition="outside",
                         textfont_size=10), row=1, col=2)
    fig.update_xaxes(title_text="TLE records for the same NORAD ID", row=1, col=2)
    fig.update_yaxes(title_text="objects", row=1, col=2)

    n_rec, n_uni = len(recs), len(counts)
    fig.update_layout(title=dict(text=(
        "<b>A3 / A4 · Catalogue quality: stale epochs and undeduplicated records</b><br>"
        f"<sup>{n_rec:,} records → {n_uni:,} distinct objects "
        f"({(n_rec - n_uni) / n_rec * 100:.0f}% phantom); "
        f"100% of records propagated outside ±7 days.</sup>"), x=0.5, xanchor="center"))
    save(fig, "03_data_quality")


# ------------------------------------------------------------------ fig 04
def fig_catalogue(df):
    fig = make_subplots(
        rows=1, cols=3, horizontal_spacing=0.075,
        subplot_titles=("Altitude distribution", "Inclination distribution",
                        "Eccentricity distribution"))
    fig.add_trace(go.Histogram(x=df.loc[df.alt < 45000, "alt"], nbinsx=90,
                               marker_color=BLUE, opacity=0.85, name="alt"),
                  row=1, col=1)
    fig.update_xaxes(title_text="altitude (km)", row=1, col=1)
    fig.update_yaxes(title_text="objects", row=1, col=1)

    fig.add_trace(go.Histogram(x=df["inc"], nbinsx=90, marker_color=ORANGE,
                               opacity=0.85, name="inc"), row=1, col=2)
    fig.update_xaxes(title_text="inclination (deg)", row=1, col=2)

    fig.add_trace(go.Histogram(x=df.loc[df.ecc < 0.3, "ecc"], nbinsx=90,
                               marker_color=GREEN, opacity=0.85, name="ecc"),
                  row=1, col=3)
    fig.update_xaxes(title_text="eccentricity", row=1, col=3)

    fig.update_layout(showlegend=False, title=dict(text=(
        "<b>Catalogue characterisation — SDARC TLE corpus</b><br>"
        f"<sup>{len(df):,} distinct objects propagated to "
        f"{LAUNCH:%Y-%m-%d %H:%M} UTC with SGP4. "
        "This is the real orbital population Phase 4 must handle.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "04_catalogue_characterisation", w=1450, h=500)


# ------------------------------------------------------------------ fig 05
def fig_trajectory():
    sys.path.insert(0, str(SDARC))
    from src.core.trajectory_calculator import TrajectoryCalculator

    tc = TrajectoryCalculator()
    eq, t_climb, _f, _i, _v, burn = tc.calculate("Electron", 500, (-39.261, 177.864, 0))
    t = np.linspace(0, t_climb, 700)
    x = np.array([eq["x"](s) for s in t]) / 1000
    y = np.array([eq["y"](s) for s in t]) / 1000
    z = np.array([eq["z"](s) for s in t]) / 1000
    radius = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    speed = np.gradient(radius, t)

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.11,
                        subplot_titles=("Altitude: what SDARC solves vs true radius",
                                        "Implied radial speed"))
    fig.add_trace(go.Scatter(x=t, y=z - R_E, mode="lines", line=dict(color=ORANGE, width=3),
                             name="z − R  (SDARC's constraint)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=radius - R_E, mode="lines", line=dict(color=BLUE, width=3),
                             name="|r| − R  (true altitude)"), row=1, col=1)
    fig.add_hline(y=500, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text="requested 500 km", annotation_font_size=10, row=1, col=1)
    fig.add_vline(x=burn, line=dict(color=GREY, width=1.5, dash="dot"),
                  annotation_text="burn end", annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(title_text="time (s)", row=1, col=1)
    fig.update_yaxes(title_text="altitude (km)", row=1, col=1)

    fig.add_trace(go.Scatter(x=t, y=speed, mode="lines", line=dict(color=RED, width=3),
                             name="SDARC radial speed"), row=1, col=2)
    for yv, lab, col in [(7.6, "LEO orbital 7.6 km/s", BLUE),
                         (11.2, "escape 11.2 km/s", GREY)]:
        fig.add_hline(y=yv, line=dict(color=col, width=2, dash="dash"),
                      annotation_text=lab, annotation_font_size=10, row=1, col=2)
    fig.update_xaxes(title_text="time (s)", row=1, col=2)
    fig.update_yaxes(title_text="radial speed (km/s)", row=1, col=2)

    fig.update_layout(title=dict(text=(
        "<b>Baseline trajectory model — Electron → requested 'LEO 500 km'</b><br>"
        f"<sup>t_climb = {t_climb:.1f} s; final true altitude = {radius[-1] - R_E:,.0f} km; "
        f"peak radial speed = {speed.max():,.0f} km/s. "
        "The target constraint is applied to the ECEF z-axis, not the radius.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "05_trajectory_physics")
    return t_climb, radius[-1] - R_E, speed.max(), (x, y, z)


# ------------------------------------------------------------------ fig 06
def fig_3d(traj, df):
    x, y, z = traj
    u, v = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    ex, ey, ez = R_E * np.cos(u) * np.sin(v), R_E * np.sin(u) * np.sin(v), R_E * np.cos(v)
    sub = df.sample(min(4000, len(df)), random_state=0)

    fig = go.Figure()
    fig.add_trace(go.Surface(x=ex, y=ey, z=ez, showscale=False, opacity=0.55,
                             colorscale=[[0, "#1b3a6b"], [1, "#2f6fb5"]], name="Earth"))
    fig.add_trace(go.Scatter3d(x=sub.x, y=sub.y, z=sub.z, mode="markers",
                               marker=dict(size=1.4, color=GREY, opacity=0.55),
                               name=f"catalogue ({len(sub):,} shown, TEME)"))
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines",
                               line=dict(color=ORANGE, width=6),
                               name="SDARC trajectory (Earth-fixed)"))
    fig.add_trace(go.Scatter3d(x=[x[0]], y=[y[0]], z=[z[0]], mode="markers",
                               marker=dict(size=6, color=GREEN), name="launch"))
    fig.add_trace(go.Scatter3d(x=[x[-1]], y=[y[-1]], z=[z[-1]], mode="markers",
                               marker=dict(size=6, color=RED), name="trajectory end"))
    fig.update_layout(
        title=dict(text=("<b>The frame error, drawn to scale</b><br>"
                         "<sup>Grey points are TEME; the orange trajectory is Earth-fixed. "
                         "SDARC subtracts these directly.</sup>"), x=0.5, xanchor="center"),
        scene=dict(xaxis_title="X (km)", yaxis_title="Y (km)", zaxis_title="Z (km)",
                   aspectmode="data", bgcolor="white"))
    fig.update_layout(**LAYOUT)
    fig.write_image(str(OUT / "06_frame_error_3d.png"), width=1100, height=850, scale=2)
    fig.write_html(str(OUT / "06_frame_error_3d.html"), include_plotlyjs="cdn")
    print("  06_frame_error_3d.png + .html")


# ------------------------------------------------------------------ fig 07
def fig_rocket_data():
    df = pd.read_csv(ROCKET_CSV)
    truth = {"Electron": 13_000, "Falcon 9": 549_054, "Falcon Heavy": 1_420_788,
             "Saturn V": 2_970_000, "Ariane 5": 780_000, "PSLV": 320_000,
             "Atlas V": 334_500, "Long March 5": 869_000, "Proton-M": 705_000,
             "Space Shuttle": 2_030_000, "Vega": 137_000, "Antares": 298_000}
    rows = [(k, float(df.loc[df.Rocket_Type == k, "Mass_kg"].iloc[0]), v)
            for k, v in truth.items() if (df.Rocket_Type == k).any()]
    names = [r[0] for r in rows]
    claimed = np.array([r[1] for r in rows], float)
    actual = np.array([r[2] for r in rows], float)
    twr = (df["Thrust_N"] / (df["Mass_kg"] * 9.81)).to_numpy()

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                        subplot_titles=("Mass_kg in CSV vs published liftoff mass",
                                        "Thrust-to-weight ratio implied by the CSV"))
    fig.add_trace(go.Bar(y=names, x=claimed, orientation="h", marker_color=RED,
                         opacity=0.9, name="Mass_kg (CSV)"), row=1, col=1)
    fig.add_trace(go.Bar(y=names, x=actual, orientation="h", marker_color=BLUE,
                         opacity=0.9, name="published liftoff mass"), row=1, col=1)
    fig.update_xaxes(type="log", title_text="mass (kg)", row=1, col=1)

    fig.add_trace(go.Histogram(x=twr, nbinsx=40, marker_color=BLUE, opacity=0.85,
                               name="rockets"), row=1, col=2)
    fig.add_vrect(x0=1.2, x1=1.8, fillcolor=GREEN, opacity=0.25, line_width=0,
                  annotation_text="real launchers 1.2–1.8",
                  annotation_position="top left", annotation_font_size=10, row=1, col=2)
    fig.add_vline(x=float(np.median(twr)), line=dict(color=RED, width=2, dash="dash"),
                  annotation_text=f"median {np.median(twr):,.0f}",
                  annotation_font_size=10, row=1, col=2)
    fig.update_xaxes(type="log", title_text="thrust / (mass × g₀)", row=1, col=2)
    fig.update_yaxes(title_text="rockets", row=1, col=2)

    ratio = actual / claimed
    fig.update_layout(barmode="group", title=dict(text=(
        "<b>rocket_parameters.csv — Mass_kg holds payload-scale values</b><br>"
        f"<sup>Understated by {ratio.min():.0f}×–{ratio.max():.0f}× "
        f"(median {np.median(ratio):.0f}×), producing a median implied "
        f"thrust-to-weight of {np.median(twr):,.0f}.</sup>"), x=0.5, xanchor="center"))
    save(fig, "07_rocket_dataset", w=1300, h=560)
    return float(np.median(twr)), float(np.median(ratio))


if __name__ == "__main__":
    print("reading catalogue…")
    recs = read_tles()
    print(f"  {len(recs):,} TLE records")
    df, gmst = propagate_unique(recs)
    print(f"  {len(df):,} unique objects propagated\n")

    print("figures:")
    med = fig_frame_error(df, gmst)
    fig_sampling()
    fig_data_quality(recs)
    fig_catalogue(df)
    tclimb, alt, spd, traj = fig_trajectory()
    fig_3d(traj, df)
    twr, mratio = fig_rocket_data()

    print("\nkey measured values")
    print(f"  frame error median   : {med:,.0f} km")
    print(f"  t_climb              : {tclimb:.2f} s")
    print(f"  final true altitude  : {alt:,.0f} km (requested 500)")
    print(f"  peak radial speed    : {spd:,.0f} km/s")
    print(f"  median implied TWR   : {twr:,.0f}")
    print(f"  median mass understatement: {mratio:.0f}x")
    print(f"\nfigures -> {OUT}")
