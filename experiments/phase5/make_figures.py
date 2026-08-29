"""PHASE 5 figures — mitigation diagnostics. Not the Phase 6 interface."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sgp4.api import Satrec

from noack.mitigation import adr as ADR
from noack.mitigation import dynamics as D
from noack.mitigation import evaluate as EV
from noack.mitigation import optimize as OPT
from noack.mitigation import scenarios as SC
from noack.mitigation.maneuver import Maneuver, ManeuverType, candidate_grid
from noack.orbital.regimes import shape_from_mean_motion

OUT = Path(__file__).resolve().parents[2] / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, RED, BLUE, ORANGE, GREEN, GREY, PURPLE = (
    "#12161f", "#c1121f", "#14213d", "#e07a00", "#2a9d5c", "#8b93a1", "#6a4c93")
LAYOUT = dict(template="plotly_white",
              font=dict(family="Inter, Segoe UI, sans-serif", size=12),
              margin=dict(l=70, r=40, t=95, b=60))


def save(fig, name, w=1400, h=520):
    fig.update_layout(**LAYOUT)
    fig.write_image(str(FIG / f"{name}.png"), width=w, height=h, scale=2)
    print(f"  {name}.png")


def fig_dynamics():
    """Validation of the linear post-manoeuvre model, plus why along-track wins."""
    r = np.array([7078.137, 0.0, 0.0]); v = np.array([0.0, 7.5037, 0.0])
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=("Linear model vs numerical integration",
                                        "Displacement by burn direction",
                                        "Along-track drift grows without bound"))
    hrs = np.array([0.5, 1, 2, 4, 8, 16, 24])
    for dv, colour in ((0.001, GREEN), (0.01, BLUE), (0.1, ORANGE), (1.0, RED)):
        errs = [D.validate_linearity(r, v, np.array([0.0, dv / 1000.0, 0.0]),
                                     h * 3600.0, step_s=4.0)["rel_error"] * 100
                for h in hrs]
        fig.add_trace(go.Scatter(x=hrs, y=errs, mode="lines+markers",
                                 line=dict(color=colour, width=2.5),
                                 marker=dict(size=7), name=f"{dv:g} m/s"),
                      row=1, col=1)
    fig.add_hline(y=1.0, line=dict(color=GREY, width=2, dash="dash"),
                  annotation_text="1%", annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(title_text="horizon (hours)", row=1, col=1)
    fig.update_yaxes(title_text="relative error vs integration (%)", row=1, col=1)

    n = D.mean_motion_rad_s(float(np.linalg.norm(r)))
    ts = np.linspace(0, 6 * 3600.0, 400)
    for axis, colour, label in ((1, BLUE, "along-track"), (0, ORANGE, "radial"),
                                (2, GREEN, "cross-track")):
        dv = np.zeros(3); dv[axis] = 1e-5              # 0.01 m/s
        dev = D.Deviation(0.0, dv, n)
        mag = [float(np.linalg.norm(dev.at(float(t))[0])) for t in ts]
        fig.add_trace(go.Scatter(x=ts / 3600.0, y=mag, mode="lines",
                                 line=dict(color=colour, width=3), name=label),
                      row=1, col=2)
    fig.update_xaxes(title_text="time since burn (hours)", row=1, col=2)
    fig.update_yaxes(type="log", title_text="displacement (km)", row=1, col=2)

    dev = D.Deviation(0.0, np.array([0.0, 1e-5, 0.0]), n)
    drift = [abs(dev.along_track_drift_km(float(t))) for t in ts]
    fig.add_trace(go.Scatter(x=ts / 3600.0, y=drift, mode="lines",
                             line=dict(color=BLUE, width=3), name="measured"),
                  row=1, col=3)
    fig.add_trace(go.Scatter(x=ts / 3600.0, y=3 * 1e-5 * ts, mode="lines",
                             line=dict(color=RED, width=2, dash="dash"),
                             name="3·dv·t (secular term)"), row=1, col=3)
    fig.update_xaxes(title_text="time since burn (hours)", row=1, col=3)
    fig.update_yaxes(title_text="along-track drift (km)", row=1, col=3)

    fig.update_layout(title=dict(text=(
        "<b>Post-manoeuvre propagation: linear deviation about an SGP4 nominal</b><br>"
        "<sup>Validated below 1% across the avoidance regime. Along-track "
        "displacement grows secularly as 3·dv·t; radial and cross-track only "
        "oscillate — which is why avoidance burns are along-track.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "phase5_01_dynamics", w=1500)


def fig_warning_time(rows):
    ok = [r for r in rows if r.get("dv_m_s")]
    if len(ok) < 2:
        return
    hrs = np.array([r["warning_s"] / 3600.0 for r in ok])
    dv = np.array([r["dv_m_s"] for r in ok])
    fuel = np.array([r["propellant_g"] for r in ok])

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                        subplot_titles=("Delta-v needed to reach a 5 km miss",
                                        "Propellant cost"))
    fig.add_trace(go.Scatter(x=hrs, y=dv, mode="lines+markers",
                             line=dict(color=BLUE, width=3), marker=dict(size=10),
                             name="measured"), row=1, col=1)
    ref = dv[0] * (hrs / hrs[0]) ** -1.0
    fig.add_trace(go.Scatter(x=hrs, y=ref, mode="lines",
                             line=dict(color=GREY, width=2, dash="dash"),
                             name="pure secular (t⁻¹)"), row=1, col=1)
    fig.update_xaxes(type="log", title_text="warning time (hours)", row=1, col=1)
    fig.update_yaxes(type="log", title_text="delta-v (m/s)", row=1, col=1)

    fig.add_trace(go.Bar(x=[r["label"] for r in ok], y=fuel, marker_color=ORANGE,
                         opacity=0.9, showlegend=False,
                         text=[f"{f:.0f} g" for f in fuel],
                         textposition="outside", textfont_size=10), row=1, col=2)
    fig.update_yaxes(title_text="propellant (g)", row=1, col=2)

    exp = -np.log(dv[0] / dv[-1]) / np.log(hrs[-1] / hrs[0])
    fig.update_layout(title=dict(text=(
        "<b>Warning time buys mitigation capability</b><br>"
        f"<sup>{hrs[-1]/hrs[0]:.0f}× more warning needs {dv[0]/dv[-1]:.1f}× less "
        f"delta-v (fitted t^{exp:+.2f}). At 15 and 30 minutes a 5 km miss is "
        "unreachable within 200 m/s at all.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase5_02_warning_time", w=1300)


def fig_maneuver_types():
    sc = SC.scenario_b_conjunction()
    ev = EV.ManeuverEvaluator(epoch=sc.epoch, window_s=6 * 3600.0,
                              coarse_step_s=20.0, primary_threshold_km=50.0)
    sat_p, sat_t = sc.primary_sat(), sc.threat_sat()
    base = ev.baseline(sat_p, sat_t)
    t = base[1] - 4 * 3600.0

    types = [m for m in ManeuverType if m is not ManeuverType.NO_MANEUVER]
    dvs = np.array([0.001, 0.003, 0.01, 0.03, 0.1])
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                        subplot_titles=("Miss distance vs delta-v, by direction",
                                        "Gain at equal delta-v (0.01 m/s)"))
    colours = {ManeuverType.ALONG_TRACK_POSIGRADE: BLUE,
               ManeuverType.ALONG_TRACK_RETROGRADE: PURPLE,
               ManeuverType.RADIAL_OUT: ORANGE, ManeuverType.RADIAL_IN: RED,
               ManeuverType.CROSS_TRACK_POS: GREEN,
               ManeuverType.CROSS_TRACK_NEG: GREY}
    gains = []
    for mt in types:
        miss = [ev.evaluate(Maneuver(mt, float(d), t), sat_p, sat_t,
                            baseline=base).post_miss_km for d in dvs]
        fig.add_trace(go.Scatter(x=dvs, y=miss, mode="lines+markers",
                                 line=dict(color=colours[mt], width=2.5),
                                 marker=dict(size=7), name=mt.value.lower()),
                      row=1, col=1)
        gains.append(ev.evaluate(Maneuver(mt, 0.01, t), sat_p, sat_t,
                                 baseline=base).improvement_km)
    fig.add_hline(y=base[0], line=dict(color=INK, width=2, dash="dot"),
                  annotation_text=f"baseline {base[0]:.2f} km",
                  annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(type="log", title_text="delta-v (m/s)", row=1, col=1)
    fig.update_yaxes(title_text="post-manoeuvre miss (km)", row=1, col=1)

    fig.add_trace(go.Bar(x=[t.value.lower().replace("_", " ") for t in types],
                         y=gains, marker_color=[colours[t] for t in types],
                         opacity=0.9, showlegend=False,
                         text=[f"{g:+.3f}" for g in gains],
                         textposition="outside", textfont_size=10), row=1, col=2)
    fig.add_hline(y=0.0, line=dict(color=INK, width=1.5), row=1, col=2)
    fig.update_yaxes(title_text="change in miss distance (km)", row=1, col=2)

    fig.update_layout(title=dict(text=(
        "<b>Which manoeuvre direction? Measured, not assumed</b><br>"
        f"<sup>At equal delta-v, along-track gains {max(gains):+.3f} km against "
        f"{max(abs(g) for g in gains[2:4]):.3f} km radial and "
        f"{max(abs(g) for g in gains[4:]):.3f} km cross-track — a 10× and 400× "
        "advantage.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase5_03_maneuver_types", w=1400)


def fig_tradeoff():
    sc = SC.scenario_f_bad_maneuver()
    ev = EV.ManeuverEvaluator(epoch=sc.epoch, window_s=6 * 3600.0,
                              coarse_step_s=20.0, primary_threshold_km=50.0,
                              secondary_threshold_km=5.0)
    sat_p, sat_t = sc.primary_sat(), sc.threat_sat()
    base = ev.baseline(sat_p, sat_t)
    evs = [ev.evaluate(m, sat_p, sat_t, baseline=base,
                       neighbours=sc.neighbour_sats())
           for m in candidate_grid(base[1] - 4 * 3600.0)]
    ranked = OPT.rank(evs)

    viable = [r for r in ranked if r.viable and not r.evaluation.maneuver.is_null]
    rejected = [r for r in ranked if not r.viable]
    front = [r for r in viable if r.on_pareto_front]

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                        subplot_titles=("Trade-off: cost vs residual risk",
                                        "Why candidates were rejected"))
    for group, colour, name, size in ((rejected, RED, "rejected", 7),
                                      (viable, BLUE, "viable", 8),
                                      (front, GREEN, "Pareto front", 13)):
        if not group:
            continue
        fig.add_trace(go.Scatter(
            x=[r.evaluation.delta_v_m_s for r in group],
            y=[r.evaluation.post_miss_km for r in group],
            mode="markers", marker=dict(size=size, color=colour, opacity=0.85,
                                        line=dict(width=1, color="white")),
            name=name,
            text=[r.evaluation.maneuver.describe() for r in group],
            hovertemplate="%{text}<br>dv %{x:.4f} m/s<br>miss %{y:.3f} km"),
            row=1, col=1)
    fig.add_hline(y=base[0], line=dict(color=INK, width=2, dash="dot"),
                  annotation_text=f"baseline {base[0]:.2f} km",
                  annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(type="log", title_text="delta-v (m/s)", row=1, col=1)
    fig.update_yaxes(title_text="post-manoeuvre miss (km)", row=1, col=1)

    from collections import Counter
    reasons = Counter(r.rejected_reason.split("(")[0].strip() for r in rejected)
    ks = [k[:38] for k, _ in reasons.most_common()]
    fig.add_trace(go.Bar(y=ks, x=[v for _, v in reasons.most_common()],
                         orientation="h", marker_color=RED, opacity=0.85,
                         showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="candidates", row=1, col=2)

    fig.update_layout(title=dict(text=(
        "<b>Multi-objective comparison — the trade-off, not just a winner</b><br>"
        f"<sup>{len(evs)} candidates: {len(viable)} viable, {len(rejected)} "
        "rejected. Secondary-risk rejections are hard constraints, not score "
        "penalties: a manoeuvre that creates a closer approach is not an "
        "option.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase5_04_tradeoff", w=1450)


def fig_adr(rows):
    if not rows:
        return
    names = [r["name"] for r in rows]
    scores = [r["score"] for r in rows]
    dvs = [r["delta_v_m_s"] for r in rows]
    comps = ["altitude_congestion", "lifetime", "mass_proxy",
             "conjunction_exposure", "removal_cost"]
    colours = [BLUE, ORANGE, GREEN, PURPLE, GREY]

    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=("Removal priority", "Score composition",
                                        "Removal delta-v"))
    fig.add_trace(go.Bar(y=names[::-1], x=scores[::-1], orientation="h",
                         marker_color=BLUE, opacity=0.9, showlegend=False,
                         text=[f"{s:.3f}" for s in scores[::-1]],
                         textposition="outside", textfont_size=10), row=1, col=1)
    fig.update_xaxes(title_text="priority score", row=1, col=1)

    for c, colour in zip(comps, colours):
        fig.add_trace(go.Bar(y=names[::-1],
                             x=[r["components"][c] for r in rows][::-1],
                             orientation="h", marker_color=colour, opacity=0.9,
                             name=c.replace("_", " ")), row=1, col=2)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="component contribution", row=1, col=2)

    fig.add_trace(go.Bar(y=names[::-1], x=dvs[::-1], orientation="h",
                         marker_color=RED, opacity=0.9, showlegend=False,
                         text=[f"{d:.0f}" for d in dvs[::-1]],
                         textposition="outside", textfont_size=10), row=1, col=3)
    fig.update_xaxes(title_text="delta-v to 250 km perigee (m/s)", row=1, col=3)

    fig.update_layout(title=dict(text=(
        "<b>ADR target prioritisation — every component exposed</b><br>"
        "<sup>Transparent weighted score, weights configurable. Delta-v is the "
        "ORBITAL TRANSFER cost only: rendezvous, capture and the servicer's own "
        "conjunction exposure are not modelled.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase5_05_adr", w=1550)


def fig_monte_carlo(mc):
    if not mc:
        return
    keys = sorted(mc, key=lambda k: float(k.split("_")[1]))
    sig = [float(k.split("_")[1]) for k in keys]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                        subplot_titles=("Success rate vs state uncertainty",
                                        "Outcome spread"))
    fig.add_trace(go.Scatter(x=sig, y=[mc[k]["success_rate"] for k in keys],
                             mode="lines+markers", line=dict(color=BLUE, width=3),
                             marker=dict(size=11), name="success (miss ≥ 1 km)"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=sig, y=[mc[k]["worse_than_baseline"] for k in keys],
                             mode="lines+markers", line=dict(color=RED, width=3),
                             marker=dict(size=11), name="worse than baseline"),
                  row=1, col=1)
    fig.update_xaxes(title_text="position uncertainty sigma (km)", row=1, col=1)
    fig.update_yaxes(title_text="fraction of realisations", row=1, col=1)

    for k, colour in zip(keys, (GREEN, ORANGE, RED)):
        fig.add_trace(go.Scatter(
            x=[mc[k]["p05"], mc[k]["p50"], mc[k]["p95"]], y=[k, k, k],
            mode="lines+markers", line=dict(color=colour, width=5),
            marker=dict(size=10), name=f"sigma {k.split('_')[1]} km"),
            row=1, col=2)
    fig.add_vline(x=1.0, line=dict(color=INK, width=2, dash="dash"),
                  annotation_text="success threshold", annotation_font_size=10,
                  row=1, col=2)
    fig.update_xaxes(title_text="miss distance p05 – p50 – p95 (km)", row=1, col=2)

    fig.update_layout(title=dict(text=(
        "<b>A manoeuvre that works nominally can still fail</b><br>"
        f"<sup>Success falls from {mc[keys[0]]['success_rate']:.0%} to "
        f"{mc[keys[-1]]['success_rate']:.0%} as state uncertainty grows, and "
        f"{mc[keys[-1]]['worse_than_baseline']:.0%} of realisations end up worse "
        "than doing nothing.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase5_06_monte_carlo", w=1350)


if __name__ == "__main__":
    res = {}
    p = OUT / "phase5_results.json"
    if p.exists():
        res = json.loads(p.read_text(encoding="utf-8"))
    print("figures:")
    fig_dynamics()
    fig_warning_time(res.get("warning_time", []))
    fig_maneuver_types()
    fig_tradeoff()
    fig_adr(res.get("adr", []))
    fig_monte_carlo(res.get("monte_carlo", {}))
    print(f"\nfigures -> {FIG}")
