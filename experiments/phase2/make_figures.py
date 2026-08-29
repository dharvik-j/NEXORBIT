"""PHASE 2 — model-analysis figures (brief §19).

Diagnostics for understanding and criticising the models, not the future
command centre. Every panel is produced from a real fitted model on held-out
data.

Outputs -> noack/outputs/figures/phase2_*.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from noack.data.tle import load
from noack.ml import anomaly as an
from noack.ml import dataset as ds_mod
from noack.ml import evaluation as ev
from noack.ml import maneuver as mv
from noack.ml import models as mdl
from noack.ml import splits as sp

SDARC_TLE = Path(r"C:\Users\Saimaithreya\gdg\sdarc\data\tle_data.txt")
OUT = Path(__file__).resolve().parents[2] / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260829

INK, RED, BLUE, ORANGE, GREEN, GREY, PURPLE = (
    "#12161f", "#c1121f", "#14213d", "#e07a00", "#2a9d5c", "#8b93a1", "#6a4c93")

LAYOUT = dict(template="plotly_white",
              font=dict(family="Inter, Segoe UI, sans-serif", size=12),
              margin=dict(l=70, r=40, t=95, b=60))


def save(fig, name, w=1250, h=520):
    fig.update_layout(**LAYOUT)
    fig.write_image(str(OUT / f"{name}.png"), width=w, height=h, scale=2)
    print(f"  {name}.png")


# ---------------------------------------------------------------- fig P1
def fig_dataset(data):
    y = data.y_km
    fig = make_subplots(
        rows=1, cols=3, horizontal_spacing=0.08,
        subplot_titles=("Target: residual magnitude", "Propagation interval",
                        "Samples by orbital regime"))

    logy = np.log10(y)
    c, e = np.histogram(logy, bins=70)
    fig.add_trace(go.Bar(x=10 ** ((e[:-1] + e[1:]) / 2), y=c, marker_color=BLUE,
                         opacity=0.85, width=np.diff(10 ** e), name="samples"),
                  row=1, col=1)
    fig.add_vline(x=float(np.median(y)), line=dict(color=ORANGE, width=2, dash="dash"),
                  annotation_text=f"median {np.median(y):.3f} km",
                  annotation_font_size=10, row=1, col=1)
    fig.add_vline(x=1.0, line=dict(color=RED, width=2),
                  annotation_text="SDARC's 1 km threshold",
                  annotation_position="top left", annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(type="log", title_text="TLE-to-TLE residual (km)", row=1, col=1)
    fig.update_yaxes(title_text="samples", row=1, col=1)

    fig.add_trace(go.Histogram(x=data.X[:, 1], nbinsx=60, marker_color=GREEN,
                               opacity=0.85, name="Δt"), row=1, col=2)
    fig.update_xaxes(title_text="Δt between element sets (days)", row=1, col=2)

    reg, cnt = np.unique(data.regime, return_counts=True)
    order = np.argsort(-cnt)
    fig.add_trace(go.Bar(x=reg[order], y=cnt[order], marker_color=PURPLE,
                         opacity=0.85, text=[f"{c:,}" for c in cnt[order]],
                         textposition="outside", textfont_size=10, name="regime"),
                  row=1, col=3)
    fig.update_yaxes(type="log", title_text="samples", row=1, col=3)

    fig.update_layout(showlegend=False, title=dict(text=(
        "<b>Track A dataset — TLE-to-TLE propagation consistency residuals</b><br>"
        f"<sup>n = {len(data):,} pairs from "
        f"{len(np.unique(data.norad_ids)):,} objects. The median residual "
        f"({np.median(y):.3f} km) is a third of the 1 km threshold SDARC screened "
        "against.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase2_01_dataset", w=1450, h=500)


# ---------------------------------------------------------------- fig P2
def fig_ladder(results):
    order = ["constant", "physical_power_law", "linear", "random_forest",
             "gradient_boost"]
    label = {"constant": "constant", "physical_power_law": "physics power law",
             "linear": "linear", "random_forest": "random forest",
             "gradient_boost": "gradient boosting"}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                        subplot_titles=("MAE — lower is better",
                                        "Typical factor error — 1.0 is perfect"))
    for i, (kind, colour) in enumerate([("grouped_by_object", BLUE),
                                        ("temporal", ORANGE)]):
        f = results[kind]
        fig.add_trace(go.Bar(x=[label[m] for m in order],
                             y=[f[m].mae_log for m in order],
                             marker_color=colour, opacity=0.9, name=kind,
                             text=[f"{f[m].mae_log:.3f}" for m in order],
                             textposition="outside", textfont_size=9),
                      row=1, col=1)
        fig.add_trace(go.Bar(x=[label[m] for m in order],
                             y=[f[m].factor_error_median for m in order],
                             marker_color=colour, opacity=0.9, name=kind,
                             showlegend=False,
                             text=[f"{f[m].factor_error_median:.2f}x" for m in order],
                             textposition="outside", textfont_size=9),
                      row=1, col=2)
    fig.update_yaxes(title_text="MAE (dex)", row=1, col=1)
    fig.update_yaxes(title_text="median factor error", row=1, col=2)
    fig.add_hline(y=1.0, line=dict(color=GREEN, width=2, dash="dot"), row=1, col=2)

    g = results["grouped_by_object"]
    imp = (g["physical_power_law"].mae_log - g["random_forest"].mae_log) \
        / g["physical_power_law"].mae_log
    fig.update_layout(barmode="group", title=dict(text=(
        "<b>Baseline ladder — does complexity buy anything? (brief §11)</b><br>"
        f"<sup>Random forest reduces MAE {imp:.0%} against the physics-only "
        "power law, on both split regimes. The physics baseline barely beats a "
        "constant, because Δt alone explains little here.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "phase2_02_model_ladder", w=1300, h=540)


# ---------------------------------------------------------------- fig P3
def fig_predictions(yte, pred, regimes):
    err = pred - yte
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.085,
                        subplot_titles=("Predicted vs actual",
                                        "Residual vs actual",
                                        "Error distribution"))
    idx = np.random.default_rng(0).choice(len(yte), min(4000, len(yte)), replace=False)
    fig.add_trace(go.Scattergl(x=yte[idx], y=pred[idx], mode="markers",
                               marker=dict(size=3, color=BLUE, opacity=0.3),
                               name="held-out sample"), row=1, col=1)
    lim = [min(yte.min(), pred.min()), max(yte.max(), pred.max())]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines",
                             line=dict(color=RED, width=2, dash="dash"),
                             name="perfect"), row=1, col=1)
    fig.update_xaxes(title_text="actual log10(residual/km)", row=1, col=1)
    fig.update_yaxes(title_text="predicted", row=1, col=1)

    fig.add_trace(go.Scattergl(x=yte[idx], y=err[idx], mode="markers",
                               marker=dict(size=3, color=PURPLE, opacity=0.3),
                               showlegend=False), row=1, col=2)
    fig.add_hline(y=0.0, line=dict(color=RED, width=2), row=1, col=2)
    fig.update_xaxes(title_text="actual log10(residual/km)", row=1, col=2)
    fig.update_yaxes(title_text="prediction − actual (dex)", row=1, col=2)

    fig.add_trace(go.Histogram(x=err, nbinsx=80, marker_color=GREEN, opacity=0.85,
                               showlegend=False), row=1, col=3)
    fig.add_vline(x=0.0, line=dict(color=RED, width=2), row=1, col=3)
    fig.update_xaxes(title_text="error (dex)", row=1, col=3)

    m = ev.evaluate(yte, pred)
    fig.update_layout(title=dict(text=(
        "<b>Track A — prediction quality on held-out objects</b><br>"
        f"<sup>Random forest, grouped split. MAE {m.mae_log:.3f} dex "
        f"({m.factor_error_median:.2f}x typical), R² {m.r2_log:+.3f}, "
        f"Spearman {m.spearman:+.3f}. Visible floor at low residuals is element-set "
        "fit noise, not model failure.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase2_03_predictions", w=1450, h=500)


# ---------------------------------------------------------------- fig P4
def fig_calibration(yte, lo, md, hi):
    inside = (yte >= lo) & (yte <= hi)
    width = hi - lo
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=("Interval coverage by predicted magnitude",
                                        "Interval width (sharpness)",
                                        "Where truth falls in the interval"))

    bins = np.quantile(md, np.linspace(0, 1, 11))
    centres, covs = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (md >= a) & (md < b)
        if m.sum() > 20:
            centres.append((a + b) / 2); covs.append(float(inside[m].mean()))
    fig.add_trace(go.Scatter(x=centres, y=covs, mode="lines+markers",
                             line=dict(color=BLUE, width=3), marker=dict(size=8),
                             name="empirical"), row=1, col=1)
    fig.add_hline(y=0.90, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text="nominal 90%", annotation_font_size=10, row=1, col=1)
    fig.update_xaxes(title_text="predicted log10(residual/km)", row=1, col=1)
    fig.update_yaxes(title_text="empirical coverage", range=[0.5, 1.0], row=1, col=1)

    fig.add_trace(go.Histogram(x=width, nbinsx=60, marker_color=ORANGE,
                               opacity=0.85, showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="interval width (dex)", row=1, col=2)

    pos = np.clip((yte - lo) / np.maximum(hi - lo, 1e-9), -0.5, 1.5)
    fig.add_trace(go.Histogram(x=pos, nbinsx=60, marker_color=PURPLE,
                               opacity=0.85, showlegend=False), row=1, col=3)
    for xv, lab in [(0.0, "lower"), (1.0, "upper")]:
        fig.add_vline(x=xv, line=dict(color=RED, width=2, dash="dash"),
                      annotation_text=lab, annotation_font_size=10, row=1, col=3)
    fig.update_xaxes(title_text="position of truth within interval", row=1, col=3)

    fig.update_layout(showlegend=False, title=dict(text=(
        "<b>Uncertainty calibration — 90% prediction interval (brief §13)</b><br>"
        f"<sup>Empirical coverage {inside.mean():.1%} against a nominal 90%: the "
        "intervals are too narrow. Reported as measured — this is a limitation "
        "Phase 3 must fix by recalibration, not a result to round up.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "phase2_04_calibration", w=1450, h=500)


# ---------------------------------------------------------------- fig P5
def fig_error_structure(data, split, yte, pred, model):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.10,
                        subplot_titles=("Error by orbital regime",
                                        "Residual grows with Δt",
                                        "Permutation importance"))

    by_reg = ev.error_by_group(yte, pred, data.regime[split.test])
    names = sorted(by_reg, key=lambda k: -by_reg[k].n)
    fig.add_trace(go.Bar(x=names, y=[by_reg[k].mae_log for k in names],
                         marker_color=BLUE, opacity=0.9,
                         text=[f"n={by_reg[k].n:,}" for k in names],
                         textposition="outside", textfont_size=9), row=1, col=1)
    fig.update_yaxes(title_text="MAE (dex)", row=1, col=1)

    dt = data.X[split.test, 1]
    edges = [0, 0.2, 0.35, 0.5, 0.7, 1.0, 7.0]
    xs, med, p90 = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (dt >= a) & (dt < b)
        if m.sum() > 30:
            xs.append((a + b) / 2)
            med.append(float(np.median(10 ** yte[m])))
            p90.append(float(np.percentile(10 ** yte[m], 90)))
    fig.add_trace(go.Scatter(x=xs, y=med, mode="lines+markers",
                             line=dict(color=BLUE, width=3), marker=dict(size=8),
                             name="median"), row=1, col=2)
    fig.add_trace(go.Scatter(x=xs, y=p90, mode="lines+markers",
                             line=dict(color=ORANGE, width=3, dash="dash"),
                             marker=dict(size=8), name="p90"), row=1, col=2)
    fig.update_xaxes(title_text="Δt (days)", row=1, col=2)
    fig.update_yaxes(type="log", title_text="actual residual (km)", row=1, col=2)

    imp = ev.permutation_importance(model, data.X[split.test], yte,
                                    data.feature_names, n_repeats=5, seed=SEED)[:9]
    imp = imp[::-1]
    fig.add_trace(go.Bar(y=[n for n, _, _ in imp], x=[d for _, d, _ in imp],
                         orientation="h", marker_color=GREEN, opacity=0.9,
                         showlegend=False), row=1, col=3)
    fig.update_xaxes(title_text="MAE degradation (dex)", row=1, col=3)

    fig.update_layout(title=dict(text=(
        "<b>Track A — error structure and what the model relies on</b><br>"
        "<sup>Propagation interval dominates, then orbital geometry, then drag "
        "terms — the physically expected ordering. GEO is hardest and has the "
        "fewest samples.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase2_05_error_structure", w=1450, h=520)


# ---------------------------------------------------------------- fig P6
def fig_anomaly(deltas, scores, flags):
    d_sma = np.array([d.d_sma_km for d in deltas])
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=("Δa asymmetry — the physical signal",
                                        "Isolation-forest score",
                                        "Detector agreement (precision@k)"))

    clip = np.clip(d_sma, -5, 5)
    fig.add_trace(go.Histogram(x=clip, nbinsx=100, marker_color=BLUE, opacity=0.85,
                               name="Δa"), row=1, col=1)
    fig.add_vline(x=an.DEFAULT_SMA_RISE_KM, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text="drag cannot explain →",
                  annotation_position="top right", annotation_font_size=10,
                  row=1, col=1)
    fig.update_xaxes(title_text="Δ semi-major axis (km, clipped ±5)", row=1, col=1)
    fig.update_yaxes(type="log", title_text="samples", row=1, col=1)

    fig.add_trace(go.Histogram(x=scores, nbinsx=80, marker_color=PURPLE,
                               opacity=0.85, showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="anomaly score (higher = rarer)", row=1, col=2)
    fig.update_yaxes(type="log", title_text="samples", row=1, col=2)

    z = an.statistical_scores(deltas)
    ks = [50, 100, 500, 1000]
    a_iso = an.ranking_agreement(scores, flags, ks)
    a_z = an.ranking_agreement(z, flags, ks)
    fig.add_trace(go.Scatter(x=ks, y=[a_z[f"precision@{k}"] for k in ks],
                             mode="lines+markers", line=dict(color=BLUE, width=3),
                             marker=dict(size=9), name="robust z (Δa rate)"),
                  row=1, col=3)
    fig.add_trace(go.Scatter(x=ks, y=[a_iso[f"precision@{k}"] for k in ks],
                             mode="lines+markers", line=dict(color=ORANGE, width=3),
                             marker=dict(size=9), name="isolation forest"),
                  row=1, col=3)
    fig.add_hline(y=float(flags.mean()), line=dict(color=GREY, width=2, dash="dot"),
                  annotation_text=f"base rate {flags.mean():.1%}",
                  annotation_font_size=10, row=1, col=3)
    fig.update_xaxes(type="log", title_text="k", row=1, col=3)
    fig.update_yaxes(title_text="precision@k vs physics rule", row=1, col=3)

    fig.update_layout(title=dict(text=(
        "<b>Track B — anomaly detection: the physics rule wins</b><br>"
        "<sup>Drag can only lower the semi-major axis, so a rise is unexplainable "
        "by drag. Isolation forest finds a different population — decaying and "
        "poorly-fitted objects — not manoeuvres.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase2_06_anomaly", w=1450, h=520)


# ---------------------------------------------------------------- fig P7
def fig_maneuver():
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.10,
                        subplot_titles=("Transfer ΔV: Hohmann vs bi-elliptic",
                                        "Plane change dominates the budget",
                                        "Avoidance ΔV vs warning time"))
    r1 = 7000.0
    ratios = np.linspace(3, 25, 60)
    h = [mv.hohmann(r1, r1 * r).delta_v_m_s for r in ratios]
    b = [mv.bielliptic(r1, r1 * r, r1 * r * 8).delta_v_m_s for r in ratios]
    fig.add_trace(go.Scatter(x=ratios, y=h, mode="lines", line=dict(color=BLUE, width=3),
                             name="Hohmann"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ratios, y=b, mode="lines", line=dict(color=ORANGE, width=3),
                             name="bi-elliptic"), row=1, col=1)
    fig.add_vline(x=11.94, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text="crossover 11.94", annotation_font_size=10,
                  row=1, col=1)
    fig.update_xaxes(title_text="radius ratio r₂/r₁", row=1, col=1)
    fig.update_yaxes(title_text="ΔV (m/s)", row=1, col=1)

    alts = np.linspace(50, 2000, 60)
    raise_dv = [mv.altitude_raise_from_alt(500, 500 + a).delta_v_m_s for a in alts]
    r_leo = mv.R_EARTH_KM + 500.0
    degs = np.linspace(0.1, 10, 60)
    plane_dv = [mv.plane_change(r_leo, d).delta_v_m_s for d in degs]
    fig.add_trace(go.Scatter(x=alts, y=raise_dv, mode="lines",
                             line=dict(color=GREEN, width=3),
                             name="altitude raise (km)"), row=1, col=2)
    fig.add_trace(go.Scatter(x=degs * 200, y=plane_dv, mode="lines",
                             line=dict(color=RED, width=3),
                             name="plane change (deg × 200)"), row=1, col=2)
    fig.update_xaxes(title_text="altitude raise (km)  /  inclination (deg × 200)",
                     row=1, col=2)
    fig.update_yaxes(title_text="ΔV (m/s)", row=1, col=2)

    hours = np.logspace(-0.5, 2, 60)
    dv = [mv.collision_avoidance_radial(1.0, r_leo, hh * 3600).delta_v_m_s * 1000
          for hh in hours]
    fig.add_trace(go.Scatter(x=hours, y=dv, mode="lines",
                             line=dict(color=PURPLE, width=3),
                             name="1 km separation"), row=1, col=3)
    fig.update_xaxes(type="log", title_text="warning time (hours)", row=1, col=3)
    fig.update_yaxes(type="log", title_text="ΔV (mm/s)", row=1, col=3)

    fig.update_layout(title=dict(text=(
        "<b>Track D — classical ΔV baselines (validated against published values)</b><br>"
        "<sup>Avoidance ΔV falls inversely with warning time: early, confident "
        "warning is worth more than a clever optimizer. That argues for Track A "
        "and Phase 4, not for RL.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase2_07_maneuver", w=1450, h=520)


def main():
    print("loading data…")
    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    sg = sp.grouped_split(data, seed=SEED)
    st = sp.temporal_split(data)

    print("figures:")
    fig_dataset(data)

    results = {}
    for split in (sg, st):
        Xtr, ytr = data.X[split.train], y[split.train]
        Xte, yte = data.X[split.test], y[split.test]
        fold = {}
        for name, model in mdl.build_registry(SEED).items():
            model.fit(Xtr, ytr)
            fold[name] = ev.evaluate(yte, model.predict(Xte))
        results[split.kind] = fold
    fig_ladder(results)

    Xtr, ytr = data.X[sg.train], y[sg.train]
    Xte, yte = data.X[sg.test], y[sg.test]
    rf = mdl.make_random_forest(SEED).fit(Xtr, ytr)
    pred = rf.predict(Xte)
    fig_predictions(yte, pred, data.regime[sg.test])

    q = mdl.QuantileEnsemble(seed=SEED).fit(Xtr, ytr)
    lo, md, hi = q.predict_interval(Xte)
    fig_calibration(yte, lo, md, hi)

    fig_error_structure(data, sg, yte, pred, rf)

    records, _ = load(SDARC_TLE)
    deltas = an.build_deltas(records)
    X = an.delta_matrix(deltas)
    flags = an.physics_flags(deltas)
    scores = an.IsolationDetector(seed=SEED).fit(X).score(X)
    fig_anomaly(deltas, scores, flags)

    fig_maneuver()
    print(f"\nfigures -> {OUT}")


if __name__ == "__main__":
    main()
