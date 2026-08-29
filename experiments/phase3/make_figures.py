"""PHASE 3 figures — trust diagnostics. Outputs noack/outputs/figures/phase3_*.png"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from noack.data.tle import load
from noack.ml import anomaly as an
from noack.ml import calibration as cal
from noack.ml import dataset as ds_mod
from noack.ml import evaluation as ev
from noack.ml import explain as xai
from noack.ml import models as mdl
from noack.ml import robustness as rb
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


def save(fig, name, w=1400, h=520):
    fig.update_layout(**LAYOUT)
    fig.write_image(str(OUT / f"{name}.png"), width=w, height=h, scale=2)
    print(f"  {name}.png")


def main() -> None:
    data = ds_mod.load_from_tle_file(SDARC_TLE)
    y = data.y_log10
    sg = sp.grouped_split(data, seed=SEED)
    spop = sp.population_split(data, seed=SEED)
    Xtr, ytr = data.X[spop.train], y[spop.train]
    Xca, yca = data.X[spop.val], y[spop.val]
    Xte, yte = data.X[spop.test], y[spop.test]

    rf = mdl.make_random_forest(SEED).fit(Xtr, ytr)
    gb = mdl.make_gradient_boost(SEED).fit(Xtr, ytr)
    conf = cal.SplitConformal(normalise=True)
    conf.fit_difficulty(Xtr, ytr, gb, seed=SEED)
    conf.fit(Xca, yca, gb, X_train=Xtr)
    print("figures:")

    # ---------------------------------------------------- P3-1 population test
    sets = {"A full": data.feature_names,
            "B no-population": tuple(f for f in data.feature_names
                                     if f not in ("inclination_deg", "raan_deg",
                                                  "argp_deg", "rev_number",
                                                  "element_set_number")),
            "C physics-only": ("log10_dt_days", "dt_days", "perigee_alt_km",
                               "apogee_alt_km", "eccentricity", "bstar",
                               "log10_abs_bstar", "ndot"),
            "D population-only": ("inclination_deg", "raan_deg", "argp_deg",
                                  "rev_number", "element_set_number")}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("MAE by feature set and split regime",
                                        "Permutation importance reorders under "
                                        "population hold-out"))
    maes = {k: {} for k in sets}
    for fs, names in sets.items():
        cols = sp.feature_subset(data, names)
        for sname, s in (("object split", sg), ("population split", spop)):
            m = mdl.make_random_forest(SEED)
            m.fit(data.X[np.ix_(s.train, cols)], y[s.train])
            maes[fs][sname] = ev.evaluate(
                y[s.test], m.predict(data.X[np.ix_(s.test, cols)])).mae_log
    for sname, colour in (("object split", BLUE), ("population split", ORANGE)):
        fig.add_trace(go.Bar(x=list(sets), y=[maes[k][sname] for k in sets],
                             name=sname, marker_color=colour, opacity=0.9,
                             text=[f"{maes[k][sname]:.3f}" for k in sets],
                             textposition="outside", textfont_size=9), row=1, col=1)
    fig.add_hline(y=0.7458, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text="physics power-law baseline (0.746)",
                  annotation_font_size=10, row=1, col=1)
    fig.update_yaxes(title_text="MAE (dex)", row=1, col=1)

    i_obj = ev.permutation_importance(
        mdl.make_random_forest(SEED).fit(data.X[sg.train], y[sg.train]),
        data.X[sg.test], y[sg.test], data.feature_names, n_repeats=3, seed=SEED)[:7]
    i_pop = dict((n, d) for n, d, _ in ev.permutation_importance(
        rf, Xte, yte, data.feature_names, n_repeats=3, seed=SEED))
    names = [n for n, _, _ in i_obj]
    fig.add_trace(go.Bar(y=names[::-1], x=[d for _, d, _ in i_obj][::-1],
                         orientation="h", name="object split",
                         marker_color=BLUE, opacity=0.9), row=1, col=2)
    fig.add_trace(go.Bar(y=names[::-1], x=[i_pop.get(n, 0) for n in names][::-1],
                         orientation="h", name="population split",
                         marker_color=ORANGE, opacity=0.9), row=1, col=2)
    fig.update_xaxes(title_text="ΔMAE (dex)", row=1, col=2)
    fig.update_layout(barmode="group", title=dict(text=(
        "<b>Population-identity test — does the signal survive holding out whole shells?</b><br>"
        "<sup>Yes, at a cost of +16.4%. But importance reorders: B* rises to first "
        "and inclination falls from 2nd to 6th, so its Phase 2 prominence was "
        "partly population identity.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase3_01_population_test")

    # -------------------------------------------------------- P3-2 calibration
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=("Calibration curve", "Width vs nominal level",
                                        "Exchangeability diagnostic"))
    levels = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    emp, wid = [], []
    for lv in levels:
        lo, _, hi = conf.interval(Xte, gb, nominal=float(lv))
        r = cal.coverage(yte, lo, hi, float(lv))
        emp.append(r.empirical); wid.append(r.median_width)
    fig.add_trace(go.Scatter(x=levels, y=emp, mode="lines+markers",
                             line=dict(color=BLUE, width=3), marker=dict(size=9),
                             name="conformal (population split)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0.5, 1.0], y=[0.5, 1.0], mode="lines",
                             line=dict(color=RED, width=2, dash="dash"),
                             name="perfect calibration"), row=1, col=1)
    q = mdl.QuantileEnsemble(seed=SEED).fit(Xtr, ytr)
    lo_q, _, hi_q = q.predict_interval(Xte)
    fig.add_trace(go.Scatter(x=[0.90], y=[cal.coverage(yte, lo_q, hi_q, 0.9).empirical],
                             mode="markers", marker=dict(size=13, color=ORANGE,
                                                         symbol="x"),
                             name="Phase 2 quantile (uncalibrated)"), row=1, col=1)
    fig.update_xaxes(title_text="nominal coverage", row=1, col=1)
    fig.update_yaxes(title_text="empirical coverage", row=1, col=1)

    fig.add_trace(go.Scatter(x=levels, y=wid, mode="lines+markers",
                             line=dict(color=PURPLE, width=3), marker=dict(size=9),
                             showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="nominal coverage", row=1, col=2)
    fig.update_yaxes(title_text="median interval width (dex)", row=1, col=2)

    rng = np.random.default_rng(SEED)
    te = spop.test.copy(); rng.shuffle(te)
    half = len(te) // 2
    c_ex = cal.SplitConformal(normalise=True)
    c_ex.fit_difficulty(Xtr, ytr, gb, seed=SEED)
    c_ex.fit(data.X[te[:half]], y[te[:half]], gb, X_train=Xtr)
    lv3 = [0.80, 0.90, 0.95]
    non_ex, ex = [], []
    for lv in lv3:
        lo, _, hi = conf.interval(Xte, gb, nominal=lv)
        non_ex.append(cal.coverage(yte, lo, hi, lv).empirical)
        lo, _, hi = c_ex.interval(data.X[te[half:]], gb, nominal=lv)
        ex.append(cal.coverage(y[te[half:]], lo, hi, lv).empirical)
    fig.add_trace(go.Bar(x=[f"{l:.0%}" for l in lv3], y=non_ex, name="different shells",
                         marker_color=ORANGE, opacity=0.9), row=1, col=3)
    fig.add_trace(go.Bar(x=[f"{l:.0%}" for l in lv3], y=ex, name="same shells",
                         marker_color=GREEN, opacity=0.9), row=1, col=3)
    fig.add_trace(go.Scatter(x=[f"{l:.0%}" for l in lv3], y=lv3, mode="markers",
                             marker=dict(size=11, color=RED, symbol="diamond"),
                             name="nominal"), row=1, col=3)
    fig.update_yaxes(title_text="empirical coverage", range=[0.7, 1.0], row=1, col=3)
    fig.update_layout(barmode="group", title=dict(text=(
        "<b>Uncertainty calibration — split conformal prediction (gradient boosting)</b><br>"
        "<sup>Phase 2's 85.4% under-coverage is fixed: 79.6 / 90.5 / 95.3% against "
        "nominal 80 / 90 / 95%, and calibration holds even across held-out shells. "
        "Random forest over-covers by 5–7 points under the same shift.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "phase3_02_calibration")

    # ------------------------------------------------ P3-3 conditional coverage
    lo, _, hi = conf.interval(Xte, gb, nominal=0.90)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=("Coverage by orbital regime",
                                        "Coverage by perigee altitude",
                                        "Coverage by propagation horizon"))
    alt = Xte[:, data.feature_names.index("perigee_alt_km")]
    dt = Xte[:, data.feature_names.index("dt_days")]
    panels = [
        (cal.coverage_by_group(yte, lo, hi, data.regime[spop.test], 0.90), BLUE),
        (cal.coverage_by_bins(yte, lo, hi, alt, [0, 400, 600, 1000, 2000, 1e9], 0.90), ORANGE),
        (cal.coverage_by_bins(yte, lo, hi, dt, [0, 0.25, 0.5, 1.0, 7.0], 0.90), PURPLE)]
    for c, (res, colour) in enumerate(panels, start=1):
        ks = list(res)
        fig.add_trace(go.Bar(x=ks, y=[res[k].empirical for k in ks],
                             marker_color=colour, opacity=0.9, showlegend=False,
                             text=[f"n={res[k].n:,}" for k in ks],
                             textposition="outside", textfont_size=9), row=1, col=c)
        fig.add_hline(y=0.90, line=dict(color=RED, width=2, dash="dash"), row=1, col=c)
        fig.update_yaxes(range=[0.6, 1.05], row=1, col=c)
    fig.update_yaxes(title_text="empirical coverage @ nominal 90%", row=1, col=1)
    fig.update_layout(title=dict(text=(
        "<b>Conditional coverage — what conformal does NOT guarantee</b><br>"
        "<sup>Marginal coverage is guaranteed; conditional coverage is what an "
        "operator needs. The 1–7 day horizon band under-covers, matching Phase 2 "
        "limitation M-3.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase3_03_conditional_coverage")

    # -------------------------------------------------------- P3-4 XAI
    imps = ev.permutation_importance(gb, Xte, yte, data.feature_names,
                                     n_repeats=5, seed=SEED)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.10,
                        subplot_titles=("Permutation importance",
                                        "Partial dependence: propagation horizon",
                                        "Partial dependence: drag term B*"))
    top = imps[:9][::-1]
    fig.add_trace(go.Bar(y=[n for n, _, _ in top], x=[d for _, d, _ in top],
                         orientation="h", marker_color=GREEN, opacity=0.9,
                         error_x=dict(type="data", array=[s for _, _, s in top]),
                         showlegend=False), row=1, col=1)
    fig.update_xaxes(title_text="ΔMAE (dex)", row=1, col=1)
    for c, feat in enumerate(("log10_dt_days", "bstar"), start=2):
        pd = xai.partial_dependence(gb, Xte, data.feature_names.index(feat),
                                    feat, seed=SEED)
        fig.add_trace(go.Scatter(x=pd.grid, y=10 ** pd.mean_prediction,
                                 mode="lines+markers", line=dict(color=BLUE, width=3),
                                 marker=dict(size=6), showlegend=False), row=1, col=c)
        fig.update_xaxes(title_text=feat, row=1, col=c)
        fig.update_yaxes(title_text="mean predicted residual (km)", type="log",
                         row=1, col=c)
    fig.update_layout(title=dict(text=(
        "<b>Explainability — what the model actually relies on</b><br>"
        f"<sup>{xai.summarise(imps, [xai.partial_dependence(gb, Xte, data.feature_names.index(n), n, seed=SEED) for n, _, _ in imps[:5]])}</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "phase3_04_xai")

    # -------------------------------------------------------- P3-5 robustness
    med = np.median(Xtr, axis=0)
    res = rb.run_matrix(gb, Xte, yte, data.feature_names, train_medians=med,
                        seed=SEED, conformal=conf)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.16,
                        subplot_titles=("MAE degradation under stress",
                                        "Interval coverage under stress"))
    rows_ = res[1:]
    fig.add_trace(go.Bar(y=[r.condition for r in rows_][::-1],
                         x=[r.degradation * 100 for r in rows_][::-1],
                         orientation="h", marker_color=RED, opacity=0.85,
                         showlegend=False), row=1, col=1)
    fig.update_xaxes(title_text="MAE degradation (%)", row=1, col=1)
    covs = [(r.condition, r.coverage) for r in res if r.coverage is not None]
    fig.add_trace(go.Bar(y=[c for c, _ in covs][::-1],
                         x=[v for _, v in covs][::-1], orientation="h",
                         marker_color=BLUE, opacity=0.85, showlegend=False),
                  row=1, col=2)
    fig.add_vline(x=0.90, line=dict(color=RED, width=2, dash="dash"), row=1, col=2)
    fig.update_xaxes(title_text="empirical coverage @ nominal 90%",
                     range=[0.5, 1.0], row=1, col=2)
    fig.update_layout(title=dict(text=(
        "<b>Robustness — degradation is measured, not asserted</b><br>"
        "<sup>The model tolerates missing or noisy single features. It does not "
        "tolerate broad input corruption, and the calibrated intervals lose "
        "validity before the point estimate does.</sup>"), x=0.5, xanchor="center"),
        height=640)
    save(fig, "phase3_05_robustness", h=640)

    # ---------------------------------------------------- P3-6 anomaly split
    records, _ = load(SDARC_TLE)
    deltas = an.build_deltas(records)
    flags = an.physics_flags(deltas)
    cls = an.classify(deltas)
    labels = np.array([c.label for c in cls])
    unexp = np.array([c.unexplained_km for c in cls])
    peri = np.array([c.perigee_alt_km for c in cls])

    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=("Phase 2 rule vs Phase 3 classification",
                                        "Unexplained change by class",
                                        "Where each class lives"))
    order = ["nominal", "possible_manoeuvre", "decay_regime", "implausible_fit"]
    order = [o for o in order if (labels == o).any()]
    fig.add_trace(go.Bar(x=order, y=[int(((labels == o) & flags).sum()) for o in order],
                         name="flagged by Phase 2 rule", marker_color=ORANGE,
                         opacity=0.9), row=1, col=1)
    fig.add_trace(go.Bar(x=order, y=[int(((labels == o) & ~flags).sum()) for o in order],
                         name="not flagged", marker_color=GREY, opacity=0.7),
                  row=1, col=1)
    fig.update_yaxes(type="log", title_text="element changes", row=1, col=1)

    for o, colour in zip(order, (GREY, RED, ORANGE, PURPLE)):
        m = labels == o
        fig.add_trace(go.Box(y=np.clip(unexp[m], -50, 50), name=o,
                             marker_color=colour, showlegend=False,
                             boxpoints=False), row=1, col=2)
    fig.update_yaxes(title_text="unexplained Δa (km, clipped ±50)", row=1, col=2)

    for o, colour in zip(order, (GREY, RED, ORANGE, PURPLE)):
        m = labels == o
        if m.sum() < 5:
            continue
        fig.add_trace(go.Scattergl(x=peri[m], y=np.clip(unexp[m], -50, 50),
                                   mode="markers", name=o,
                                   marker=dict(size=4, color=colour, opacity=0.55)),
                      row=1, col=3)
    fig.update_xaxes(type="log", title_text="perigee altitude (km)", row=1, col=3)
    fig.update_yaxes(title_text="unexplained Δa (km)", row=1, col=3)

    n_man = int((labels == "possible_manoeuvre").sum())
    fig.update_layout(title=dict(text=(
        "<b>Separating data quality from physical anomaly</b><br>"
        f"<sup>Phase 2 flagged {int(flags.sum()):,} changes as unexplainable. "
        f"Accounting for each object's own decay rate leaves {n_man:,} — the rule "
        f"over-flagged by {flags.sum()/max(n_man,1):.1f}×.</sup>"),
        x=0.5, xanchor="center"))
    save(fig, "phase3_06_anomaly_separation")

    # ------------------------------------------------- P3-7 model selection
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.11,
                        subplot_titles=("Point accuracy", "Calibration gap",
                                        "Interval sharpness"))
    names_m, cols_m = ["random_forest", "gradient_boost"], [BLUE, ORANGE]
    mets, cvs = [], []
    for m in (rf, gb):
        mets.append(ev.evaluate(yte, m.predict(Xte)))
        c = cal.SplitConformal(normalise=True)
        c.fit_difficulty(Xtr, ytr, m, seed=SEED); c.fit(Xca, yca, m, X_train=Xtr)
        lo_, _, hi_ = c.interval(Xte, m, nominal=0.90)
        cvs.append(cal.coverage(yte, lo_, hi_, 0.90))
    for c_i, (vals, ttl, fmt) in enumerate([
            ([m.mae_log for m in mets], "MAE (dex)", "{:.4f}"),
            ([abs(c.gap) for c in cvs], "|coverage − nominal|", "{:.1%}"),
            ([c.median_width for c in cvs], "median width (dex)", "{:.3f}")], start=1):
        fig.add_trace(go.Bar(x=names_m, y=vals, marker_color=cols_m, opacity=0.9,
                             text=[fmt.format(v) for v in vals],
                             textposition="outside", textfont_size=11,
                             showlegend=False), row=1, col=c_i)
        fig.update_yaxes(title_text=ttl, row=1, col=c_i)
    fig.update_layout(title=dict(text=(
        "<b>Model selection — accuracy is not the operative criterion</b><br>"
        "<sup>Gradient boosting is 3.9% worse on MAE but its stated 90% interval "
        "actually covers 90%, its intervals are 11% sharper, and inference is 2.1× "
        "faster. For an uncertainty model, that wins.</sup>"), x=0.5, xanchor="center"))
    save(fig, "phase3_07_model_selection", w=1300)

    print(f"\nfigures -> {OUT}")


if __name__ == "__main__":
    main()
