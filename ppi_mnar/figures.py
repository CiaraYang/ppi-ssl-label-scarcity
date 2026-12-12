"""Report figures from saved results only. No training, hyperparameter selection, or source-CSV writes.

Seven main figures and five appendix figures. Each PDF/PNG has an aggregate-data CSV and an English caption in
figures/README.md. Method labels/style live in report_style.py, shared with tables without a circular import.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from ppi_mnar import core as C, runs as RU
from ppi_mnar.report_style import COLOR, MARKER, NAME, SCEN, configure

FIG = C.ROOT / "figures"
FOCUS = ("svrg", "sgd_avg", "sgd_avg_pc", "adam")
_plotted = []
_catalog = []


def begin():
    _plotted.clear()


def record(df, panel, **meta):
    _plotted.append(df.copy().assign(panel=panel, **meta))


def save(fig, name, title, caption, takeaway, sources):
    path = FIG / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), bbox_inches="tight", facecolor="white",
                    metadata={"Creator": "MNIST PPI report"} if ext == "pdf" else None)
    plt.close(fig)
    data_path = FIG / "data" / f"{path.name}.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(_plotted, ignore_index=True).to_csv(data_path, index=False)
    _catalog.append(dict(name=name, title=title, caption=caption, takeaway=takeaway,
                         data=f"data/{data_path.name}", sources=sources))


def series(d, x, y):
    g = d.groupby(x)[y]
    s = g.agg(["mean", "median", "std", "count"]).rename(columns={"count": "n"})
    half = student_t.ppf(.975, s.n - 1) * s["std"] / np.sqrt(s.n)
    s["ci_low"], s["ci_high"] = s["mean"] - half, s["mean"] + half
    s["q25"], s["q75"] = g.quantile(.25), g.quantile(.75)
    return s.reset_index()


def curve(ax, d, method, x, y, panel, statistic="mean", band=False, floor=None):
    s = series(d, x, y)
    record(s, panel, method=method, metric=y, statistic=statistic)
    v = s[statistic].to_numpy()
    shown = np.maximum(v, floor) if floor is not None else v
    ls = ":" if method.endswith("_pcall") else "--" if method.endswith("_pc") or method == "soft_distill" else "-"
    ax.plot(s[x], shown, color=COLOR[method], ls=ls, label=NAME[method],
            marker=MARKER.get(method) if x != "updates" and x != "gradient_k" else None,
            ms=4, lw=2.3 if method in ("svrg", "ppi") else 1.7)
    if band:
        lo, hi = (s.ci_low.to_numpy(), s.ci_high.to_numpy()) if statistic == "mean" else (s.q25.to_numpy(), s.q75.to_numpy())
        if floor is not None:
            lo, hi = np.maximum(lo, floor), np.maximum(hi, floor)
        ax.fill_between(s[x], lo, hi, color=COLOR[method], alpha=.10, linewidth=0)
    if floor is not None and (v < floor).any():
        ax.scatter(s.loc[v < floor, x], shown[v < floor], marker="v", s=37,
                   color=COLOR[method], zorder=6, clip_on=False)


def errorbar(ax, x, r, method, horizontal=False, **kw):
    err = [[r.mean_delta - r.ci95_low], [r.ci95_high - r.mean_delta]]
    style = dict(fmt=MARKER.get(method, "o"), color=COLOR[method], capsize=3, ms=5, **kw)
    if horizontal:
        ax.errorbar(r.mean_delta, x, xerr=err, **style)
    else:
        ax.errorbar(x, r.mean_delta, yerr=err, **style)


def pass_axis(ax, ticks=(1, 2, 5, 10, 20, 50)):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())


def header(fig, title, subtitle):
    """Title and subtitle at fixed physical offsets from the top, so short figures do not overlap."""
    h = fig.get_figheight()
    fig.suptitle(title, fontsize=14, weight="bold", y=1 - .06 / h, va="top")
    fig.text(.5, 1 - .36 / h, subtitle, ha="center", va="top", fontsize=9, color="#555555")


def legend(fig, ax, ncol, y=.01):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(.5, y), ncol=ncol, columnspacing=1.6)


def fig1_setting():
    begin()
    m = pd.read_csv(C.RESULTS_DIR / "mlp" / "masks.csv")
    m["labels_5_9"] = m.train_labels - m.train_labels_0_4
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))
    colors = {"mcar": "#8A8F98", "mnar_severe": "#D55E00"}
    ax = axes[0]
    for k, scen in enumerate(("mcar", "mnar_severe")):
        g = m[m.scenario == scen]
        for j, (col, group) in enumerate((("train_labels_0_4", "Digits 0–4"), ("labels_5_9", "Digits 5–9"))):
            s = series(g.assign(x=group), "x", col)
            record(s, "train_labels", scenario=scen, metric=col)
            x = j + (k - .5) * .36
            ax.bar(x, s["mean"].iloc[0], width=.34, color=colors[scen], label=SCEN[scen] if j == 0 else None,
                   edgecolor="white", linewidth=2)
            ax.text(x, s["mean"].iloc[0] + 30, f"{s['mean'].iloc[0]:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks((0, 1), ("Digits 0–4", "Digits 5–9"))
    ax.set_ylabel("Revealed training labels (mean per mask)")
    ax.set_ylim(0, 2700)
    ax.set_title("A   Label budget by digit group", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax = axes[1]
    metrics = (("teacher_test_accuracy_pct", "All digits"), ("teacher_test_0_4_recall_pct", "Digits 0–4 recall"))
    for k, scen in enumerate(("mcar", "mnar_severe")):
        g = m[m.scenario == scen]
        for j, (col, label) in enumerate(metrics):
            s = series(g.assign(x=label), "x", col)
            record(s, "teacher", scenario=scen, metric=col)
            x = j + (k - .5) * .36
            jitter = np.random.default_rng(j * 10 + k).uniform(-.08, .08, len(g))
            ax.scatter(x + jitter, g[col], s=10, color=colors[scen], alpha=.35, linewidths=0)
            ax.errorbar(x, s["mean"].iloc[0], yerr=[[s["mean"].iloc[0] - s.ci_low.iloc[0]], [s.ci_high.iloc[0] - s["mean"].iloc[0]]],
                        fmt="o", color=colors[scen], ms=7, capsize=4, mec="white", mew=.8)
            ax.text(x + .2, s["mean"].iloc[0], f"{s['mean'].iloc[0]:.1f}", va="center", fontsize=9)
    ax.set_xticks((0, 1), [lab for _, lab in metrics])
    ax.set_xlim(-.6, 1.75)
    ax.set_ylabel("Cross-fitted teacher, test set (%)")
    ax.set_title("B   Teacher quality", loc="left")
    ax.grid(axis="x", visible=False)
    header(fig, "Severe MNAR starves digits 0–4 of labels and weakens the teacher there",
           "About 3,000 revealed labels (80% train) • five-fold out-of-fold CNN teacher • 20 masks (100–119) per scenario")
    fig.subplots_adjust(left=.08, right=.98, top=.78, bottom=.12, wspace=.28)
    save(fig, "fig1_setting", "Label missingness and teacher quality",
         "Left: mean number of revealed training labels per digit group across masks 100–119 (the remaining revealed "
         "labels form the validation split). MCAR draws exactly 3,000 labels uniformly; severe MNAR labels digits 0–4 "
         "at 1/20 the rate of digits 5–9 by Bernoulli sampling. Right: test accuracy and digit 0–4 recall of the "
         "five-fold out-of-fold CNN teacher trained on the revealed training labels only; dots are masks, markers are "
         "means with 95% t intervals. Every pool image, labelled or not, is predicted by the fold model that did not see "
         "it.",
         "Under severe MNAR digits 0–4 have about 115 training labels and the teacher's 0–4 recall falls from 97% to 82%; this is the bias the PPI correction targets.",
         ["results/mlp/masks.csv"])


def fig6_precision_vs_prediction(runs):
    begin()
    d = runs[(runs.experiment_id == "precision_budget")]
    methods = ("svrg", "sgd_avg_pc", "adam")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), sharex=True)
    for col, lam in enumerate((.5, 1.)):
        g = d[(d.lam == lam) & (d.method != "exact") & (d.budget >= 5)]
        ex = d[(d.lam == lam) & (d.method == "exact")]
        for row, metric in enumerate(("accuracy_pct", "low_group_recall_pct")):
            ax = axes[row, col]
            for method in methods:
                h = g[g.method == method]
                err = series(h, "budget", "max_err_over_se")
                acc = series(h, "budget", metric)
                s = err[["budget", "median"]].rename(columns={"median": "median_err_over_se"}).merge(
                    acc[["budget", "mean", "ci_low", "ci_high"]], on="budget")
                record(s, f"lambda_{lam}_{metric}", method=method, metric=metric)
                x = s.median_err_over_se.clip(lower=1e-6)
                ls = "--" if method.endswith("_pc") else "-"
                ax.plot(x, s["mean"], color=COLOR[method], ls=ls, marker=MARKER[method], ms=4,
                        lw=2.3 if method == "svrg" else 1.6, label=NAME[method])
                ax.fill_between(x, s.ci_low, s.ci_high, color=COLOR[method], alpha=.08, linewidth=0)
                for i, ha, dx in ((0, "left", 5), (len(s) - 1, "right", -5)):
                    ax.annotate(f"{s.budget.iloc[i]:g}", (x.iloc[i], s["mean"].iloc[i]), xytext=(dx, -11 if method == "sgd_avg_pc" else 5),
                                textcoords="offset points", fontsize=8, color=COLOR[method], ha=ha)
            ax.axhline(ex[metric].mean(), color="#555555", ls=":", lw=1.2, label="PPI reference solution")
            record(pd.DataFrame({"mean": [ex[metric].mean()], "n": [len(ex)]}), f"lambda_{lam}_{metric}",
                   method="exact", metric=metric)
            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.set_title(f"{'ABCD'[row * 2 + col]}   $\\lambda = {lam:g}$", loc="left")
            ax.set_ylabel("Test accuracy (%)" if row == 0 else "Recall on digits 0–4 (%)")
            if row:
                ax.set_xlabel("Median max functional error / estimated SE  (→ more precise)")
    header(fig, "More precise optimisation does not mean better prediction",
           "Precision-tuned configurations • masks 160–179 • each point is one budget, 5 to 50 effective passes (numbers mark the ends)")
    legend(fig, axes[0, 1], 4)
    fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.14, hspace=.25, wspace=.22)
    save(fig, "fig6_precision_vs_prediction", "Optimisation precision versus prediction",
         "Each line follows one precision-tuned method through budgets 5, 7, 10, 15, 20, 30 and 50 effective passes on "
         "masks 160–179; numbers label the first and last budget. Plain averaged SGD and the other six methods are in the "
         "full tables. Horizontal position: median over masks of the maximum "
         "functional error divided by estimated PPI SE (axis reversed, so further right is more precise; values below "
         "1e-6 are drawn at 1e-6). Vertical position: mean test accuracy (top) or digit 0–4 recall (bottom), with "
         "pointwise 95% t intervals. The dotted line is the high-precision PPI solution of the same objective, so a "
         "converging solver approaches it from either side. Adam is tuned for functional error here, not accuracy.",
         "SVRG lowers functional error by orders of magnitude, but accuracy only converges to that of the PPI solution itself; unconverged Adam has higher accuracy at lambda 1 at the cost of 0–4 recall.",
         ["results/precision_budget/confirm.csv", "results/precision_budget/chosen_lr.json"])


def fig2_mlp_accuracy(runs):
    begin()
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.4, 1]})
    d = runs[runs.experiment_id == "mlp_study"]
    for col, scen in enumerate(SCEN):
        top, bot = axes[:, col]
        for method in ("ppi", "soft_distill", "snapshot_standard", "snapshot_light"):
            g = d[(d.scenario == scen) & (d.method == method) & (d.updates % 25 == 0)].copy()
            g["gradient_k"] = g.budget / 1000
            curve(top, g, method, "gradient_k", "accuracy_pct", scen, band=True)
        top.set_title(f"{'A' if col == 0 else 'B'}   {SCEN[scen]}", loc="left")
        top.set_ylabel("Test accuracy (%)")
        top.set_ylim(80, 97 if scen == "mcar" else 93)
        top.set_xlim(0, 660)
        for method in ("snapshot_standard", "snapshot_light"):
            p = RU.paired(runs, "mlp_study", method, "ppi", (200, 350, 500), by=("scenario",))
            p = p[p.scenario == scen]
            for _, r in p.iterrows():
                b = d[(d.scenario == scen) & (d.method == method) & (d.updates == r.horizon)].budget.mean() / 1000
                errorbar(bot, b, r, method)
                record(pd.DataFrame([r]).assign(gradient_k=b), f"{scen}_paired", method=method)
        bot.axhline(0, ls="--", lw=1, color="#555555")
        bot.set_ylabel("Difference vs PPI (pp)")
        bot.set_xlabel("Gradient evaluations (thousands)")
        bot.set_ylim(-5.2, 1)
    header(fig, "MLP: snapshot cost does not buy a consistent accuracy gain",
           "Accuracy-tuned configurations • 20 masks (100–119) • snapshot refreshes included")
    legend(fig, axes[0, 0], 4)
    fig.subplots_adjust(left=.09, right=.98, top=.86, bottom=.14, hspace=.18, wspace=.24)
    save(fig, "fig2_mlp_accuracy", "MLP prediction at equal computation",
         "Top: mean test accuracy with pointwise 95% t intervals over 20 masks. Bottom: paired accuracy differences "
         "between each snapshot and PPI at the gradient budgets spent by the snapshot at 200, 350 and 500 "
         "updates; the control is evaluated at floor(budget / 512) updates. Bars are per-comparison 95% t intervals, "
         "without multiplicity correction. Each arm's learning rate was selected on development masks. The standard "
         "and light arms use stale auxiliary gradients, not the canonical convex SVRG estimator. Curves below 80% "
         "are outside the displayed accuracy range; source values are retained.",
         "On the MLP, standard and light snapshots give no consistent accuracy gain at equal cost; the MCAR and soft-distillation controls are kept.",
         ["results/mlp/curves.csv", "results/mlp_tune/chosen_lr.json"])


def fig3_logistic_accuracy(runs):
    begin()
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.4, 1]})
    d = runs[runs.experiment_id == "convex_pc"]
    for col, lam in enumerate((.5, 1.)):
        top, bot = axes[:, col]
        g = d[(d.lam == lam) & (d.budget >= 5)]
        for method in FOCUS:
            curve(top, g[g.method == method], method, "budget", "accuracy_pct", f"lambda_{lam}", band=True)
        e = d[(d.lam == lam) & (d.method == "exact")].accuracy_pct
        top.axhline(e.mean(), color="#555555", ls=":", lw=1.2, label="PPI reference")
        record(pd.DataFrame({"mean": [e.mean()], "n": [len(e)]}), f"lambda_{lam}", method="exact", metric="accuracy_pct")
        top.set_title(f"{'A' if col == 0 else 'B'}   $\\lambda = {lam:g}$", loc="left")
        top.set_ylabel("Test accuracy (%)")
        for k, method in enumerate(("sgd_avg", "sgd_avg_pc", "adam")):
            p = RU.paired(runs, "convex_pc", "svrg", method, (10., 20., 50.))
            p = p[p.lam == lam]
            record(p, f"lambda_{lam}_paired", method=method)
            for _, r in p.iterrows():
                errorbar(bot, r.horizon * (1 + (k - 1) * .055), r, method)
        bot.axhline(0, ls="--", lw=1, color="#555555")
        bot.set_ylabel("SVRG minus comparator (pp)")
        bot.set_xlabel("Gradient budget (effective passes)")
        for ax in (top, bot):
            pass_axis(ax, (5, 10, 20, 50))
            ax.set_xlim(4.5, 57)
    header(fig, "Logistic PPI: a stronger baseline changes the accuracy comparison",
           "Accuracy-tuned configurations • severe MNAR • 20 masks (140–159) • PC = precomputed labelled correction")
    legend(fig, axes[0, 0], 5)
    fig.subplots_adjust(left=.09, right=.98, top=.86, bottom=.14, hspace=.18, wspace=.25)
    save(fig, "fig3_logistic_accuracy", "Accuracy with and without precomputed correction",
         "All comparisons use the same 20 masks (140–159), teacher predictions and empirical objective at each lambda. "
         "Top: mean accuracy and pointwise 95% t intervals. Bottom: paired SVRG-minus-comparator differences at 10, 20 "
         "and 50 effective passes with per-comparison 95% t intervals; points are slightly offset horizontally for "
         "legibility. Learning rates target validation accuracy. Snapshot costs and one effective pass for PC are "
         "included. Budgets 5–50 are shown; all checkpoints and all methods remain in the source tables. The horizontal "
         "reference is a high-precision solution of the same objective, not an accuracy ceiling.",
         "Once the correction is precomputed, SGD is already competitive; the accuracy gain cannot be attributed to the snapshot alone.",
         ["results/accuracy/pc_confirm.csv", "results/accuracy/pc_chosen_lr.json", "results/accuracy/convex_chosen_lr.json"])


def fig4_precision_budget(runs):
    begin()
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.0), sharex=True)
    d = runs[runs.experiment_id == "precision_budget"]
    for col, lam in enumerate((.5, 1.)):
        for row, (metric, floor, thresholds) in enumerate((
                ("max_err_over_se", 1e-6, (.3, .1, .03)),
                ("objective_gap_signed", 1e-10, (1e-3, 1e-4, 1e-5)))):
            ax = axes[row, col]
            g = d[(d.lam == lam) & (d.method != "exact")]
            for method in FOCUS:
                curve(ax, g[g.method == method], method, "budget", metric, f"lambda_{lam}_{metric}",
                      statistic="median", band=method in ("svrg", "sgd_avg_pc"), floor=floor)
            for value in thresholds:
                ax.axhline(value, color="#555555", ls=":", lw=.9)
                ax.text(1.02, value, f"{value:g}", fontsize=8, color="#555555", va="bottom")
            ax.set_yscale("log")
            ax.set_ylim(floor * .75, None)
            pass_axis(ax)
            ax.set_title(f"{'ABCD'[row * 2 + col]}   $\\lambda = {lam:g}$", loc="left")
            ax.set_ylabel("Max functional error / estimated SE" if row == 0 else "Objective gap $f(\\theta)-f(\\theta_{ref})$")
            if row:
                ax.set_xlabel("Gradient budget (effective passes)")
    header(fig, "SVRG continues improving after the simpler methods slow down",
           "Precision-tuned configurations • severe MNAR • 20 new masks (160–179) • lower is better")
    legend(fig, axes[0, 0], 4)
    fig.subplots_adjust(left=.09, right=.98, top=.86, bottom=.13, hspace=.32, wspace=.25)
    save(fig, "fig4_precision_budget", "Optimisation precision at equal gradient budget",
         "Median error across 20 new masks (160–179); shaded regions show the interquartile range for SVRG and averaged "
         "SGD + PC, not confidence intervals. Each method has one learning rate per lambda selected by mean log functional "
         "error on development masks at 5, 10 and 20 passes. Dotted lines are the thresholds fixed in the protocol. Top: "
         "maximum error in ten mean-centred pool-logit functionals, scaled by estimated PPI standard errors. These SEs "
         "are not fully calibrated under MNAR. Bottom: signed objective gaps to independently checked high-precision "
         "references. Downward triangles mark medians below the display floor (1e-6 SE or 1e-10 loss, near numerical precision); "
         "raw values are not changed. Snapshots and precomputation are charged. The other six methods are in the full tables.",
         "The high-precision advantage persists under a common precision-tuning rule, and functional error and objective gap agree.",
         ["results/precision_budget/confirm.csv", "results/precision_budget/protocol.md", "results/precision_budget/chosen_lr.json"])


def fig5_precision_thresholds():
    begin()
    d = pd.read_csv(C.RESULTS_DIR / "precision_budget" / "passes_to_threshold.csv")
    methods = ("svrg", "sgd_avg_pc", "sgd_avg_pcall")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.3))
    norm, cmap = Normalize(0, 50), plt.get_cmap("YlGnBu")
    for col, lam in enumerate((.5, 1.)):
        for row, (metric, thresholds, labels) in enumerate((
                ("functional_se", (.3, .1, .03), ("0.3 SE", "0.1 SE", "0.03 SE")),
                ("objective_gap", (1e-3, 1e-4, 1e-5), ("$10^{-3}$", "$10^{-4}$", "$10^{-5}$")))):
            ax = axes[row, col]
            g = d[(d.lam == lam) & (d.metric == metric) & d.solver.isin(methods)]
            record(g, f"lambda_{lam}_{metric}")
            for y, method in enumerate(methods):
                for x, thr in enumerate(thresholds):
                    r = g[(g.solver == method) & np.isclose(g.threshold, thr, rtol=1e-9, atol=0)].iloc[0]
                    finite = np.isfinite(r.median_stay)
                    face = cmap(norm(r.median_stay)) if finite else "#EBEDF0"
                    ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=face, edgecolor="white", linewidth=3,
                                           hatch=None if finite else "//"))
                    color = "white" if finite and r.median_stay >= 30 else "#222222"
                    value = f"{r.median_stay:g}" if finite else ">50"
                    ax.text(x, y-.11, value, ha="center", va="center", fontsize=15, weight="bold", color=color)
                    ax.text(x, y+.22, f"{int(r.reached_stay)}/{int(r.masks)} masks", ha="center", va="center", fontsize=8, color=color)
            ax.set_xlim(-.5, 2.5)
            ax.set_ylim(2.5, -.5)
            ax.set_xticks(range(3), labels)
            ax.set_yticks(range(3), [NAME[m] for m in methods])
            ax.set_title(f"{'ABCD'[row * 2 + col]}   $\\lambda = {lam:g}$", loc="left")
            ax.set_xlabel("Functional-error threshold → stricter" if row == 0 else "Objective-gap threshold → stricter")
            ax.grid(False)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    header(fig, "How much computation does the required precision cost?",
           "Median effective passes • count = masks that meet and retain the threshold at later recorded checkpoints")
    fig.subplots_adjust(left=.17, right=.98, top=.86, bottom=.15, wspace=.70, hspace=.60)
    cax = fig.add_axes([.32, .035, .36, .018])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Median gradient budget (effective passes); >50 = median not reached", fontsize=9)
    save(fig, "fig5_precision_thresholds", "Budget required for fixed precision thresholds",
         "Results on masks 160–179, with thresholds fixed before evaluation. Each cell gives the median first recorded "
         "budget from which every later recorded checkpoint meets the threshold; the smaller text gives the number "
         "of masks satisfying this rule within 50 passes. Non-attainment is right-censored and retained when computing "
         "the median. Hatched cells denote a median not observed within the budget, not proof that a method can never "
         "converge. Checkpoints are discrete; no claim is made about intervening steps or behaviour after 50 passes. "
         "PC-all precomputes all parameter-free gradient terms. These are descriptive medians, not confidence bounds.",
         "At lambda 1, precomputed SGD is cheaper for loose thresholds; only SVRG meets the strictest thresholds within the budget. At lambda 0.5 SVRG is cheaper at every threshold.",
         ["results/precision_budget/passes_to_threshold.csv", "results/precision_budget/protocol.md"])


def fig7_noise_intervention():
    begin()
    d = pd.read_csv(C.RESULTS_DIR / "accuracy" / "adam_noise.csv")
    d = d[d.passes == 20]
    arms = ("gamma0.5", "gamma1", "decoupled")
    colors = ("#0072B2", "#A6508B")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), sharey=True)
    for ax, metric, title in zip(axes, ("accuracy_pct", "low_group_recall_pct"), ("A   Overall accuracy", "B   Recall on digits 0–4")):
        for k, lr in enumerate(sorted(d.lr.unique())):
            p = d[d.lr == lr].pivot(index="seed", columns="arm", values=metric)
            for i, arm in enumerate(arms):
                r = C.paired_interval(p[arm] - p.gamma0)
                record(pd.DataFrame([r]), metric, arm=arm, lr=lr, update_passes=20, metric=metric)
                ax.errorbar(r["mean_delta"], i + (k-.5)*.19,
                            xerr=[[r["mean_delta"]-r["ci95_low"]], [r["ci95_high"]-r["mean_delta"]]],
                            fmt="o" if k == 0 else "s", color=colors[k], capsize=3,
                            label=f"lr = {lr:g}" if i == 0 else None)
        ax.axvline(0, ls="--", color="#666666", lw=1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Change vs no rectifier noise (percentage points)")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(2.5, -.5)
    axes[0].set_yticks(range(3), ["Half noise (γ = 0.5)", "Original noise (γ = 1)", "Independent-batch noise"])
    header(fig, "Sampling noise changes the prediction trade-off",
           "Adam • $\\lambda=1$ • severe MNAR • fixed learning rates and equal updates • 20 masks (140–159)")
    legend(fig, axes[0], 2)
    fig.subplots_adjust(left=.21, right=.98, top=.76, bottom=.23, wspace=.22)
    save(fig, "fig7_noise_intervention", "Controlled Adam noise intervention",
         "Paired changes relative to gamma=0 (precomputed labelled correction), at 20 update passes. Each comparison "
         "fixes the learning rate, initialisation, main minibatch stream and number of Adam updates. Gamma rescales "
         "the zero-mean labelled-rectifier sampling noise; gamma=1 recovers the original stochastic gradient. The "
         "independent arm draws this noise from a separate minibatch. Bars are per-comparison 95% t intervals over "
         "20 masks, without multiplicity correction. This is an equal-update mechanism experiment, not a compute "
         "comparison. It was motivated by earlier inspection of these masks and is exploratory. The results do not "
         "separate Adam preconditioning from other noise effects or establish equivalence of the two noise couplings.",
         "Adding this noise raises overall accuracy but lowers 0–4 recall; optimising more precisely and predicting better are different goals.",
         ["results/accuracy/adam_noise.csv"])


def s1_ppi_stability(runs):
    begin()
    raw = pd.read_csv(C.RESULTS_DIR / "mlp" / "curves.csv")
    d = raw[(raw.scenario == "mnar_severe") & (raw.updates % 25 == 0)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for ax, metric, title, label in zip(axes, ("accuracy_pct", "logit_norm_labelled"),
            ("A   Test accuracy", "B   Labelled logit magnitude"), ("Test accuracy (%)", "Mean logit norm")):
        for method in ("ppi_unbounded", "ppi", "soft_distill"):
            curve(ax, d[d.arm == method], method, "updates", metric, metric, band=True)
        ax.set_xlabel("Student updates")
        ax.set_ylabel(label)
        ax.set_title(title, loc="left")
    axes[0].set_ylim(80, 92)
    header(fig, "Clipping the labelled correction stabilises MLP training",
           "Severe MNAR • 20 masks (100–119) • unclipped PPI: 1× lr; PPI and distillation: 16× lr")
    legend(fig, axes[0], 3)
    fig.subplots_adjust(left=.09, right=.98, top=.77, bottom=.23, wspace=.25)
    save(fig, "supplement/s1_ppi_stability", "Stability of the clipped correction",
         "Mean accuracy and mean labelled-image logit norm, with pointwise 95% t intervals over masks 100–119. Rates "
         "are independently selected on development masks, so this is a tuned-method comparison, not an isolated "
         "same-learning-rate causal experiment. The labelled-side KL is clipped at 1 nat before the teacher entropy "
         "is added and the result multiplied by T squared. The cap changes the objective and does not preserve the "
         "unclipped PPI unbiasedness guarantee. Early accuracy below 80% is outside the displayed range.",
         "Explains why PPI on the MLP clips the labelled KL; the instability of the unclipped objective is reported, not hidden.",
         ["results/mlp/curves.csv", "results/mlp_tune/chosen_lr.json"])


def s2_gradient_variance():
    begin()
    d = pd.read_csv(C.RESULTS_DIR / "noise" / "probes.csv")
    d = d[d.estimator != "ppi"]
    style = {"pool_svrg": ("Pool-side snapshot", "#CC79A7", "o"), "labelled_svrg": ("Labelled-side snapshot", "#5F69A8", "s"),
             "both": ("Both corrections", "#D55E00", "D")}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    for ax, scen in zip(axes, ("mnar_severe", "mcar")):
        for k, (est, (label, color, marker)) in enumerate(style.items()):
            s = series(d[(d.scenario == scen) & (d.estimator == est)], "updates", "ratio_to_ppi")
            record(s, scen, estimator=est, metric="tr_cov_ratio")
            x = np.arange(len(s)) + (k - 1) * .18
            ax.errorbar(x, s["mean"], yerr=[s["mean"] - s.ci_low, s.ci_high - s["mean"]], fmt=marker, color=color,
                        capsize=3, ms=5, label=label)
        ax.axhline(1, color="#555555", ls="--", lw=1)
        ax.set_xticks(range(len(s)), [f"{u:g}" for u in s.updates])
        ax.set_xlabel("PPI update at which the noise is measured")
        ax.set_title(f"{'A' if scen == 'mnar_severe' else 'B'}   {SCEN[scen]}", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("tr Cov relative to PPI")
    header(fig, "Snapshots reduce MLP gradient noise under MNAR, mainly on the pool side",
           "Same-mean minibatch estimators, snapshot 11 updates old • 20 draws × 20 masks (100–119) • below 1 = less noise")
    legend(fig, axes[0], 3)
    fig.subplots_adjust(left=.08, right=.98, top=.77, bottom=.25, wspace=.12)
    save(fig, "supplement/s2_gradient_variance", "Snapshot variance reduction on the MLP",
         "Trace of the covariance of the minibatch update direction (256 labelled + 256 pool images), relative to PPI, "
         "measured along the PPI trajectory. Pool-side and labelled-side corrections subtract the "
         "snapshot minibatch term and add its exact full-data mean, so all estimators share the same expectation. "
         "Markers are means over 20 masks with 95% t intervals; each mask uses 20 independent minibatch draws. This "
         "measures noise only; it is not an accuracy comparison and does not charge the cost of exact means.",
         "Under MNAR the pool-side snapshot cuts gradient variance by 30–40% and the labelled side barely changes it; under MCAR there is no reduction. Lower variance did not translate into accuracy at equal cost (see the summary tables).",
         ["results/noise/probes.csv"])


def s3_ci_coverage():
    begin()
    d = pd.read_csv(C.RESULTS_DIR / "convex" / "coverage.csv")
    methods = ("svrg", "sgd_avg", "adam", "sgd_const")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
    for ax, scen in zip(axes, ("mcar", "mnar_severe")):
        g = d[d.scenario == scen].assign(coverage_pct=lambda x: 100 * x.coverage)
        ex = series(g[g.estimator == "exact"].assign(x=0), "x", "coverage_pct")
        record(ex, scen, method="exact", metric="coverage_pct")
        ax.axhspan(ex.ci_low.iloc[0], ex.ci_high.iloc[0], color="#555555", alpha=.12, linewidth=0)
        ax.axhline(ex["mean"].iloc[0], color="#333333", ls=":", lw=1.3, label="Exact PPI estimate")
        ax.axhline(95, color="#999999", ls="--", lw=1, label="Nominal 95%")
        for method in methods:
            curve(ax, g[g.estimator == method], method, "passes", "coverage_pct", scen, band=True)
        pass_axis(ax, (5, 10, 20))
        ax.set_xlim(4.5, 22)
        ax.set_xlabel("Gradient budget (effective passes)")
        ax.set_title(f"{'A' if scen == 'mcar' else 'B'}   {SCEN[scen]}", loc="left")
    axes[0].set_ylabel("95% CI coverage (%)")
    axes[0].set_ylim(40, 100)
    header(fig, "Confidence intervals inherit optimisation error",
           "Logistic PPI, $\\lambda=1$ • fixed teacher • 200 labelled resamples × 10 pool-logit functionals • earlier precision study")
    legend(fig, axes[1], 6)
    fig.subplots_adjust(left=.08, right=.98, top=.77, bottom=.25, wspace=.10)
    save(fig, "supplement/s3_ci_coverage", "Interval coverage at finite optimisation budgets",
         "Coverage of nominal 95% PPI intervals for ten mean-centred pool-logit functionals, plugging in the iterate after "
         "the stated budget in place of the exact estimate. One teacher (mask 100) is fixed and its labels removed "
         "from the population; 200 labelled sets are resampled. Lines are means over resamples with 95% t intervals; "
         "the dotted line and grey band are the exact estimate. Learning rates come from the earlier suboptimality-"
         "tuned study, not the precision-budget protocol. Under severe MNAR even the exact estimate undercovers "
         "The SE treats estimated BBSE weights as known; this may contribute to the undercoverage, "
         "but its cause has not been isolated by an oracle-weight comparison.",
         "After 10 passes SVRG matches the coverage of the exact estimate; unconverged Adam and constant-step SGD undercover. Under MNAR the exact estimate itself covers only about 87%.",
         ["results/convex/coverage.csv"])


def s4_precision_tuning():
    begin()
    d = pd.read_csv(C.RESULTS_DIR / "precision_budget" / "tuning_scores.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5))
    families = (("svrg", "sgd_avg", "sgd_avg_pc", "sgd_avg_pcall"),
                ("sgd_decay", "sgd_decay_pc", "sgd_decay_pcall", "adam", "adam_pc", "adam_pcall"))
    for row, lam in enumerate((.5, 1.)):
        for col, methods in enumerate(families):
            ax = axes[row, col]
            for method in methods:
                g = d[(d.lam == lam) & (d.solver == method)].sort_values("lr")
                record(g, f"lambda_{lam}_group_{col}")
                ls = ":" if method.endswith("_pcall") else "--" if method.endswith("_pc") else "-"
                ax.plot(g.lr, g.score, color=COLOR[method], ls=ls, marker=MARKER[method], ms=3, label=NAME[method])
                ch = g[g.chosen]
                ax.scatter(ch.lr, ch.score, marker="*", s=120, color=COLOR[method], edgecolors="white", linewidths=.5, zorder=5)
            ax.set_xscale("log")
            ax.set_xlabel("Learning rate")
            ax.set_ylabel("Mean log$_{10}$(functional error / SE)")
            ax.set_title(f"{'ABCD'[row*2+col]}   $\\lambda = {lam:g}$", loc="left")
    header(fig, "One precision-tuning rule for all ten methods",
           "Development masks 200–203 only • mean log error at 5, 10 and 20 passes • stars mark the locked rates")
    for col in range(2):
        h, lab = axes[0, col].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", bbox_to_anchor=(.29 if col == 0 else .77, .005), ncol=2, fontsize=8)
    fig.subplots_adjust(left=.09, right=.98, top=.86, bottom=.22, hspace=.40, wspace=.25)
    save(fig, "supplement/s4_precision_tuning", "Complete precision learning-rate search",
         "All ten methods use the same score: mean log10(max(functional error / SE, 1e-6)) across four development masks "
         "and budgets 5, 10 and 20 passes. Lower is better. Stars indicate one selected learning rate per method and "
         "lambda. Boundary choices triggered grid extension on development masks before evaluation on masks 160–179; "
         "no final selected rate lies on a grid boundary. Non-finite scores (divergence) are not joined by lines; all "
         "candidate scores are included in the figure data. Accuracy-tuning grids remain in results/summary.md.",
         "All methods are tuned by the same rule, so SVRG's advantage does not come from an unfair learning-rate search.",
         ["results/precision_budget/tuning_scores.csv", "results/precision_budget/chosen_lr.json"])


def s5_objective_reference(runs):
    begin()
    d = runs[(runs.experiment_id == "convex_accuracy") & (runs.method == "exact")]
    soft = runs[runs.experiment_id == "convex_reference"].set_index("seed")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))
    for ax, metric, title in zip(axes, ("accuracy_pct", "low_group_recall_pct"), ("A   Overall accuracy", "B   Recall on digits 0–4")):
        for i, lam in enumerate((.5, 1.)):
            g = d[d.lam == lam].set_index("seed")
            r = C.paired_interval(g[metric] - soft.loc[g.index, metric])
            record(pd.DataFrame([r]), metric, lam=lam, metric=metric)
            ax.errorbar(r["mean_delta"], i, xerr=[[r["mean_delta"]-r["ci95_low"]], [r["ci95_high"]-r["mean_delta"]]],
                        fmt="o", color="#D55E00" if lam == .5 else "#0072B2", capsize=4, ms=6)
        ax.axvline(0, color="#555555", ls="--", lw=1)
        ax.set_yticks((0, 1), ("PPI, λ = 0.5", "PPI, λ = 1"))
        ax.set_ylim(1.6, -.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("PPI minus soft distillation (percentage points)")
        ax.set_title(title, loc="left")
    header(fig, "The choice of objective also changes prediction",
           "High-precision reference solutions • severe MNAR • 20 masks (120–139) • not an equal-budget comparison")
    fig.subplots_adjust(left=.14, right=.98, top=.75, bottom=.22, wspace=.32)
    save(fig, "supplement/s5_objective_reference", "PPI and soft-distillation reference solutions",
         "Paired differences between high-precision PPI and soft-distillation solutions on the same masks 120–139, "
         "with per-comparison 95% t intervals. Teacher, preprocessing, labelled weights and L2 strength are shared. "
         "Soft distillation uses weighted labelled CE plus pool KL with coefficient 1; L2 was selected for PPI, not "
         "independently tuned for soft distillation. These are references for different objectives, not equal-budget "
         "solver comparisons, accuracy ceilings, or a definitive comparison of optimally tuned estimators.",
         "The PPI objective itself trades accuracy against 0–4 recall; solving it more precisely need not raise accuracy.",
         ["results/accuracy/convex_confirm.csv", "results/accuracy/convex_reference.csv"])


def write_catalog():
    lines = ["# Final-report figures\n\n", "Generated by `python run.py report`; no training is run. Use the vector PDF "
             "in the final report and PNG for previews. PC means the labelled parameter-free correction is precomputed; "
             "PC-all precomputes all constant gradient terms.\n\n",
             "Suggested order: Figure 1 sets up the problem; Figures 2–3 answer the original accuracy question; "
             "Figures 4–5 answer the separately specified precision question; Figures 6–7 explain why precision and "
             "prediction differ. The appendix figures document stability, gradient noise, interval coverage, tuning and "
             "alternative objectives. For a short report use Figures 1–5. All comparisons are on one fixed MNIST "
             "dataset.\n\n"]
    for e in _catalog:
        lines += [f"## {e['title']}\n\n", f"[PDF]({e['name']}.pdf) · [PNG]({e['name']}.png) · [Plotted data]({e['data']})\n\n",
                  f"**Takeaway:** {e['takeaway']}\n\n", f"**Caption:** {e['caption']}\n\n",
                  "**Sources:** " + ", ".join(f"`{s}`" for s in e["sources"]) + "\n\n"]
    (FIG / "README.md").write_text("".join(lines), encoding="utf-8")
    hashes = {p: hashlib.sha256((C.ROOT / p).read_bytes()).hexdigest() for e in _catalog for p in e["sources"]}
    (FIG / "manifest.json").write_text(json.dumps({"figures": _catalog, "source_sha256": hashes}, indent=2, ensure_ascii=False), encoding="utf-8")


def run():
    configure()
    _catalog.clear()
    runs = RU.build()
    fig1_setting()
    fig2_mlp_accuracy(runs)
    fig3_logistic_accuracy(runs)
    fig4_precision_budget(runs)
    fig5_precision_thresholds()
    fig6_precision_vs_prediction(runs)
    fig7_noise_intervention()
    s1_ppi_stability(runs)
    s2_gradient_variance()
    s3_ci_coverage()
    s4_precision_tuning()
    s5_objective_reference(runs)
    write_catalog()
    from ppi_mnar import tables
    tables.run()
    print(f"Built {len(_catalog)} figures (vector PDF, 300-dpi PNG, plotted-data CSV and captions).", flush=True)
