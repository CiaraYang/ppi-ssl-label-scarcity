"""Figures and table for the label-fraction study, drawn from saved results only.

Outputs (results/label_fraction/):
  label_fraction_precision    convergence curves per fraction and lambda (appendix)
  passes_vs_fraction          passes until error stays below 0.1 / 0.03 SE (main figure)
  accuracy_vs_fraction        test accuracy and 0-4 recall of SVRG and averaged SGD + PC at 50 passes
  teacher_quality.csv/.md     teacher and weighting diagnostics per fraction

Kept separate from label_fraction.py, whose source hash is part of the frozen study
protocol: plot-only changes here never invalidate or mix the completed runs.
Run `python run.py label_fraction_plot`.
"""
from __future__ import annotations

import pandas as pd

from ppi_mnar import core as C, report_style as S
from ppi_mnar.label_fraction import FRACTIONS, MASKS, OUT

METHODS = ("svrg", "sgd_avg_pc", "adam")
FLOOR = 1e-6


def plot(d=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S.configure()
    if d is None:
        d = pd.read_csv(OUT / "all_runs.csv")
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    for j, frac in enumerate(FRACTIONS):
        for i, lam in enumerate((0.5, 1.0)):
            ax = axes[i, j]
            for m in METHODS:
                b = d[(d.fraction == frac) & (d.lam == lam) & (d.solver == m)]
                if b.empty:
                    continue
                q = b.groupby("passes").max_err_over_se.quantile([.25, .5, .75]).unstack().clip(lower=FLOOR)
                ax.plot(q.index, q[.5], color=S.COLOR[m], label=S.NAME[m])
                ax.fill_between(q.index, q[.25], q[.75], color=S.COLOR[m], alpha=.12, lw=0)
            ax.axhline(.1, color="grey", ls=":", lw=.8)
            ax.set(xscale="log", yscale="log", ylim=(FLOOR, 1e3),
                   title=f"{100 * frac:g}% labels, $\\lambda$ = {lam:g}")
    fig.supxlabel("Effective passes (all solver costs included)", y=.075, fontsize=10)
    fig.supylabel("Functional error / PPI SE (median and IQR over 20 masks)", x=.01, fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="grey", ls=":", lw=.8))
    labels.append("0.1 SE")
    fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.suptitle("Precision of the PPI solution across visible-label fractions (severe MNAR)",
                 fontsize=13, weight="bold")
    fig.tight_layout(rect=(.02, .09, 1, .96))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"label_fraction_precision.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved {OUT / 'label_fraction_precision.png'}")


FRAC_LABEL = [f"{100 * f:g}%" for f in FRACTIONS]
LAMS = (1.0, 0.5)
MAX_PASSES = 50


def _save(fig, name, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    print(f"Saved {out / (name + '.png')}")


def passes_vs_fraction(out=OUT, name="passes_vs_fraction", highlight=None, title=None, note=""):
    """Grouped bars: median passes until the error stays below a threshold.

    highlight: a fraction whose bar group gets a light background (the main 5% setting).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    S.configure()
    t = pd.read_csv(OUT / "passes_to_threshold.csv")
    t = t[t.metric == "functional_se"]
    methods = ("svrg", "sgd_avg_pc")
    thresholds = (0.1, 0.03)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    x = np.arange(len(FRACTIONS))
    w = .36
    for i, lam in enumerate(LAMS):
        for j, thr in enumerate(thresholds):
            ax = axes[i, j]
            for k, m in enumerate(methods):
                b = t[(t.lam == lam) & (t.solver == m) & (t.threshold == thr)].set_index("fraction").loc[list(FRACTIONS)]
                xs = x + (k - .5) * w
                for xi, med, hit, n in zip(xs, b.median_stay, b.reached_stay, b.eligible_masks):
                    ok = med != float("inf")
                    h = med if ok else MAX_PASSES
                    ax.bar(xi, h, w * .92, color=S.COLOR[m] if ok else "white", edgecolor=S.COLOR[m],
                           hatch=None if ok else "///", lw=1.2, label=S.NAME[m] if xi == xs[0] else None)
                    top = f"{med:g}" if ok else "not\nreached"
                    if hit < n:
                        top += f"\n({hit}/{n})"
                    ax.text(xi, h + 1, top, ha="center", va="bottom", fontsize=8.5,
                            color="#222222" if ok else "#666666", linespacing=.95)
            if highlight is not None:
                hx = list(FRACTIONS).index(highlight)
                ax.axvspan(hx - .5, hx + .5, color="#EEF1F6", zorder=0, lw=0)
            ax.set(xticks=x, xticklabels=FRAC_LABEL, ylim=(0, 68), xlim=(-.5, len(FRACTIONS) - .5))
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(f"Error below {thr:g} SE", fontsize=11, weight="bold")
            if j == 0:
                ax.set_ylabel(f"$\\lambda$ = {lam:g}" + (" (PPI)" if lam == 1 else " (shrunk)")
                              + "\nMedian effective passes")
            if i == 1:
                ax.set_xlabel("Visible-label fraction")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    import matplotlib.patches as mpatches
    handles.append(mpatches.Patch(facecolor="white", edgecolor="#777777", hatch="///"))
    labels.append("Median mask not below threshold within 50 passes")
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.suptitle(title or "Passes needed to reach a fixed precision of the PPI solution (lower is better)",
                 fontsize=13, weight="bold")
    fig.text(.5, .925, note + "Severe MNAR, 20 masks per bar. (k/20): masks that stayed below the threshold within 50 passes, "
             "shown when fewer than 20.", ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, .05, 1, .92))
    _save(fig, name, out)
    plt.close(fig)


def accuracy_vs_fraction(passes=50):
    """Lines: test accuracy and 0-4 recall of SVRG and averaged SGD + PC at a fixed pass budget."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S.configure()
    d = pd.read_csv(OUT / "all_runs.csv")
    d = d[(d.passes == passes) & d.solver.isin(["svrg", "sgd_avg_pc"])]
    g = d.groupby(["lam", "solver", "fraction"]).agg(
        acc=("accuracy_pct", "mean"), acc_sd=("accuracy_pct", "std"),
        rec=("low_group_recall_pct", "mean"), rec_sd=("low_group_recall_pct", "std"), n=("seed", "nunique"))
    pair = pd.read_csv(OUT / "paired.csv")
    pair = pair[(pair.control == "sgd_avg_pc") & (pair.passes == passes)]
    x = range(len(FRACTIONS))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (col, sd, lab) in zip(axes, (("acc", "acc_sd", "Test accuracy (%)"),
                                         ("rec", "rec_sd", "Recall on digits 0-4 (%)"))):
        for lam, ls in zip(LAMS, ("-", "--")):
            for m, off in (("svrg", -.04), ("sgd_avg_pc", .04)):
                b = g.loc[(lam, m)].loc[list(FRACTIONS)]
                ci = 2.093 * b[sd] / b.n ** .5
                ax.errorbar([xi + off for xi in x], b[col], yerr=ci, color=S.COLOR[m], ls=ls,
                            marker=S.MARKER[m], ms=6, capsize=2.5, lw=1.8,
                            label=f"{S.NAME[m]}, $\\lambda$ = {lam:g}")
        ax.set(xticks=list(x), xticklabels=FRAC_LABEL, xlabel="Visible-label fraction", ylabel=lab)
    metric = {"acc": "accuracy_pct", "rec": "low_group_recall_pct"}
    gap = {k: pair[pair.metric == v].mean_delta.abs().max() for k, v in metric.items()}
    handles = [plt.Line2D([], [], color=S.COLOR[m], marker=S.MARKER[m], ms=6, lw=1.8, ls=ls)
               for ls in ("-", "--") for m in ("svrg", "sgd_avg_pc")]
    labels = [f"{S.NAME[m]}, $\\lambda$ = {lam:g}" for lam in LAMS for m in ("svrg", "sgd_avg_pc")]
    fig.legend(handles, labels, loc="lower center", ncol=4, handlelength=3)
    fig.suptitle(f"Prediction at {passes} passes: SVRG and averaged SGD + PC overlap at every label fraction",
                 fontsize=13, weight="bold")
    fig.text(.5, .88, f"Mean over 20 masks with 95% t intervals. Largest paired difference: "
             f"{gap['acc']:.2f} pp accuracy, {gap['rec']:.2f} pp 0-4 recall. Severe MNAR.",
             ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, .09, 1, .87))
    _save(fig, "accuracy_vs_fraction")
    plt.close(fig)


def teacher_table():
    rows = []
    for f in FRACTIONS:
        m = pd.read_csv(OUT / f"fraction_{f:.2f}" / "masks.csv")
        m = m[m.seed.isin(MASKS)]
        rows.append({"fraction_pct": 100 * f, "masks": len(m),
                     "train_labels": m.train_labels.mean(), "train_labels_0_4": m.train_low.mean(),
                     "validation_labels": m.validation_labels.mean(),
                     "teacher_accuracy_pct": m.teacher_accuracy.mean(),
                     "teacher_recall_0_4_pct": m.teacher_low_recall.mean(),
                     "bbse_share_0_4": m.prior_low.mean(), "weight_ess": m.ess.mean(),
                     "masks_missing_train_class": int((m.missing_train_classes > 0).sum())})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "teacher_quality.csv", index=False)
    md = ["# Teacher and weighting diagnostics by label fraction (severe MNAR, masks 180-199, means)", "",
          "| Labels | Train labels | Train labels on 0-4 | Teacher accuracy | Teacher 0-4 recall | "
          "BBSE share of 0-4 | Weight ESS | Masks missing a train class |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['fraction_pct']:g}% | {r['train_labels']:.0f} | {r['train_labels_0_4']:.0f} | "
                  f"{r['teacher_accuracy_pct']:.1f}% | {r['teacher_recall_0_4_pct']:.1f}% | "
                  f"{r['bbse_share_0_4']:.3f} | {r['weight_ess']:.0f} | {r['masks_missing_train_class']} |")
    md += ["", "True share of digits 0-4 in the MNIST training pool is about 0.51. "
           "ESS = (sum w)^2 / sum w^2 over training labels."]
    (OUT / "teacher_quality.md").write_text("\n".join(md) + "\n")
    print(d.round(3).to_string(index=False))


def run(_jobs=None):
    plot()
    passes_vs_fraction()
    accuracy_vs_fraction()
    teacher_table()
