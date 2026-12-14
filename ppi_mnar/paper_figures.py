"""The three figures of the final report, rebuilt from saved results only (no training).

Outputs go to figures/ as vector PDF, 300-dpi PNG and the plotted numbers as CSV:

  r41_accuracy   Figure 1. Test accuracy at matched gradient cost. (a) MLP snapshot variants minus
                 plain PPI at 200/350/500 snapshot updates (masks 100-119). (b) Logistic PPI, SVRG minus
                 SGD with a decaying step and minus averaged SGD + PC at 5/10/20/50 passes (masks 140-159).
  r42_precision  Figure 2. Precision of logistic PPI. (a) Median functional error at 5% visibility
                 (masks 160-179). (b, c) Median passes until the error stays below 0.1 / 0.03 SE through
                 pass 50, by label visibility (masks 180-199), with the number of masks meeting each target.
  r43_recall     Figure 3. SVRG minus Adam after 20 passes in test accuracy and mean recall on digits 0-4,
                 by label visibility (masks 180-199).

All panels use severe class-dependent MNAR. Differences are paired over 20 masks with 95% t intervals.
Run `python run.py paper_figures`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ppi_mnar import core as C

OUT = C.ROOT / "figures"
R = C.RESULTS_DIR
LAM = 1.0
FRACTIONS = (0.01, 0.05, 0.10, 0.20)
FRAC_LABELS = ("1%", "5%", "10%", "20%")

INK, AXIS, MUTED = "#1d3142", "#3d5466", "#5f7282"
GRID, RULE = "#dbe3ea", "#c9d3dc"
BLUE, PURPLE, SLATE, GREEN, ORANGE, GREY = "#1f6aad", "#7a49a5", "#5f7083", "#0b7d61", "#c8561d", "#6f8194"


def _minus(text: str) -> str:
    return text.replace("-", "−")


def _fmt(v: float) -> str:
    return _minus(f"{v:+.2f}")


def _configure():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": AXIS,
        "xtick.color": AXIS, "ytick.color": AXIS, "axes.edgecolor": AXIS, "axes.linewidth": .8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .7,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _save(fig, name: str, data: pd.DataFrame):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=.02,
                    metadata={"Title": name.replace("_", " ")} if ext == "pdf" else None)
    data.to_csv(OUT / "data" / f"{name}.csv", index=False)


# ---------------------------------------------------------------- data

@lru_cache(maxsize=1)
def _runs() -> pd.DataFrame:
    from ppi_mnar import runs as RU
    return RU.build(write=False)


def mlp_paired() -> pd.DataFrame:
    """Snapshot minus plain PPI test accuracy at matched gradient budgets, severe MNAR (masks 100-119)."""
    from ppi_mnar import runs as RU
    runs = _runs()
    rows = []
    for arm in ("snapshot_standard", "snapshot_light"):
        p = RU.paired(runs, "mlp_study", arm, "ppi", (200, 350, 500), by=("scenario",))
        for _, r in p[p.scenario == "mnar_severe"].iterrows():
            rows.append(dict(panel="a", group=int(r.horizon), series=arm, mean=r.mean_delta,
                             lo=r.ci95_low, hi=r.ci95_high, favours_snapshot=r.better, n=r.n))
    return pd.DataFrame(rows)


def logistic_paired() -> pd.DataFrame:
    """SVRG minus each baseline, accuracy-tuned logistic PPI (masks 140-159)."""
    p = pd.read_csv(R / "accuracy" / "pc_paired.csv")
    p = p[(p.lam == LAM) & (p.metric == "accuracy_pct") & (p.treatment == "svrg")
          & p.control.isin(["sgd_decay", "sgd_avg_pc"]) & p.passes.isin([5, 10, 20, 50])]
    return pd.DataFrame(dict(panel="b", group=p.passes.astype(int), series=p.control, mean=p.mean_delta,
                             lo=p.ci95_low, hi=p.ci95_high, favours_svrg=p.better, n=p.n))


def precision_curves() -> pd.DataFrame:
    """Median and IQR of the functional error by checkpoint, precision-tuned, 5% labels (masks 160-179)."""
    runs = _runs()
    d = runs[(runs.experiment_id == "precision_budget") & (runs.lam == LAM) & (runs.budget >= 1)
             & runs.method.isin(["svrg", "sgd_avg_pc", "sgd_decay"])]
    q = d.groupby(["method", "budget"]).max_err_over_se.quantile([.25, .5, .75]).unstack().reset_index()
    return q.rename(columns={.25: "q25", .5: "median", .75: "q75", "budget": "passes"})


def passes_to_target() -> pd.DataFrame:
    """Median passes until the error stays below each target, and masks meeting it (masks 180-199)."""
    t = pd.read_csv(R / "label_fraction" / "passes_to_threshold.csv")
    t = t[(t.lam == LAM) & (t.metric == "functional_se") & t.threshold.isin([.1, .03])
          & t.solver.isin(["svrg", "sgd_avg_pc"])]
    return t[["fraction", "solver", "threshold", "median_stay", "reached_stay", "eligible_masks"]]


def adam_paired() -> pd.DataFrame:
    """SVRG minus Adam after 20 passes, by label visibility (masks 180-199)."""
    p = pd.read_csv(R / "label_fraction" / "paired.csv")
    p = p[(p.lam == LAM) & (p.control == "adam") & (p.passes == 20)
          & p.metric.isin(["accuracy_pct", "low_group_recall_pct"])]
    return p[["fraction", "metric", "mean_delta", "ci95_low", "ci95_high", "better", "n"]]


# ---------------------------------------------------------------- forest-plot helpers

def _forest(ax, rows, groups, offsets, xlim, xticks):
    """rows: list of (group_index, offset_index, mean, lo, hi, color, marker, size)."""
    for g, k, m, lo, hi, color, marker, size in rows:
        y = g + offsets[k]
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=marker, color=color, ms=size, mec="white", mew=.8,
                    elinewidth=1.5, capsize=2.6, capthick=1.3, zorder=3)
        ax.text(1.02, y, _fmt(m), transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8.8, weight="bold", color=color)
    for g in range(len(groups) - 1):
        ax.axhline(g + .5, color=RULE, lw=.8, zorder=1)
    ax.axvline(0, color=AXIS, ls=(0, (3, 2)), lw=1, zorder=2)
    ax.set(yticks=range(len(groups)), yticklabels=[str(g) for g in groups],
           ylim=(len(groups) - .5, -.5), xlim=xlim, xticks=xticks)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.text(1.02, 1.03, "Mean", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.8,
            weight="bold", color=AXIS)


def _directions(ax, left, right):
    kw = dict(transform=ax.transAxes, va="bottom", fontsize=7.8, color=AXIS)
    ax.text(0, 1.03, "← " + left, ha="left", **kw)
    ax.text(1, 1.03, right + " →", ha="right", **kw)


def _legend(ax, handles, y=1.12, ncol=None):
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, y), ncol=ncol or len(handles),
              handletextpad=.3, columnspacing=1.8, borderaxespad=0, labelspacing=.25)


def _marker(color, marker, label, size=6):
    from matplotlib.lines import Line2D
    return Line2D([], [], ls="", marker=marker, color=color, ms=size, label=label)


# ---------------------------------------------------------------- figures

def r41_accuracy():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    mlp, lg = mlp_paired(), logistic_paired()
    # Both panels name things the same way: the title is the student model, each legend entry is
    # "method - baseline", the direction hints are identical and both y axes are the gradient cost.
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.55), gridspec_kw={"wspace": .58})
    xlim, xticks = (-5.45, 3.75), range(-5, 4)

    ax = axes[0]
    style = {"snapshot_standard": (0, BLUE, "o", 5.5), "snapshot_light": (1, PURPLE, "D", 5)}
    rows = [((200, 350, 500).index(r.group), *style[r.series][:1], r["mean"], r.lo, r.hi, *style[r.series][1:])
            for _, r in mlp.iterrows()]
    _forest(ax, rows, (200, 350, 500), (-.2, .2), xlim, xticks)
    ax.set_ylabel("Gradient cost (snapshot updates)")
    ax.set_title("(a)  MLP", pad=44)
    _directions(ax, "baseline higher", "method higher")
    _legend(ax, [_marker(BLUE, "o", "Standard snapshot \u2212 plain PPI"),
                 _marker(PURPLE, "D", "Light snapshot \u2212 plain PPI", 5)], y=1.1, ncol=1)

    ax = axes[1]
    style = {"sgd_decay": (0, SLATE, "s", 5.5), "sgd_avg_pc": (1, GREEN, "^", 6)}
    rows = [((5, 10, 20, 50).index(r.group), *style[r.series][:1], r["mean"], r.lo, r.hi, *style[r.series][1:])
            for _, r in lg.iterrows()]
    _forest(ax, rows, (5, 10, 20, 50), (-.2, .2), xlim, xticks)
    ax.set_ylabel("Gradient cost (effective passes)")
    ax.set_title("(b)  Logistic regression", pad=44)
    _directions(ax, "baseline higher", "method higher")
    _legend(ax, [_marker(SLATE, "s", "SVRG \u2212 SGD"), _marker(GREEN, "^", "SVRG \u2212 ASGD+PC")], y=1.1, ncol=1)

    for ax in axes:
        ax.set_xlabel("Difference in test accuracy (pp)")
    x = axes[0].get_position().x1 + .093  # between the Mean column of (a) and the y label of (b)
    fig.add_artist(Line2D([x, x], [.08, .98], transform=fig.transFigure, color=RULE, lw=.8))
    _save(fig, "r41_accuracy", _r41_data(mlp, lg))
    plt.close(fig)


def r42_precision():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    curves, targets = precision_curves(), passes_to_target()
    fig = plt.figure(figsize=(5.5, 3.0))
    gs = fig.add_gridspec(2, 3, height_ratios=(1, .34), width_ratios=(1.3, 1, 1), hspace=.62, wspace=.42)
    style = {"svrg": ("SVRG", ORANGE, "o", "-"), "sgd_avg_pc": ("ASGD+PC", GREEN, "^", "--"),
             "sgd_decay": ("SGD", GREY, "s", ":")}

    ax = fig.add_subplot(gs[0, 0])
    for method in ("sgd_decay", "sgd_avg_pc", "svrg"):
        label, color, marker, ls = style[method]
        g = curves[curves.method == method]
        ax.fill_between(g.passes, g.q25, g.q75, color=color, alpha=.18, lw=0)
        ax.plot(g.passes, g["median"], ls=ls, marker=marker, color=color, lw=1.5, ms=3.6, mec="white", mew=.5)
    for value, text, va, dy in ((.1, "0.1 SE", "bottom", 1.25), (.03, "0.03 SE", "top", .8)):
        ax.axhline(value, color=INK, ls=":", lw=1)
        ax.text(50, value * dy, text, ha="right", va=va, fontsize=8, weight="bold", color=INK)
    ax.set(yscale="log", xlim=(0, 51), ylim=(7e-8, 3e1), xlabel="Effective passes",
           ylabel="Functional error (SE)", yticks=[1e-7, 1e-5, 1e-3, 1e-1, 1e1], xticks=range(0, 51, 10))
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_title("(a)  Median error at 5% labels", pad=6)

    target_axes = []
    for col, thr, title in ((1, .1, "(b)  0.1 SE target"), (2, .03, "(c)  0.03 SE target")):
        ax = fig.add_subplot(gs[0, col])
        target_axes.append(ax)
        t = targets[targets.threshold == thr]
        x = np.arange(len(FRACTIONS))
        med = {s: t[t.solver == s].set_index("fraction").reindex(FRACTIONS).median_stay.to_numpy()
               for s in ("svrg", "sgd_avg_pc")}
        for s in ("sgd_avg_pc", "svrg"):
            label, color, marker, ls = style[s]
            ok = np.isfinite(med[s])
            ax.plot(x[ok], med[s][ok], ls=ls, marker=marker, color=color, lw=1.5, ms=5, mec="white", mew=.6)
        for i in x:
            vals = {s: med[s][i] for s in med if np.isfinite(med[s][i])}
            for s, v in vals.items():
                other = [w for k, w in vals.items() if k != s]
                above = not other or v >= other[0]
                ax.annotate(f"{v:.0f}", (i, v), xytext=(0, 6 if above else -6), textcoords="offset points",
                            ha="center", va="bottom" if above else "top", fontsize=9, weight="bold",
                            color=style[s][1])
        missing = [i for i in x if not np.isfinite(med["sgd_avg_pc"][i])]
        if missing:
            lo, hi, yb = min(missing) - .1, max(missing) + .1, 9.3
            ax.plot([lo, lo, hi, hi], [yb + .6, yb, yb, yb + .6], color=GREEN, lw=1)
            ax.text((lo + hi) / 2, yb - 1.4, "ASGD+PC", ha="center", va="top", fontsize=8.5, color=GREEN)
            ax.text((lo + hi) / 2, yb - 4.6, "Median NR", ha="center", va="top", fontsize=8.5,
                    weight="bold", color=GREEN)
        ax.set(xticks=x, xticklabels=FRAC_LABELS, xlim=(-.45, len(x) - .55), ylim=(0, 22.5),
               yticks=range(0, 21, 5), xlabel="Visible labels", ylabel="Median passes")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, pad=6)

    fig.legend(handles=[Line2D([], [], ls=s[3], marker=s[2], color=s[1], lw=1.5, ms=4, label=s[0])
                        for s in (style["svrg"], style["sgd_avg_pc"], style["sgd_decay"])],
               loc="lower center", bbox_to_anchor=(.53, .955), ncol=3, columnspacing=3, handlelength=2.4)

    # Table of masks meeting each target by pass 50: the 0.1 SE columns, then the 0.03 SE columns.
    tab = fig.add_subplot(gs[1, :])
    tab.axis("off")
    top = tab.get_position().y1 + .015
    fig.add_artist(Line2D([.0, 1.0], [top, top], transform=fig.transFigure, color=RULE, lw=.8))
    rows_y = (top - .05, top - .115, top - .18)
    fig.text(.0, (rows_y[1] + rows_y[2]) / 2 + .022, "Masks meeting target", fontsize=8.2, weight="bold",
             va="center", color=INK)
    fig.text(.0, (rows_y[1] + rows_y[2]) / 2 - .03, "by pass 50", fontsize=7.8, va="center", color=AXIS)
    label_x = .29
    fig.text(label_x, rows_y[0], "Visible labels", fontsize=7.8, weight="bold", va="center", color=AXIS)
    for s, y in (("svrg", rows_y[1]), ("sgd_avg_pc", rows_y[2])):
        label, color, marker, _ = style[s]
        fig.add_artist(Line2D([label_x + .008], [y], transform=fig.transFigure, ls="", marker=marker,
                              color=color, ms=4.2))
        fig.text(label_x + .03, y, label, fontsize=7.8, va="center", color=INK)
    fig.add_artist(Line2D([label_x - .01, 1.0], [rows_y[1] - .033] * 2, transform=fig.transFigure,
                          color=RULE, lw=.6))
    fig.add_artist(Line2D([.745] * 2, [rows_y[2] - .035, rows_y[0] + .035], transform=fig.transFigure,
                          color=RULE, lw=.6))
    columns = {.1: (.47, .54, .605, .668), .03: (.795, .85, .911, .97)}
    for thr, xs in columns.items():
        t = targets[targets.threshold == thr]
        for xf, f, flabel in zip(xs, FRACTIONS, FRAC_LABELS):
            fig.text(xf, rows_y[0], flabel, ha="center", va="center", fontsize=7.8, weight="bold", color=AXIS)
            for s, y in (("svrg", rows_y[1]), ("sgd_avg_pc", rows_y[2])):
                r = t[(t.solver == s) & (t.fraction == f)].iloc[0]
                fig.text(xf, y, f"{int(r.reached_stay)}/{int(r.eligible_masks)}", ha="center", va="center",
                         fontsize=7.8, color=INK)
    _save(fig, "r42_precision", _r42_data(curves, targets))
    plt.close(fig)


def r43_recall():
    import matplotlib.pyplot as plt
    p = adam_paired()
    fig, ax = plt.subplots(figsize=(5.5, 2.07))
    style = {"accuracy_pct": (0, BLUE, "o", 5.5), "low_group_recall_pct": (1, PURPLE, "D", 5)}
    rows = [(FRACTIONS.index(round(r.fraction, 2)), *style[r.metric][:1], r.mean_delta, r.ci95_low, r.ci95_high,
             *style[r.metric][1:]) for _, r in p.iterrows()]
    _forest(ax, rows, FRAC_LABELS, (-.2, .2), (-10, 12.4), range(-10, 13, 2))
    ax.set_ylabel("Visible labels")
    ax.set_xlabel("Paired difference, SVRG − Adam (pp)")
    _directions(ax, "Adam higher", "SVRG higher")
    _legend(ax, [_marker(BLUE, "o", "Test accuracy"), _marker(PURPLE, "D", "Mean recall on digits 0–4", 5)],
            y=1.11)
    _save(fig, "r43_recall", p.reset_index(drop=True))
    plt.close(fig)


def _r41_data(mlp=None, lg=None) -> pd.DataFrame:
    return pd.concat([mlp_paired() if mlp is None else mlp, logistic_paired() if lg is None else lg],
                     ignore_index=True)


def _r42_data(curves=None, targets=None) -> pd.DataFrame:
    curves = precision_curves() if curves is None else curves
    targets = passes_to_target() if targets is None else targets
    return pd.concat([curves.assign(panel="a"), targets.assign(panel="b/c")], ignore_index=True)


# Name -> function that recomputes the plotted numbers; report_checks compares these with figures/data/.
FIGURES = {"r41_accuracy": _r41_data, "r42_precision": _r42_data,
           "r43_recall": lambda: adam_paired().reset_index(drop=True)}


def run(jobs: int | None = None):
    _configure()
    r41_accuracy()
    r42_precision()
    r43_recall()
    print(f"Wrote the three report figures (PDF, PNG and plotted data) to {OUT.relative_to(C.ROOT)}/", flush=True)


if __name__ == "__main__":
    run()
