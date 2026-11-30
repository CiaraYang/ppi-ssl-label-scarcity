"""Draw publication figures from the archived or regenerated study tables."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

from ppi_svrg.report_tables import SCENARIOS, name

COLORS = {
    "ppi_only": "#243e68", "soft_distill": "#747787", "original_svrg": "#087d73",
    "subsampled_svrg": "#b64b26", "adam": "#7858a0",
}
MARKERS = {"ppi_only": "s", "soft_distill": "^", "original_svrg": "o", "subsampled_svrg": "D", "adam": "o"}
MAIN_METHODS = ("ppi_only", "soft_distill", "original_svrg", "subsampled_svrg")
SNAPSHOTS = ("original_svrg", "subsampled_svrg")
INK = "#202b39"
GRID = "#d9e0e7"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.3, "text.color": INK, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "axes.titleweight": "semibold", "axes.spines.right": False,
    "axes.spines.top": False, "axes.edgecolor": "#9aa7b7", "axes.axisbelow": True,
    "xtick.color": "#45536a", "ytick.color": "#45536a", "grid.color": GRID, "grid.linewidth": .65,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
}


def finish(fig, out, slug, title, note):
    fig.savefig(out / f"{slug}.png", dpi=215, facecolor="white", bbox_inches="tight", pad_inches=.2)
    fig.savefig(out / f"{slug}.pdf", facecolor="white", bbox_inches="tight", pad_inches=.2,
                metadata={"Title": title, "CreationDate": None, "ModDate": None})
    plt.close(fig)
    return slug, title, note


def plot_steps(source, out):
    summary = source("snapshot_sweep", "summary")
    fixed = summary[summary.checkpoint.str.startswith("step_")]
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.45), gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=.08, right=.98, bottom=.15, top=.76, wspace=.24)
    ranges = (fixed, fixed[fixed.updates >= 250])
    for ax, data, title in zip(axes, ranges, ("All nine checkpoints", "250–500 updates")):
        for method in MAIN_METHODS:
            arm = data[data.method == method].sort_values("updates")
            ax.plot(arm.updates, arm.accuracy_pct, color=COLORS[method], marker=MARKERS[method],
                    linewidth=1.9, markersize=4.6, label=name(method))
        ax.set_xticks(sorted(data.updates.unique()))
        ax.set(xlabel="Student updates", ylabel="Mean test accuracy (%)", title=title)
        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .91), ncol=4, columnspacing=1.3)
    return finish(fig, out, "fig_01_accuracy_by_update", "Figure 1. Accuracy by update count in severe MNAR",
                  "Means across the 20 paired masks. Each student follows a fixed learning-rate and "
                  "teacher-weight schedule. The right panel expands the later checkpoints.")


def plot_effects(source, out):
    pairs = source("snapshot_sweep", "paired_comparisons").query(
        "baseline == 'ppi_only' and metric == 'accuracy_pct' and horizon >= 150"
    )
    tests = source("snapshot_sweep", "win_windows")[["horizon", "method", "condition", "p_win_all_holm"]]
    pairs = pairs.merge(tests, on=["horizon", "method", "condition"], validate="one_to_one")
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.55), sharey=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.16, top=.77, wspace=.1)
    for ax, condition, title in zip(axes, ("same_steps", "same_work"), ("Same updates", "Same gradient cap")):
        data = pairs[pairs.condition == condition]
        for method, offset in zip(SNAPSHOTS, (-3.2, 3.2)):
            arm = data[data.method == method].sort_values("horizon")
            color = COLORS[method]
            x, y = arm.horizon + offset, arm.mean_delta
            ax.plot(x, y, color=color, alpha=.54, lw=1.12)
            ax.errorbar(x, y, yerr=[y - arm.ci95_low, arm.ci95_high - y],
                        color=color, fmt="none", capsize=2.2, alpha=.78, lw=1.02)
            for is_win, rows in arm.groupby(arm.p_win_all_holm < .05, sort=False):
                ax.scatter(rows.horizon + offset, rows.mean_delta, marker=MARKERS[method],
                           edgecolors=color, facecolors=color if is_win else "white",
                           linewidths=1.15, s=32, zorder=5)
        ax.axhline(0, color="#607186", lw=1)
        ax.set_xticks(sorted(data.horizon.unique()))
        ax.set(xlabel="SVRG student updates", title=title)
        ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(7))
    axes[0].set_ylabel("Accuracy difference vs PPI-only (pp)")
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle="-", label=name(m)) for m in SNAPSHOTS]
    handles.append(Line2D([], [], color=INK, linestyle="none", marker="o", label="Filled markers beat both baselines"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .92), ncol=3, columnspacing=1.6)
    return finish(fig, out, "fig_02_paired_accuracy_gains", "Figure 2. Accuracy gains over PPI-only",
                  "Pointwise paired 95% t intervals. Filled markers indicate a joint Holm p below 0.05 "
                  "against both PPI-only and soft distillation. The 100-step scores and contrasts are "
                  "included in Figure 1 and the sweep CSVs.")


def plot_work(source, out):
    windows = source("snapshot_sweep", "win_windows").query("condition == 'same_steps'")
    work = source("snapshot_sweep", "summary")
    control = work[(work.method == "ppi_only") & work.checkpoint.str.startswith("step_")].sort_values("updates")
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.15))
    fig.subplots_adjust(left=.09, right=.98, top=.75, bottom=.16, wspace=.25)
    ax, extra = axes
    ax.plot(control.updates, control.gradient_examples / 1000, marker="s", color=COLORS["ppi_only"],
            linewidth=1.8, markersize=4, label="PPI-only / soft distillation")
    for method in SNAPSHOTS:
        arm = windows[windows.method == method].sort_values("horizon")
        color, marker = COLORS[method], MARKERS[method]
        ax.plot(arm.horizon, arm.svrg_gradient_examples / 1000, marker=marker, color=color, linewidth=1.8,
                markersize=4, label=name(method))
        ratio = 100 * (arm.svrg_gradient_examples / arm.baseline_gradient_examples - 1)
        extra.plot(arm.horizon, ratio, marker=marker, color=color, linewidth=1.8, markersize=4)
    ax.set(ylabel="Sample gradients (thousands)", title="Total gradient work")
    extra.set(ylabel="Extra sample gradients (%)", title="Overhead at the same update count")
    extra.axhline(0, color="#607186", lw=1)
    for axis in axes:
        axis.set(xlabel="Student updates")
        axis.set_xticks(sorted(control.updates.unique()))
        axis.grid(axis="y")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .91), ncol=3, columnspacing=1.5)
    return finish(fig, out, "fig_03_sample_gradient_budget", "Figure 3. Gradient work by snapshot size",
                  "The ledger includes the labeled gradient, the labeled teacher correction and the "
                  "reference batch at each refresh. The budget counts sample gradients.")


def plot_missingness(source, out):
    frame = source("fair_ipw", "summary")
    frame = frame[frame.checkpoint == "same_budget"]
    positions = np.arange(len(SCENARIOS))
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.35))
    fig.subplots_adjust(left=.08, right=.98, bottom=.2, top=.75, wspace=.25)
    for ax, metric, scale, ylabel, title in zip(
        axes, ("macro_f1_mean", "low_group_recall_pct_mean"), (100, 1),
        ("Macro-F1 (×100)", "Mean recall for digits 0–4 (%)"), ("Macro-F1", "Recall for digits 0–4"),
    ):
        for method, offset in (("adam", -.11), ("ppi_only", .11)):
            arm = frame[frame.method == method].set_index("scenario").loc[list(SCENARIOS)]
            ax.plot(positions + offset, scale * arm[metric], marker=MARKERS[method],
                    color=COLORS[method], linewidth=1.7, markersize=5.5, label=name(method))
        ax.set_xticks(positions, ["MCAR", "MAR\n(teacher confidence)", "Mild MNAR", "Severe MNAR"])
        ax.set(ylabel=ylabel, title=title)
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .91), ncol=2)
    return finish(fig, out, "fig_a1_missingness", "Figure A1. Performance under four label mechanisms",
                  "Fair-IPW study, five masks per mechanism and a common cap of 281,600 sample gradients. "
                  "The PPI-only arm has unit training weights.")


def plot_mechanism_effects(source, out):
    pairs = source("step_budget", "paired_comparisons").query(
        "baseline == 'ppi_only' and metric == 'accuracy_pct' and checkpoint != 'same_work'"
    ).copy()
    pairs["updates"] = pairs.checkpoint.str.removeprefix("updates_").astype(int)
    wins = source("step_budget", "win_windows")[["scenario", "checkpoint", "p_win_all_holm"]]
    pairs = pairs.merge(wins, on=["scenario", "checkpoint"], validate="one_to_one")
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.2), sharey=True, sharex=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.13, top=.86, hspace=.32, wspace=.13)
    color = COLORS["original_svrg"]
    for ax, (scenario, title) in zip(axes.flat, SCENARIOS.items()):
        data = pairs[pairs.scenario == scenario].sort_values("updates")
        ax.axhline(0, color="#607186", lw=1)
        low, high = data.mean_delta - data.ci95_low, data.ci95_high - data.mean_delta
        ax.errorbar(data.updates, data.mean_delta, yerr=[low, high], color=color, lw=1.15, capsize=2, fmt="-o",
                    markersize=4, markerfacecolor="white")
        wins = data[data.p_win_all_holm < .05]
        ax.scatter(wins.updates, wins.mean_delta, color=color, s=27, zorder=5)
        ax.set(title=title)
        ax.set_xticks([50, 150, 250, 350, 450, 550])
        ax.grid(axis="y")
    fig.supxlabel("Student updates", x=.53, y=.043, fontsize=10.5)
    fig.supylabel("PPI-SVRG minus PPI-only (accuracy pp)", x=.017, y=.49, fontsize=10.5)
    fig.legend(handles=[Line2D([], [], marker="o", color=color, linestyle="none",
                              label="Filled markers beat all three baselines")],
               loc="upper center", bbox_to_anchor=(.5, .98))
    return finish(fig, out, "fig_c1_cross_mechanism_sweep", "Figure C1. Earlier four-mechanism step-budget sweep",
                  "Five development masks per mechanism. Error bars are nominal paired 95% intervals. "
                  "Filled markers denote joint significance after Holm correction across mechanisms and horizons.")


def draw_figures(source, out):
    with plt.rc_context(STYLE):
        return [plot(source, out) for plot in (plot_steps, plot_effects, plot_work,
                                              plot_missingness, plot_mechanism_effects)]
