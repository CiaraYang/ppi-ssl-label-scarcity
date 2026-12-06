"""Figures from results/all_runs.csv and the tuning JSON/CSV files (no experiment numbers are typed in here).

Main
    fig1_equal_budget      forest plot, equal gradient budget: MLP snapshot minus bounded PPI; logistic SVRG minus
                           Adam and minus averaged SGD (fixed opponents, not a best-of chosen on test)
    fig2_budget_curves     test accuracy vs gradient budget: MLP severe MNAR, MLP MCAR, logistic severe MNAR lambda 0.5
    fig3_precision_vs_acc  logistic: objective suboptimality vs test accuracy along each solver's trajectory
Supplement
    s1_ppi_stability       original vs bounded PPI vs soft distillation along MLP training (severe MNAR)
    s2_learning_rates      validation accuracy over each learning-rate grid (development masks), chosen values marked
    s3_delayed_snapshot    delayed-start snapshot minus delayed bounded PPI at equal gradients
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ppi_mnar import core as C
from ppi_mnar import runs as RU

FIG = C.ROOT / "figures"
SCEN = {"mnar_severe": "Severe MNAR", "mcar": "MCAR"}
# fixed categorical order (Okabe-Ito); colour follows the method, never its rank
COLOR = {"soft_distill": "#009E73", "ppi": "#000000", "ppi_unbounded": "#999999",
         "snapshot_standard": "#0072B2", "snapshot_light": "#E69F00",
         "sgd_const": "#999999", "sgd_decay": "#E69F00", "adam": "#0072B2", "svrg": "#D55E00", "sgd_avg": "#009E73",
         "exact": "#000000", "soft_distill_exact": "#CC79A7"}
NAME = {"soft_distill": "Soft distillation", "ppi": "Bounded PPI", "ppi_unbounded": "Original PPI (unbounded)",
        "snapshot_standard": "Snapshot (standard)", "snapshot_light": "Snapshot (light)",
        "svrg_pool": "SVRG on pool term", "labelled_svrg": "SVRG on labelled term",
        "sgd_const": "SGD (constant lr)", "sgd_decay": "SGD (1/t decay)", "adam": "Adam", "svrg": "SVRG",
        "sgd_avg": "Averaged SGD", "exact": "Exact PPI solution", "soft_distill_exact": "Exact soft distillation"}
MARKER = {"svrg": "o", "adam": "s", "sgd_avg": "^", "sgd_decay": "D", "sgd_const": "v",
          "snapshot_standard": "o", "snapshot_light": "s"}
CURVE_SOLVERS = ("adam", "sgd_avg", "sgd_decay", "svrg")     # constant-step SGD: tables only (far below the others)
OPPONENTS = ("adam", "sgd_avg")                              # fixed logistic opponents in Figure 1
MLP_HORIZON = 500
LOGISTIC_BUDGETS = (20.0, 50.0)
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "lines.linewidth": 1.8, "font.size": 9, "legend.frameon": False})


def save(fig, name):
    (FIG / name).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def ci(ax, pos, r, color, marker, horizontal=True, **kw):
    err = [[r.mean_delta - r.ci95_low], [r.ci95_high - r.mean_delta]]
    if horizontal:
        ax.errorbar(r.mean_delta, pos, xerr=err, fmt=marker, color=color, capsize=3, **kw)
    else:
        ax.errorbar(pos, r.mean_delta, yerr=err, fmt=marker, color=color, capsize=3, **kw)


def masks(runs, experiment_id):
    s = sorted(runs[runs.experiment_id == experiment_id].seed.unique())
    return f"masks {s[0]}-{s[-1]}, n = {len(s)}"


# ----------------------------------------------------------------------------- main figures

def fig1_equal_budget(runs):
    mlp = [(s, a) for s in SCEN for a in ("snapshot_standard", "snapshot_light")]
    lin = [(lam, b, o) for lam in (0.5, 1.0) for b in LOGISTIC_BUDGETS for o in OPPONENTS]
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.4), gridspec_kw={"height_ratios": [len(mlp), len(lin)]})
    ax, labels = axes[0], []
    for i, (scen, arm) in enumerate(mlp):
        r = RU.paired(runs, "mlp_study", arm, "ppi", (MLP_HORIZON,), "same_budget", by=("scenario",))
        ci(ax, -i, r[r.scenario == scen].iloc[0], COLOR[arm], MARKER[arm])
        labels.append(f"{NAME[arm]} - bounded PPI | {SCEN[scen]}")
    ax.set_yticks(-np.arange(len(mlp)), labels)
    ax.set_title(f"MLP ({masks(runs, 'mlp_study')}): budget = what the snapshot spends in {MLP_HORIZON} updates;\n"
                 "bounded PPI evaluated at floor(that budget / 512) updates", fontsize=9, loc="left")
    ax, labels = axes[1], []
    sub = runs[runs.scenario == "mnar_severe"]
    for i, (lam, b, opp) in enumerate(lin):
        r = RU.paired(sub, "convex_accuracy", "svrg", opp, (b,), "same_budget")
        ci(ax, -i, r[r.lam == lam].iloc[0], COLOR[opp], MARKER[opp])
        labels.append(f"SVRG - {NAME[opp]} | lambda {lam:g}, {b:g} passes")
    ax.set_yticks(-np.arange(len(lin)), labels)
    for k in range(1, len(lin) // len(OPPONENTS)):
        ax.axhline(-k * len(OPPONENTS) + 0.5, color="#cccccc", lw=0.6)
    ax.set_title(f"Logistic PPI, severe MNAR (confirmation {masks(runs, 'convex_accuracy')}): same effective passes,\n"
                 "SVRG snapshot cost included. SVRG vs Adam also changes the update rule, not only the snapshot",
                 fontsize=9, loc="left")
    for ax in axes:
        ax.axvline(0, color="#555555", lw=1, ls="--")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Test accuracy difference (pp); > 0 favours the snapshot method")
    fig.suptitle("Equal gradient budget: paired mean difference and 95% t interval\n"
                 "(per-comparison intervals, no multiplicity correction)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig1_equal_budget")


def fig2_budget_curves(runs, lam=0.5, ylow=72.0):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    m = runs[(runs.experiment_id == "mlp_study") & (runs.updates % 25 == 0)]
    for ax, scen in zip(axes[:2], SCEN):
        for arm in ("soft_distill", "ppi", "snapshot_standard", "snapshot_light"):
            g = m[(m.scenario == scen) & (m.method == arm)].groupby("updates")
            ax.plot(g.budget.mean() / 1e3, g.accuracy_pct.mean(), color=COLOR[arm], label=NAME[arm],
                    lw=2.2 if arm == "ppi" else 1.4, ls="--" if arm == "soft_distill" else "-")
        ax.set_xlabel("Per-image gradients (thousands)")
        ax.set_title(f"MLP, {SCEN[scen]} ({masks(runs, 'mlp_study')})", fontsize=9)
        ax.set_ylim(80, None)
    axes[0].set_ylabel("Test accuracy (%), mean over masks")
    axes[1].legend(fontsize=7, loc="lower right")
    ax = axes[2]
    c = runs[(runs.experiment_id == "convex_accuracy") & (runs.scenario == "mnar_severe") & (runs.lam == lam)]
    for solver in CURVE_SOLVERS:
        g = c[c.method == solver].groupby("budget").accuracy_pct.mean()
        ax.plot(g.index, g.clip(lower=ylow + 0.3).values, marker=MARKER[solver], ms=3.5, color=COLOR[solver],
                label=NAME[solver], lw=2.2 if solver == "svrg" else 1.3)
        for b, v in g[g < ylow].items():
            ax.plot([b], [ylow + 0.3], marker="v", ms=7, color=COLOR[solver], ls="none")
            ax.annotate(f"off scale: {v:.1f}% at {b:g} pass", (b, ylow + 0.3), textcoords="offset points",
                        xytext=(9, 0), fontsize=7, color=COLOR[solver], va="center")
    ax.axhline(c[c.method == "exact"].accuracy_pct.mean(), color=COLOR["exact"], ls="--", lw=1.1, label=NAME["exact"])
    ref = runs[(runs.experiment_id == "convex_reference") & (runs.scenario == "mnar_severe")]
    if len(ref):
        ax.axhline(ref.accuracy_pct.mean(), color=COLOR["soft_distill_exact"], ls=":", lw=1.6,
                   label=NAME["soft_distill_exact"] + "\n(other objective, fully optimised)")
    ax.set_ylim(ylow, None)
    ax.set_xscale("log")
    ax.set_xticks(sorted(c.budget.dropna().unique()))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Effective passes (SVRG snapshot cost included), log scale")
    ax.set_title(f"Logistic PPI lambda {lam:g}, severe MNAR\n(confirmation {masks(runs, 'convex_accuracy')})", fontsize=9)
    ax.legend(fontsize=6.5, loc="center right")
    fig.suptitle("Test accuracy against gradient budget", fontsize=10)
    fig.tight_layout()
    save(fig, "fig2_budget_curves")


def fig3_precision_vs_acc(runs, floor=1e-6):
    base = runs[(runs.experiment_id == "convex_accuracy") & (runs.scenario == "mnar_severe")]
    c = base[base.method.isin(CURVE_SOLVERS) & (base.budget >= 2)]   # at 1 pass SVRG has only paid for its first snapshot
    lams = sorted(c.lam.unique())
    fig, axes = plt.subplots(1, len(lams), figsize=(9.6, 3.8), sharey=True)
    for ax, lam in zip(axes, lams):
        g = c[c.lam == lam].assign(ls=lambda x: np.log10(x.suboptimality.clip(lower=floor)))
        for solver in CURVE_SOLVERS:
            t = g[g.method == solver].groupby("budget").agg(x=("ls", "mean"), y=("accuracy_pct", "mean"))
            ax.plot(10 ** t.x, t.y, marker=MARKER[solver], ms=3.5, color=COLOR[solver], label=NAME[solver],
                    lw=2.0 if solver == "svrg" else 1.3)
            for b in (2.0, 50.0):
                ax.annotate(f"{b:g}p", (10 ** t.x[b], t.y[b]), textcoords="offset points", xytext=(3, 3), fontsize=6.5,
                            color=COLOR[solver])
        ax.axhline(base[(base.lam == lam) & (base.method == "exact")].accuracy_pct.mean(), color=COLOR["exact"],
                   ls="--", lw=1, label=NAME["exact"])
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel(f"Objective suboptimality (geometric mean over masks; floor {floor:g})\n<- less precise    more precise ->")
        ax.set_title(f"lambda = {lam:g}")
    axes[0].set_ylabel("Test accuracy (%), mean over masks")
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Logistic PPI, severe MNAR (confirmation {masks(runs, 'convex_accuracy')}): does a more precise optimum "
                 "predict better?\nEach line is one solver from 2 to 50 passes (p = passes); observed association, "
                 "not a causal test", fontsize=9.5)
    fig.tight_layout()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=8)
    save(fig, "fig3_precision_vs_acc")


# ----------------------------------------------------------------------------- supplementary figures

def s1_ppi_stability(runs):
    d = runs[(runs.experiment_id == "mlp_study") & (runs.scenario == "mnar_severe") & (runs.updates % 25 == 0)]
    curves = pd.read_csv(C.RESULTS_DIR / "mlp" / "curves.csv")      # logit norm is an MLP-only diagnostic column
    curves = curves[(curves.scenario == "mnar_severe") & (curves.updates % 25 == 0)]
    lrs = d.groupby("method").lr.first()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for arm in ("soft_distill", "ppi_unbounded", "ppi"):
        for ax, (src, col, label) in zip(axes, ((d[d.method == arm], "accuracy_pct", "Test accuracy (%)"),
                                                (curves[curves.arm == arm], "logit_norm_labelled", "Mean logit norm on labelled images"))):
            g = src.groupby("updates")[col]
            m, h = g.mean(), 1.96 * g.std() / np.sqrt(g.count())
            ax.plot(m.index, m, color=COLOR[arm], label=f"{NAME[arm]} ({lrs[arm]:g}x lr)")
            ax.fill_between(m.index, m - h, m + h, color=COLOR[arm], alpha=0.15, lw=0)
            ax.set_ylabel(label)
            ax.set_xlabel("Updates")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"MLP, severe MNAR: original PPI is tuned to a {lrs['ppi'] / lrs['ppi_unbounded']:g}x smaller learning "
                 "rate than bounded PPI and still inflates labelled logits", fontsize=9.5)
    fig.tight_layout()
    save(fig, "supplement/s1_ppi_stability")


def s2_learning_rates():
    R = C.RESULTS_DIR
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5))
    t = json.loads((R / "mlp_tune" / "chosen_lr.json").read_text(encoding="utf-8"))
    sc = pd.DataFrame([{"arm": k.split("@")[0], "lr": int(k.split("@")[1]), "v": v} for k, v in t["score"].items()])
    ax = axes[0]
    for arm in ("soft_distill", "ppi_unbounded", "ppi", "snapshot_standard", "snapshot_light"):
        g = sc[sc.arm == arm].sort_values("lr")
        ax.plot(g.lr, g.v, marker="o", ms=3, color=COLOR[arm], label=NAME[arm])
        ax.plot([t["chosen"][arm]], g[g.lr == t["chosen"][arm]].v, marker="*", ms=12, color=COLOR[arm], ls="none")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Adam learning rate (multiple of 3e-4)")
    ax.set_ylabel("Mean validation accuracy (%)")
    ax.set_title("MLP\n(dev masks; updates 200/350/500, both scenarios)", fontsize=9)
    ax.legend(fontsize=6.5)
    a = json.loads((R / "accuracy" / "convex_chosen_lr.json").read_text(encoding="utf-8"))
    cs = pd.DataFrame([dict(zip(("lam", "scenario", "solver", "lr"), k.split("|")), v=v) for k, v in a["score"].items()])
    cs["lr"] = cs.lr.astype(float)
    edge = R / "accuracy" / "convex_edge_check.csv"
    ext = pd.read_csv(edge) if edge.is_file() else None
    for ax, lam in zip(axes[1:], ("0.5", "1")):
        for solver in ("sgd_const", "sgd_decay", "adam", "sgd_avg", "svrg"):
            g = cs[(cs.lam == lam) & (cs.scenario == "mnar_severe") & (cs.solver == solver)].sort_values("lr")
            ax.plot(g.lr, g.v, marker="o", ms=3, color=COLOR[solver], label=NAME[solver])
            ch = a["chosen"][lam]["mnar_severe"][solver]
            ax.plot([ch], g[g.lr == ch].v, marker="*", ms=12, color=COLOR[solver], ls="none")
            if ext is not None:
                e = ext[(ext.lam == float(lam)) & (ext.solver == solver) & ext.extension.astype(bool)].sort_values("lr")
                if len(e):
                    e = pd.concat([e, g.head(1).rename(columns={"v": "validation_accuracy_pct"})])
                    ax.plot(e.lr, e.validation_accuracy_pct, marker="o", ms=5, mfc="white", color=COLOR[solver], ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("Learning rate")
        ax.set_title(f"Logistic PPI lambda {lam}, severe MNAR\n(dev masks; 5/10/20 passes)", fontsize=9)
    axes[1].set_ylabel("Mean validation accuracy (%)")
    axes[2].legend(fontsize=6.5)
    note = ("\nHollow points: post-hoc check below the original grid, development masks only; chosen values unchanged."
            if ext is not None else "")
    fig.suptitle("Learning-rate selection by validation accuracy (stars = chosen value)." + note, fontsize=9)
    fig.tight_layout()
    save(fig, "supplement/s2_learning_rates")


def s3_delayed_snapshot(runs, hz=(200, 350, 500)):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for ax, scen in zip(axes, SCEN):
        for k, arm in enumerate(("snapshot_standard", "snapshot_light")):
            r = RU.paired(runs, "mlp_delayed", arm, "ppi", hz, "same_budget", by=("scenario",))
            r = r[r.scenario == scen].set_index("horizon")
            for h in hz:
                ci(ax, h + (k - 0.5) * 16, r.loc[h], COLOR[arm], MARKER[arm], horizontal=False,
                   label=NAME[arm] if h == hz[0] else None)
        ax.axhline(0, color="#555555", lw=1, ls="--")
        ax.set_xticks(hz)
        ax.set_xlim(hz[0] - 60, hz[-1] + 60)
        ax.set_xlabel("Snapshot-branch total updates (budget = what it spends)")
        ax.set_title(f"{SCEN[scen]}, equal gradient budget")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test accuracy minus bounded PPI (pp)")
    axes[1].legend(loc="lower right", fontsize=8)
    lr = runs[(runs.experiment_id == "mlp_delayed") & (runs.method == "ppi")].lr.iloc[0]
    fig.suptitle(f"MLP, delayed snapshot: 100 shared bounded-PPI updates, then branch (control branch at {lr:g}x lr)\n"
                 f"Paired mean difference and 95% t interval ({masks(runs, 'mlp_delayed')})", fontsize=9.5)
    fig.tight_layout()
    save(fig, "supplement/s3_delayed_snapshot")


def run():
    runs = RU.build()
    fig1_equal_budget(runs)
    fig2_budget_curves(runs)
    fig3_precision_vs_acc(runs)
    s1_ppi_stability(runs)
    s2_learning_rates()
    s3_delayed_snapshot(runs)
    from ppi_mnar import tables
    tables.run()
    print(f"Wrote figures to {FIG} and tables to {C.RESULTS_DIR / 'summary.md'}", flush=True)
