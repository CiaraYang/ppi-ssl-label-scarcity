"""Figures (figures/*.png, *.pdf) and the summary tables (results/summary.md) from results/."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ppi_mnar import core as C

FIG = C.ROOT / "figures"
SCEN = {"mnar_severe": "Severe MNAR", "mcar": "MCAR"}
# fixed categorical order (Okabe-Ito); colour follows the method, never its rank
COLOR = {"soft_distill": "#0072B2", "ppi": "#D55E00", "ppi_unbounded": "#999999", "ppi_w05": "#CC79A7",
         "ppi_strat": "#009E73", "brier_ppi": "#E69F00", "gyx_standard": "#56B4E9", "gyx_light": "#F0E442",
         "svrg_pool": "#000000", "alpha_svrg": "#8C564B", "labelled_svrg": "#7F3C8D",
         "sgd_const": "#999999", "sgd_decay": "#E69F00", "adam": "#0072B2", "svrg": "#D55E00", "exact": "#000000"}
NAME = {"soft_distill": "Soft distillation", "ppi": "Bounded PPI", "ppi_unbounded": "Original PPI (unbounded)",
        "ppi_w05": "PPI, class weights^0.5", "ppi_strat": "PPI, stratified batch", "brier_ppi": "PPI, Brier loss",
        "gyx_standard": "PPI-SVRG (archived, standard)", "gyx_light": "PPI-SVRG (archived, light)",
        "svrg_pool": "SVRG on pool term", "alpha_svrg": "alpha-SVRG", "labelled_svrg": "SVRG on labelled term",
        "sgd_const": "SGD (constant lr)", "sgd_decay": "SGD (1/t decay)", "adam": "Adam", "svrg": "SVRG", "exact": "Exact solution"}
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "lines.linewidth": 1.8, "font.size": 9, "legend.frameon": False})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def mean_curve(d, x, y):
    """Average over masks at each update on the common evaluation grid; x is the mean of column x at that update
    (compute differs slightly between masks because the labelled count does)."""
    d = d[d.updates % 25 == 0]
    g = d.groupby("updates")
    m, s, n = g[y].mean(), g[y].std(), g[y].count()
    return g[x].mean().values, m.values, 1.96 * (s / np.sqrt(n)).values


def fig_lr(tune):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=False)
    for ax, (scen, title) in zip(axes, SCEN.items()):
        d = tune[(tune.scenario == scen) & (tune.updates == 1000)]
        for arm in ("soft_distill", "ppi", "ppi_unbounded"):
            g = d[d.arm == arm].groupby("lr_mult").accuracy_pct.mean()
            ax.plot(g.index, g.values, marker="o", color=COLOR[arm], label=NAME[arm])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Adam learning rate (x 3e-4)")
        ax.set_title(f"{title}: test accuracy after 1,000 updates")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].legend()
    save(fig, "fig1_learning_rate_and_unbounded_ppi")


def fig_mechanism(curves):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    d = curves[curves.scenario == "mnar_severe"]
    for arm in ("soft_distill", "ppi_unbounded", "ppi"):
        a = d[d.arm == arm]
        for ax, col, label in zip(axes, ("accuracy_pct", "logit_norm_labelled", "p_teacher_class_on_teacher_wrong_0_4"),
                                  ("Test accuracy (%)", "Mean logit norm on labelled images",
                                   "P(teacher's class)\non teacher-wrong 0-4 labels")):
            x, m, h = mean_curve(a, "updates", col)
            ax.plot(x, m, color=COLOR[arm], label=NAME[arm])
            ax.fill_between(x, m - h, m + h, color=COLOR[arm], alpha=0.15, lw=0)
            ax.set_ylabel(label)
            ax.set_xlabel("Updates")
    axes[2].set_yscale("log")
    axes[0].legend()
    fig.suptitle("Severe MNAR: the unbounded PPI rectifier pushes the student away from the teacher on labelled images", y=1.04)
    save(fig, "fig2_unbounded_ppi_mechanism")


def fig_snapshot_curves(curves):
    arms = ("soft_distill", "ppi", "gyx_standard", "gyx_light", "svrg_pool", "alpha_svrg", "labelled_svrg")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for row, (scen, title) in enumerate(SCEN.items()):
        d = curves[curves.scenario == scen]
        for col, (xcol, xlabel) in enumerate((("updates", "Updates"), ("gradient_examples", "Per-image gradients (millions)"))):
            ax = axes[row, col]
            for arm in arms:
                a = d[d.arm == arm]
                x, m, _ = mean_curve(a, xcol, "accuracy_pct")
                ax.plot(x / (1e6 if col else 1), m, color=COLOR[arm], label=NAME[arm], lw=2.4 if arm == "ppi" else 1.4)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Test accuracy (%)")
            ax.set_title(f"{title}: accuracy vs {'updates' if col == 0 else 'compute'}")
            lo = d[d.arm.isin(("ppi", "soft_distill"))].groupby(["arm", "updates"]).accuracy_pct.mean().min()
            ax.set_ylim(lo - 4, None)
    axes[0, 0].legend(ncol=2, fontsize=7)
    save(fig, "fig3_snapshot_arms_accuracy")


def fig_paired(paired):
    arms = ("gyx_standard", "gyx_light", "svrg_pool", "alpha_svrg", "labelled_svrg", "ppi_w05", "ppi_strat", "brier_ppi")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (scen, title) in zip(axes, SCEN.items()):
        d = paired[(paired.scenario == scen) & (paired.control == "ppi") & (paired.metric == "accuracy_pct") & (paired.horizon == 500)]
        for i, arm in enumerate(arms):
            for j, cond in enumerate(("same_updates", "same_budget")):
                r = d[(d.arm == arm) & (d.condition == cond)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = i + (0.18 if j else -0.18)
                ax.errorbar(r.mean_delta, y, xerr=[[r.mean_delta - r.ci95_low], [r.ci95_high - r.mean_delta]],
                            fmt="o" if j == 0 else "s", color=COLOR[arm], mfc="white" if j else COLOR[arm], capsize=2)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([NAME[a] for a in arms])
        ax.set_xlabel("Accuracy minus bounded PPI at 500 updates (pp, 95% CI)")
        ax.set_title(title)
    fig.suptitle("Difference from bounded PPI over 20 masks (filled circle: same updates, open square: same compute)", y=1.02)
    save(fig, "fig4_paired_vs_bounded_ppi")


def fig_noise(noise):
    fig, ax = plt.subplots(figsize=(6, 3))
    est = ("pool_svrg", "labelled_svrg", "both")
    labels = {"pool_svrg": "Snapshot on pool term", "labelled_svrg": "Snapshot on labelled term", "both": "Both"}
    colors = {"pool_svrg": "#000000", "labelled_svrg": "#7F3C8D", "both": "#D55E00"}
    steps = sorted(noise.updates.unique())
    width = 0.13
    for k, (scen, title) in enumerate(SCEN.items()):
        for i, e in enumerate(est):
            g = noise[(noise.scenario == scen) & (noise.estimator == e)].groupby("updates").ratio_to_ppi.mean()
            xs = np.arange(len(steps)) + (k * 3 + i - 2.5) * width
            ax.bar(xs, g.reindex(steps).values, width, color=colors[e], alpha=1.0 if k == 0 else 0.45,
                   label=f"{labels[e]} ({title})")
    ax.axhline(1, color="black", lw=0.8)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([f"{s}" for s in steps])
    ax.set_xlabel("Updates (bounded PPI trajectory)")
    ax.set_ylabel("Gradient tr Cov / PPI")
    ax.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("Gradient noise of snapshot estimators relative to bounded PPI")
    save(fig, "fig5_snapshot_noise_reduction")


def fig_convex(conv):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for row, lam in enumerate((1.0, 0.5)):
        for col, (scen, title) in enumerate(SCEN.items()):
            ax = axes[row, col]
            d = conv[(conv.scenario == scen) & (conv.lam == lam)]
            for solver in ("sgd_const", "sgd_decay", "adam", "svrg"):
                g = d[d.solver == solver].groupby("passes").max_err_over_se.median()
                ax.plot(g.index, g.clip(lower=1e-4).values, color=COLOR[solver], label=NAME[solver])
            ax.axhline(0.1, color="black", lw=0.8, ls="--")
            ax.set_yscale("log")
            ax.set_title(f"{title}, lambda = {lam:g}")
            ax.set_ylabel("Distance to exact PPI solution (SE units)")
    for ax in axes[1]:
        ax.set_xlabel("Effective passes (snapshot cost included)")
    axes[0, 0].legend()
    fig.suptitle("Convex PPI (logistic regression): only SVRG reaches the PPI estimator within the budget")
    save(fig, "fig6_convex_convergence")


def fig_coverage(cov):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (scen, title) in zip(axes, SCEN.items()):
        d = cov[cov.scenario == scen]
        exact = 100 * d[d.estimator == "exact"].coverage.mean()
        for i, solver in enumerate(("sgd_const", "adam", "svrg")):
            g = d[d.estimator == solver].groupby("passes").coverage.mean() * 100
            ax.plot(g.index, g.values, marker="o", color=COLOR[solver], label=NAME[solver])
        ax.axhline(exact, color="black", lw=1, label=f"Exact PPI solution ({exact:.1f}%)")
        ax.axhline(95, color="black", lw=0.6, ls=":")
        ax.set_xlabel("Effective passes")
        ax.set_title(f"{title}: CI coverage (nominal 95%)")
    axes[0].set_ylabel("Coverage (%)")
    axes[0].legend(fontsize=7)
    save(fig, "fig7_convex_ci_coverage")


def fig_methods(methods):
    names = ("labelled_only", "soft_distill", "ppi_lam05", "ppi_lam1")
    label = {"labelled_only": "Labelled only", "soft_distill": "Soft distillation", "ppi_lam05": "PPI, lambda 0.5", "ppi_lam1": "PPI, lambda 1"}
    color = {"labelled_only": "#999999", "soft_distill": "#0072B2", "ppi_lam05": "#E69F00", "ppi_lam1": "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, metric, title in zip(axes, ("accuracy_pct", "low_group_recall_pct"), ("Test accuracy (%)", "Recall on digits 0-4 (%)")):
        for k, (scen, sname) in enumerate(SCEN.items()):
            d = methods[methods.scenario == scen]
            for i, nm in enumerate(names):
                v = d[f"{nm}_{metric}"]
                ax.bar(k + (i - 1.5) * 0.2, v.mean(), 0.18, yerr=1.96 * v.std() / np.sqrt(len(v)), color=color[nm],
                       label=label[nm] if k == 0 else None, capsize=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(list(SCEN.values()))
        ax.set_title(title)
        lo = min(methods[[f"{n}_{metric}" for n in names]].min())
        ax.set_ylim(lo - 2, None)
    axes[0].legend(fontsize=7)
    fig.suptitle("Logistic regression, exact solutions")
    save(fig, "fig8_convex_methods")


def fmt(r):
    return f"{r.mean_delta:+.2f} [{r.ci95_low:+.2f}, {r.ci95_high:+.2f}] ({int(r.better)}/{int(r.n)})"


def summary():
    lines = ["# Summary tables\n", "Paired 95% t intervals over 20 masks; (k/20) = masks where the first method is higher.\n"]
    p = C.RESULTS_DIR / "mlp" / "paired.csv"
    if p.is_file():
        paired = pd.read_csv(p)
        curves = pd.read_csv(C.RESULTS_DIR / "mlp" / "curves.csv")
        lines.append("\n## MLP: mean test accuracy (%) by updates\n\n")
        t = curves[curves.updates.isin((200, 350, 500, 1000))].pivot_table(index="arm", columns=["scenario", "updates"], values="accuracy_pct")
        lines.append(t.round(2).to_markdown() + "\n")
        for control in ("ppi", "soft_distill"):
            lines.append(f"\n## MLP: accuracy difference vs {NAME[control]} (pp)\n\n")
            rows = []
            for (scen, arm, cond), g in paired[(paired.control == control) & (paired.metric == "accuracy_pct")].groupby(["scenario", "arm", "condition"]):
                rows.append({"setting": SCEN[scen], "method": NAME[arm], "comparison": cond.replace("_", " "),
                             **{f"{h} updates": fmt(g[g.horizon == h].iloc[0]) for h in (200, 350, 500)}})
            lines.append(pd.DataFrame(rows).to_markdown(index=False) + "\n")
    p = C.RESULTS_DIR / "noise" / "probes.csv"
    if p.is_file():
        n = pd.read_csv(p)
        lines.append("\n## Gradient noise: tr Cov relative to bounded PPI (mean over masks)\n\n")
        lines.append(n[n.estimator != "ppi"].pivot_table(index=["scenario", "estimator"], columns="updates", values="ratio_to_ppi").round(2).to_markdown() + "\n")
    p = C.RESULTS_DIR / "convex" / "convergence.csv"
    if p.is_file():
        conv = pd.read_csv(p)
        lines.append("\n## Convex PPI: passes until within 0.1 SE of the exact solution (censored at 50)\n\n")
        rows = []
        for (scen, lam, solver), g in conv.groupby(["scenario", "lam", "solver"]):
            hit = g[g.max_err_over_se <= 0.1].groupby("seed").passes.min().reindex(g.seed.unique())
            rows.append({"setting": SCEN[scen], "lambda": lam, "solver": NAME[solver],
                         "median passes": f"{hit.fillna(50).median():g}", "masks reaching": f"{int(hit.notna().sum())}/{g.seed.nunique()}"})
        lines.append(pd.DataFrame(rows).to_markdown(index=False) + "\n")
    p = C.RESULTS_DIR / "convex" / "coverage.csv"
    if p.is_file():
        cov = pd.read_csv(p)
        lines.append("\n## Convex PPI: CI coverage (%)\n\n")
        t = cov.assign(coverage=100 * cov.coverage).pivot_table(index=["estimator", "passes"], columns="scenario", values="coverage")
        lines.append(t.round(1).to_markdown() + "\n")
    p = C.RESULTS_DIR / "convex" / "methods.csv"
    if p.is_file():
        m = pd.read_csv(p)
        lines.append("\n## Logistic regression, exact solutions (mean test metrics)\n\n")
        cols = [c for c in m.columns if c.endswith("_pct")]
        lines.append(m.groupby("scenario")[cols].mean().round(2).T.to_markdown() + "\n")
        from ppi_mnar.core import paired_interval
        rows = []
        for scen in SCEN:
            d = m[m.scenario == scen]
            for nm in ("ppi_lam1", "ppi_lam05"):
                for metric in ("accuracy_pct", "low_group_recall_pct"):
                    r = paired_interval(d[f"{nm}_{metric}"] - d[f"soft_distill_{metric}"])
                    rows.append({"setting": SCEN[scen], "method": nm, "metric": metric,
                                 "minus soft distillation": f"{r['mean_delta']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] ({r['better']}/{r['n']})"})
        lines.append("\n" + pd.DataFrame(rows).to_markdown(index=False) + "\n")
    (C.RESULTS_DIR / "summary.md").write_text("".join(lines), encoding="utf-8")


def run():
    R = C.RESULTS_DIR
    if (R / "mlp_tune" / "curves.csv").is_file():
        fig_lr(pd.read_csv(R / "mlp_tune" / "curves.csv"))
    if (R / "mlp" / "curves.csv").is_file():
        curves = pd.read_csv(R / "mlp" / "curves.csv")
        fig_mechanism(curves)
        fig_snapshot_curves(curves)
        fig_paired(pd.read_csv(R / "mlp" / "paired.csv"))
    if (R / "noise" / "probes.csv").is_file():
        fig_noise(pd.read_csv(R / "noise" / "probes.csv"))
    if (R / "convex" / "convergence.csv").is_file():
        fig_convex(pd.read_csv(R / "convex" / "convergence.csv"))
    if (R / "convex" / "coverage.csv").is_file():
        fig_coverage(pd.read_csv(R / "convex" / "coverage.csv"))
    if (R / "convex" / "methods.csv").is_file():
        fig_methods(pd.read_csv(R / "convex" / "methods.csv"))
    summary()
    print(f"Wrote figures to {FIG} and {R / 'summary.md'}", flush=True)
