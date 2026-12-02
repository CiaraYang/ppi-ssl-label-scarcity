"""Figures and tables for the teacher-quality and follow-up studies (no training).

Reads results/ (or runs/) teacher_quality, teacher_followup, gradient_diagnostic and svrg_oracle;
writes report/teacher_study/:

fig1_mcar.png, fig2_mnar.png
    One figure per missingness setting. x = labels the teacher was trained on (300 ... 30,000;
    the student always sees the same ~2,400 labels), y = student test accuracy at update 500,
    one line per method, shaded band = 95% CI over the 20 evaluation masks.
tables.md (+ CSVs)
    Table 1: accuracy of every method for every teacher, both settings.
    Table 2: the key paired comparisons, summarised over teachers, Holm-adjusted.
    all_paired_contrasts.csv: every paired contrast (paired t interval, Holm within contrast).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
STEP = "step_500"
SCENARIOS = {"mcar": "MCAR (labels missing at random)", "mnar_severe": "Severe MNAR (digits 0–4 rarely labelled)"}
GRADED = ["external_300", "external_1000", "external_3000", "external_30000"]  # x axis
GRADED_LABELS = {"external_300": 300, "external_1000": 1_000, "external_3000": 3_000, "external_30000": 30_000}
TABLE_TEACHERS = ["external_300", "external_1000", "external_3000", "external_30000", "crossfit_k5",
                  "external_3000_mnar"]
TEACHER_LABEL = {"external_30000": "External, 30k labels", "external_3000": "External, 3k labels",
                 "external_1000": "External, 1k labels", "external_300": "External, 300 labels",
                 "crossfit_k5": "Cross-fit on student's own labels (legacy rule)",
                 "crossfit_oof_k5": "Cross-fit on student's own labels (pool-wide OOF)",
                 "external_3000_mnar": "External, 3k MNAR-biased"}
METHOD_LABEL = {"supervised": "Supervised", "soft_distill": "Soft distillation", "ppi_only": "PPI",
                "ppi_tuned": "PPI++ (tuned β)", "original_svrg": "PPI-SVRG", "ipw_ppi_tuned": "IPW PPI++"}
# Fixed categorical order (blue, orange, aqua, yellow, magenta); supervised is the neutral reference.
STYLE = {
    "supervised": dict(color="#8a8984", ls="--", marker=None),
    "soft_distill": dict(color="#2a78d6", ls="-", marker="o"),
    "ppi_only": dict(color="#eb6834", ls="-", marker="s"),
    "original_svrg": dict(color="#1baf7a", ls="-", marker="D"),
    "ppi_tuned": dict(color="#eda100", ls="-", marker="^"),
    "ipw_ppi_tuned": dict(color="#e87ba4", ls="-", marker="v"),
}
FIG_METHODS = {"mcar": ["supervised", "soft_distill", "ppi_only", "original_svrg", "ppi_tuned"],
               "mnar_severe": ["supervised", "soft_distill", "ppi_only", "original_svrg", "ppi_tuned",
                               "ipw_ppi_tuned"]}
# (key, question, treatment (method, checkpoint), control (method, checkpoint))
CONTRASTS = [
    ("teacher_information", "Does the teacher help? (soft distillation − supervised)",
     ("soft_distill", STEP), ("supervised", STEP)),
    ("ppi_correction", "Does the PPI correction help? (PPI − soft distillation)",
     ("ppi_only", STEP), ("soft_distill", STEP)),
    ("tuned_vs_fixed", "Does tuning β help PPI? (PPI++ − PPI)", ("ppi_tuned", STEP), ("ppi_only", STEP)),
    ("tuned_vs_soft", "Does tuned PPI beat distillation? (PPI++ − soft distillation)",
     ("ppi_tuned", STEP), ("soft_distill", STEP)),
    ("ipw_vs_ppi", "Does IPW rescue PPI under MNAR? (IPW PPI++ − PPI++)",
     ("ipw_ppi_tuned", STEP), ("ppi_tuned", STEP)),
    ("svrg_same_updates", "Does the snapshot help at equal updates? (PPI-SVRG − PPI)",
     ("original_svrg", STEP), ("ppi_only", STEP)),
    ("svrg_same_work", "Does the snapshot help at equal compute? (PPI-SVRG − PPI)",
     ("original_svrg", STEP), ("ppi_only", "original_svrg_work_500")),
    ("light_same_work", "Does the light snapshot help at equal compute? (light PPI-SVRG − PPI)",
     ("subsampled_svrg", STEP), ("ppi_only", "subsampled_svrg_work_500")),
    ("oracle_vs_ppi", "Would a nearly noise-free pool term help? (oracle − PPI, equal updates)",
     ("ppi_oracle_pool", STEP), ("ppi_only", STEP)),
]
GAIN_MARGIN = 0.5  # pp; smallest accuracy gain we would call useful (one-sided non-superiority test)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def crossfit_name(runs):
    """The cross-fit teacher present in this results folder (legacy or pool-wide OOF)."""
    cf = pd.read_csv(runs / "teacher_quality" / "crossfit_teachers.csv", encoding="utf-8-sig")
    return cf.teacher.iloc[0]


def load(runs):
    quality = pd.read_csv(runs / "teacher_quality" / "scores.csv", encoding="utf-8-sig")
    follow = pd.read_csv(runs / "teacher_followup" / "scores.csv", encoding="utf-8-sig")
    shared = ["scenario", "mask_seed", "teacher", "method", "checkpoint", "accuracy_pct", "low_group_recall_pct"]
    known = quality.method.unique()
    overlap = follow[follow.method.isin(known)].merge(quality[shared], on=shared[:5], suffixes=("", "_q"))
    assert len(overlap) and (overlap.accuracy_pct == overlap.accuracy_pct_q).all(), \
        "the follow-up run does not reproduce teacher_quality"
    parts = [quality[shared], follow[~follow.method.isin(known)][shared]]
    oracle = runs / "svrg_oracle" / "scores.csv"
    if oracle.is_file():
        parts.append(pd.read_csv(oracle, encoding="utf-8-sig")[shared])
    return pd.concat(parts, ignore_index=True)


def teacher_quality(runs):
    ext = pd.read_json(runs / "teacher_quality" / "teachers.json")
    cf = pd.read_csv(runs / "teacher_quality" / "crossfit_teachers.csv", encoding="utf-8-sig")
    acc = {(s, r.teacher): r.teacher_test_accuracy_pct for r in ext.itertuples() for s in SCENARIOS
           if not r.teacher.startswith("crossfit")}
    name = cf.teacher.iloc[0]  # crossfit_k5 in the committed results/, crossfit_oof_k5 in new runs
    for s in SCENARIOS:
        acc[s, name] = cf[cf.scenario == s].teacher_test_accuracy_pct.mean()
    return acc


def holm(p):
    p = np.asarray(p, float)
    adjusted, running = np.empty_like(p), 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_contrasts(scores):
    key = scores.set_index(["scenario", "teacher", "method", "checkpoint", "mask_seed"]).accuracy_pct.sort_index()
    rows = []
    for name, question, (tm, tp), (cm, cp) in CONTRASTS:
        family = []
        for scenario in SCENARIOS:
            for teacher in TABLE_TEACHERS:
                try:
                    d = (key.loc[scenario, teacher, tm, tp] - key.loc[scenario, teacher, cm, cp]).dropna().to_numpy()
                except KeyError:
                    continue  # IPW arms exist only under MNAR
                n, mean, sd = len(d), d.mean(), d.std(ddof=1)
                se = sd / np.sqrt(n)
                half = stats.t.ppf(0.975, n - 1) * se
                half90 = stats.t.ppf(0.95, n - 1) * se
                # Non-superiority: H0 delta >= margin. Rejecting it shows the gain is below the margin
                # (equivalently, the one-sided 95% upper bound = upper end of the 90% CI is below it).
                p_nogain = stats.t.cdf((mean - GAIN_MARGIN) / se, n - 1) if sd > 0 else 0.0
                family.append({"contrast": name, "question": question, "scenario": scenario, "teacher": teacher,
                               "masks": n, "mean_delta_pp": mean, "ci95_low": mean - half, "ci95_high": mean + half,
                               "ci90_low": mean - half90, "ci90_high": mean + half90,
                               "smallest_equivalence_margin_pp": max(abs(mean - half90), abs(mean + half90)),
                               "upper95_one_sided": mean + half90, "masks_improved": int((d > 0).sum()),
                               "p_value": stats.ttest_1samp(d, 0).pvalue if sd > 0 else 1.0,
                               "p_no_useful_gain": p_nogain})
        for row, adj, adj_g in zip(family, holm([r["p_value"] for r in family]),
                                   holm([r["p_no_useful_gain"] for r in family])):
            row["p_holm"] = adj
            row["p_no_useful_gain_holm"] = adj_g
        rows += family
    out = pd.DataFrame(rows)
    out["significant"] = out.p_holm < 0.05
    out["no_useful_gain"] = out.p_no_useful_gain_holm < 0.05
    return out


def line_figure(scores, scenario, teacher_acc, path):
    d = scores[(scores.scenario == scenario) & (scores.checkpoint == STEP)]
    x = np.array([GRADED_LABELS[t] for t in GRADED])
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=220)
    for method in FIG_METHODS[scenario]:
        st = STYLE[method]
        if method == "supervised":
            vals = d[d.method == method].groupby("mask_seed").accuracy_pct.first()
            mean, half = vals.mean(), stats.t.ppf(0.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals))
            ax.axhspan(mean - half, mean + half, color=st["color"], alpha=0.12, lw=0)
            ax.axhline(mean, color=st["color"], ls="--", lw=1.6, label="Supervised (no teacher)")
            continue
        means, halves = [], []
        for t in GRADED:
            vals = d[(d.method == method) & (d.teacher == t)].accuracy_pct.to_numpy()
            means.append(vals.mean())
            halves.append(stats.t.ppf(0.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals)))
        means, halves = np.array(means), np.array(halves)
        ax.fill_between(x, means - halves, means + halves, color=st["color"], alpha=0.14, lw=0)
        ax.plot(x, means, color=st["color"], ls=st["ls"], lw=2, marker=st["marker"], ms=6.5,
                markeredgecolor="white", markeredgewidth=1.2, label=METHOD_LABEL[method], zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:,}\n(teacher {teacher_acc[scenario, t]:.1f}%)" for v, t in zip(x, GRADED)])
    ax.minorticks_off()
    ax.set_xlim(x[0] / 1.35, x[-1] * 1.35)
    ax.set_xlabel("Labels used to train the teacher (log scale); the student always sees the same ~2,400 labels",
                  color=MUTED, fontsize=8.5, labelpad=8)
    ax.set_ylabel("Student test accuracy (%)", color=MUTED, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(SCENARIOS[scenario], loc="left", fontsize=11.5, color=INK, pad=22)
    ax.text(0, 1.02, "Mean of 20 label masks at update 500; shaded band = 95% CI", transform=ax.transAxes,
            fontsize=8.5, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


GRAD_LABEL = {"supervised": "Labels only (supervised)", "teacher_only": "Teacher only",
              "ppi_1": "PPI, λ = 1 (original)", "ppi_beta": "PPI, λ = 0.38 (as trained)",
              "ipw_supervised": "IPW labels only", "ipw_ppi_beta": "IPW PPI, λ = 0.38"}
GRAD_STYLE = {"supervised": dict(color="#8a8984", ls="--", marker="o"),
              "teacher_only": dict(color="#2a78d6", ls="-", marker="o"),
              "ppi_1": dict(color="#eb6834", ls="-", marker="s"),
              "ppi_beta": dict(color="#1baf7a", ls="-", marker="D"),
              "ipw_ppi_beta": dict(color="#e87ba4", ls="-", marker="v")}
GRAD_FIG = {"mcar": ["supervised", "teacher_only", "ppi_1", "ppi_beta"],
            "mnar_severe": ["supervised", "teacher_only", "ppi_1", "ppi_beta", "ipw_ppi_beta"]}
GRAD_STATE = 400


def gradient_figure(grad, scenario, teacher_acc, path):
    d = grad[(grad.scenario == scenario) & (grad.state_update == GRAD_STATE)]
    x = np.array([GRADED_LABELS[t] for t in GRADED])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), dpi=220)
    for ax, metric, title in ((axes[0], "relative_bias", "Bias  ‖E[g] − g*‖ / ‖g*‖   (does not average out)"),
                              (axes[1], "relative_noise", "Noise per step  √tr Var(g) / ‖g*‖   (averages out)")):
        for est in GRAD_FIG[scenario]:
            st = GRAD_STYLE[est]
            means, halves = [], []
            for t in GRADED:
                v = d[(d.estimator == est) & (d.teacher == t)][metric].to_numpy()
                means.append(v.mean())
                halves.append(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
            means, halves = np.array(means), np.array(halves)
            ax.fill_between(x, means - halves, means + halves, color=st["color"], alpha=0.14, lw=0)
            ax.plot(x, means, color=st["color"], ls=st["ls"], lw=2, marker=st["marker"], ms=6,
                    markeredgecolor="white", markeredgewidth=1.1, label=GRAD_LABEL[est], zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:,}\n({teacher_acc[scenario, t]:.1f}%)" for v, t in zip(x, GRADED)])
        ax.minorticks_off()
        ax.set_xlim(x[0] / 1.35, x[-1] * 1.35)
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("Labels used to train the teacher (teacher accuracy)", color=MUTED, fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Relative to ‖g*‖ (lower is better)", color=MUTED, fontsize=9)
    fig.suptitle(f"{SCENARIOS[scenario]}: gradient estimators vs. the full-label gradient g*",
                 x=0.01, ha="left", fontsize=11.5, color=INK, y=0.99)
    fig.text(0.01, 0.915, f"Same student state for every teacher (supervised model after {GRAD_STATE} updates); "
             "64 minibatch draws per state; mean of 20 masks, band = 95% CI", fontsize=8.5, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=len(labels), loc="lower center",
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def gradient_table(grad, out):
    rows = []
    for scenario in SCENARIOS:
        for state in sorted(grad.state_update.unique()):
            for teacher in TABLE_TEACHERS:
                d = grad[(grad.scenario == scenario) & (grad.state_update == state) & (grad.teacher == teacher)]
                row = {"Setting": "MCAR" if scenario == "mcar" else "MNAR", "State": state,
                       "Teacher": TEACHER_LABEL[teacher]}
                for est in ("supervised", "teacher_only", "ppi_1", "ppi_beta", "ipw_ppi_beta"):
                    e = d[d.estimator == est]
                    row[GRAD_LABEL[est]] = ("—" if e.empty else
                                            f"{e.relative_bias.mean():.2f} / {e.relative_noise.mean():.2f}")
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "table4_gradient_bias_noise.csv", index=False)
    return ["\n## Table 4. Question (a): gradient bias / per-step noise, relative to ‖g*‖\n\n",
            "g* = true-label cross-entropy gradient over all 24,000 pool images (all labels are known in the "
            "simulation). Each cell: relative bias / relative noise, mean of 20 masks; lower is better. "
            "Bias persists across steps, noise averages out over steps. State = supervised model after that many "
            "updates (same parameters for every teacher).\n\n", md_table(table), "\n"]


def snapshot_figure(contrasts, teacher_acc, path):
    series = [("svrg_same_work", "PPI-SVRG original, equal compute", "#1baf7a", "D"),
              ("light_same_work", "PPI-SVRG light, equal compute", "#6250d6", "^"),
              ("oracle_vs_ppi", "Oracle pool term (4,096 fresh images), equal updates", "#eb6834", "s")]
    x = np.array([GRADED_LABELS[t] for t in GRADED])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), dpi=220, sharey=True)
    for ax, scenario in zip(axes, SCENARIOS):
        ax.axhline(0, color=MUTED, lw=1)
        ax.axhline(GAIN_MARGIN, color=MUTED, lw=1, ls=":")
        for k, (name, label, color, marker) in enumerate(series):
            c = contrasts[(contrasts.contrast == name) & (contrasts.scenario == scenario)].set_index("teacher")
            if c.empty:
                continue
            c = c.reindex(GRADED)
            xs = x * (1 + 0.07 * (k - 1))
            ax.errorbar(xs, c.mean_delta_pp, yerr=[c.mean_delta_pp - c.ci95_low, c.ci95_high - c.mean_delta_pp],
                        color=color, marker=marker, ms=6, lw=1.8, capsize=0, markeredgecolor="white",
                        markeredgewidth=1.1, label=label, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:,}\n({teacher_acc[scenario, t]:.1f}%)" for v, t in zip(x, GRADED)])
        ax.minorticks_off()
        ax.set_xlim(x[0] / 1.4, x[-1] * 1.4)
        ax.set_title(SCENARIOS[scenario], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Labels used to train the teacher (teacher accuracy)", color=MUTED, fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.text(x[0] / 1.33, GAIN_MARGIN, f" +{GAIN_MARGIN} pp: smallest useful gain", va="bottom", fontsize=8,
                color=MUTED)
    axes[0].set_ylabel("Accuracy difference vs PPI (pp), 95% CI", color=MUTED, fontsize=9)
    fig.suptitle("Question (b): accuracy gain over PPI from reducing the pool-term noise",
                 x=0.01, ha="left", fontsize=11.5, color=INK, y=0.99)
    fig.text(0.01, 0.915, "Above 0 = better than PPI. Mean of 20 masks at update 500 (equal-compute PPI "
             "checkpoint for the snapshot arms).", fontsize=8.5, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=len(labels), loc="lower center",
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def md_table(df):
    return df.to_markdown(index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_runs = ROOT / "results" if (ROOT / "results" / "teacher_quality").is_dir() else ROOT / "runs"
    parser.add_argument("--runs", type=Path, default=default_runs,
                        help="Folder with teacher_quality/, teacher_followup/, ... (default: results/ if present, else runs/).")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "teacher_study")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*"):
        stale.unlink()
    global TABLE_TEACHERS
    name = crossfit_name(args.runs)
    TABLE_TEACHERS = [name if t.startswith("crossfit") else t for t in TABLE_TEACHERS]
    scores = load(args.runs)
    teacher_acc = teacher_quality(args.runs)

    line_figure(scores, "mcar", teacher_acc, out / "fig1_mcar.png")
    line_figure(scores, "mnar_severe", teacher_acc, out / "fig2_mnar.png")

    # Table 1: every method for every teacher
    s500 = scores[scores.checkpoint == STEP]
    means = s500.groupby(["scenario", "teacher", "method"]).accuracy_pct.mean()
    t1_parts, t1_csv = [], []
    for scenario, title in SCENARIOS.items():
        methods = FIG_METHODS[scenario]
        rows = []
        for teacher in TABLE_TEACHERS:
            vals = {m: means[scenario, teacher, m] for m in methods}
            best = max(round(v, 2) for m, v in vals.items() if m != "supervised")
            row = {"Teacher": TEACHER_LABEL[teacher], "Teacher acc.": f"{teacher_acc[scenario, teacher]:.1f}"}
            for m in methods:
                row[METHOD_LABEL[m]] = f"**{vals[m]:.2f}**" if m != "supervised" and round(vals[m], 2) == best else f"{vals[m]:.2f}"
                t1_csv.append({"scenario": scenario, "teacher": teacher, "method": m, "accuracy_pct": vals[m]})
            rows.append(row)
        t1_parts.append(f"\n**{title}**\n\n" + md_table(pd.DataFrame(rows)) + "\n")
    pd.DataFrame(t1_csv).to_csv(out / "table1_accuracy.csv", index=False)

    # Table 2: key comparisons summarised over teachers
    contrasts = paired_contrasts(scores)
    contrasts.to_csv(out / "all_paired_contrasts.csv", index=False)
    groups = {"a": ("teacher_information", "ppi_correction", "tuned_vs_fixed", "tuned_vs_soft", "ipw_vs_ppi"),
              "b": ("svrg_same_updates", "svrg_same_work", "light_same_work", "oracle_vs_ppi")}
    rows = []
    for name, question, *_ in CONTRASTS:
        row = {"Part": "(a)" if name in groups["a"] else "(b)", "Question": question}
        for scenario, short in (("mcar", "MCAR"), ("mnar_severe", "MNAR")):
            c = contrasts[(contrasts.contrast == name) & (contrasts.scenario == scenario)]
            if c.empty:
                row[f"{short}: Δ range (pp)"] = row[f"{short}: better / worse / n.s."] = "—"
                row[f"{short}: gain < {GAIN_MARGIN} pp shown"] = row[f"{short}: largest upper bound"] = "—"
                continue
            row[f"{short}: Δ range (pp)"] = f"{c.mean_delta_pp.min():+.2f} to {c.mean_delta_pp.max():+.2f}"
            better = int((c.significant & (c.mean_delta_pp > 0)).sum())
            worse = int((c.significant & (c.mean_delta_pp < 0)).sum())
            row[f"{short}: better / worse / n.s."] = f"{better} / {worse} / {len(c) - better - worse}"
            row[f"{short}: gain < {GAIN_MARGIN} pp shown"] = f"{int(c.no_useful_gain.sum())} / {len(c)}"
            row[f"{short}: largest upper bound"] = f"{c.upper95_one_sided.max():+.2f}"
        rows.append(row)
    table2 = pd.DataFrame(rows)
    table2.to_csv(out / "table2_key_comparisons.csv", index=False)
    equiv_cols = [c for c in table2.columns if "gain <" in c or "upper bound" in c]
    table2a = table2[table2.Part == "(a)"].drop(columns=["Part", *equiv_cols])
    table2b = table2[table2.Part == "(b)"].drop(columns="Part")
    snapshot_figure(contrasts, teacher_acc, out / "fig5_snapshot.png")

    # Table 3: what one update costs (question b)
    cost = pd.read_csv(args.runs / "teacher_quality" / "summary.csv", encoding="utf-8-sig")
    cost = cost[cost.checkpoint == STEP].groupby("method")[["gradient_examples", "training_seconds", "updates"]].mean()
    base = cost.loc["ppi_only"]
    cost_rows = []
    for method, label in (("supervised", "Supervised"), ("soft_distill", "Soft distillation"), ("ppi_only", "PPI"),
                          ("original_svrg", "PPI-SVRG (original: m=256, k=1500, refresh 11)"),
                          ("subsampled_svrg", "PPI-SVRG (light: m=160, k=1050, refresh 11)")):
        c = cost.loc[method]
        per = c.gradient_examples / c.updates
        cost_rows.append({"Method": label, "Sample gradients per update": f"{per:.0f}",
                          "vs PPI": f"{per / (base.gradient_examples / base.updates):.2f}×",
                          "CPU ms per update": f"{1000 * c.training_seconds / c.updates:.1f}"})
    table3 = pd.DataFrame(cost_rows)
    table3.to_csv(out / "table3_cost_per_update.csv", index=False)

    gradient_text = []
    grad_path = args.runs / "gradient_diagnostic" / "gradient_rows.csv"
    if grad_path.is_file():
        grad = pd.read_csv(grad_path, encoding="utf-8-sig")
        for scenario, name in (("mcar", "fig3_gradient_mcar.png"), ("mnar_severe", "fig4_gradient_mnar.png")):
            gradient_figure(grad, scenario, teacher_acc, out / name)
        gradient_text = gradient_table(grad, out)

    text = [
        "# Teacher-quality study: results\n\n",
        "MNIST, student MLP, ~2,400 visible student labels, 20 label masks, accuracy at update 500.\n",
        "\n## Table 1. Student test accuracy (%) by teacher and method (best non-supervised method in bold; every method at 500 updates)\n",
        *t1_parts,
        "\n## Table 2. Key paired comparisons over the six teachers\n\n",
        "Δ = treatment − control in accuracy points, per teacher; counts are teachers whose paired 95% test "
        "is significant after Holm adjustment over all cells of that question.\n\n",
        "**Table 2a. Question (a): does the PPI correction help?**\n\n", md_table(table2a), "\n\n",
        "**Table 2b. Question (b): does the SVRG snapshot help once its cost is counted?**\n\n",
        f"'Gain < {GAIN_MARGIN} pp shown' counts teachers where a one-sided non-superiority test (Holm-adjusted) "
        f"rejects 'the snapshot improves accuracy by ≥ {GAIN_MARGIN} pp'; unlike a non-significant test, this is "
        "positive evidence of no useful gain. 'Largest upper bound' = largest one-sided 95% upper bound on the gain "
        "over the six teachers: no larger gain is supported anywhere. "
        "Oracle = PPI with the pool term averaged over 4,096 fresh images at the current parameters "
        "(16× less pool-term variance than 256, no staleness; ~8.5× the cost of PPI), an upper bound on any "
        "snapshot scheme.\n\n",
        md_table(table2b), "\n\n",
        "Per-teacher intervals and p-values: `all_paired_contrasts.csv`.\n",
        "\n## Table 3. Question (b): cost of one update\n\n",
        "Sample gradients = labelled batch + pool batch (+ snapshot anchor and stale gradients, amortised). "
        "CPU time: mean over all runs at 500 updates, 4 runs in parallel with 2 threads each, so compare ratios, "
        "not absolute times. PPI++ adds <1% (one forward pass over the validation labels every 25 updates).\n\n",
        md_table(table3), "\n",
        *gradient_text,
    ]
    (out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
