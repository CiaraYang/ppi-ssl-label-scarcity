"""Summary tables (results/summary.md) from the CSVs and JSON files in results/; nothing is typed in by hand."""

from __future__ import annotations

import json

import pandas as pd

from ppi_mnar import core as C
from ppi_mnar.figures import NAME, SCEN
from ppi_mnar.mlp import ARMS


def fmt(r):
    return f"{r.mean_delta:+.2f} [{r.ci95_low:+.2f}, {r.ci95_high:+.2f}] ({int(r.better)}/{int(r.n)})"


def md(df, index=True):
    return df.to_markdown(index=index) + "\n"


def mlp_tables(R):
    out = []
    tune = json.loads((R / "mlp_tune" / "chosen_lr.json").read_text(encoding="utf-8"))
    score = pd.Series(tune["score"])
    grid = pd.DataFrame([{"arm": k.split("@")[0], "lr": int(k.split("@")[1]), "score": v} for k, v in score.items()])
    out.append("\n## MLP learning-rate search (development masks 200-203)\n\n"
               f"Mean validation accuracy (%) at updates 200/350/500, both scenarios; rule: {tune['rule']}. "
               "Chosen multiplier of 3e-4 per arm in the last column.\n\n")
    t = grid.pivot_table(index="arm", columns="lr", values="score").round(2)
    t["chosen"] = pd.Series(tune["chosen"])
    out.append(md(t))

    curves = pd.read_csv(R / "mlp" / "curves.csv")
    curves = curves[curves.arm.isin(ARMS)]
    out.append("\n## MLP: mean test accuracy (%) by updates (study masks 100-119)\n\n")
    out.append(md(curves[curves.updates.isin((200, 350, 500, 1000))]
                  .pivot_table(index="arm", columns=["scenario", "updates"], values="accuracy_pct").round(2)))
    paired = pd.read_csv(R / "mlp" / "paired.csv")
    paired = paired[paired.arm.isin(ARMS)]
    for metric, mname in (("accuracy_pct", "accuracy"), ("low_group_recall_pct", "recall on digits 0-4")):
        for control in ("ppi", "soft_distill"):
            out.append(f"\n## MLP: {mname} difference vs {NAME[control]} (pp, study masks)\n\n"
                       "same budget = control evaluated at floor(arm's per-image gradients / 512) updates.\n\n")
            rows = []
            for (scen, arm, cond), g in paired[(paired.control == control) & (paired.metric == metric)].groupby(["scenario", "arm", "condition"]):
                rows.append({"setting": SCEN[scen], "method": NAME[arm], "comparison": cond.replace("_", " "),
                             **{f"{h} updates": fmt(g[g.horizon == h].iloc[0]) for h in (200, 350, 500)}})
            out.append(md(pd.DataFrame(rows), index=False))
    return out


def noise_table(R):
    p = R / "noise" / "probes.csv"
    if not p.is_file():
        return []
    n = pd.read_csv(p)
    return ["\n## MLP gradient noise: tr Cov relative to bounded PPI (mean over study masks)\n\n",
            md(n[n.estimator != "ppi"].pivot_table(index=["scenario", "estimator"], columns="updates", values="ratio_to_ppi").round(2))]


def delayed_tables(R):
    p = R / "accuracy" / "delayed_paired.csv"
    if not p.is_file():
        return []
    chosen = json.loads((R / "accuracy" / "delayed_chosen_lr.json").read_text(encoding="utf-8"))
    d = pd.read_csv(p)
    d = d[d.metric.isin(("accuracy_pct", "low_group_recall_pct"))]
    out = [f"\n## MLP delayed snapshot (study masks): branch minus bounded-PPI branch (pp)\n\n"
           f"{chosen['start']} shared bounded-PPI updates, then branch. lr_after chosen on development masks: "
           f"{json.dumps(chosen['chosen'])}. Control branch lr_after in the column.\n\n"]
    rows = []
    for (scen, arm, ctrl, cond, metric), g in d.groupby(["scenario", "arm", "control_lr_after", "condition", "metric"]):
        rows.append({"setting": SCEN[scen], "method": NAME[arm], "control lr_after": ctrl, "metric": metric,
                     "comparison": cond.replace("_", " "),
                     **{f"{h} updates": fmt(g[g.horizon == h].iloc[0]) for h in (200, 350, 500)}})
    out.append(md(pd.DataFrame(rows), index=False))
    return out


def convex_accuracy_tables(R):
    p = R / "accuracy" / "convex_confirm.csv"
    if not p.is_file():
        return []
    chosen = json.loads((R / "accuracy" / "convex_chosen_lr.json").read_text(encoding="utf-8"))
    d = pd.read_csv(p)
    out = ["\n## Logistic PPI accuracy study: learning rates (tuned for validation accuracy, development masks)\n\n",
           f"Rule: {chosen['rule']}.\n\n",
           md(pd.DataFrame({(lam, s): v for lam, by in chosen["chosen"].items() for s, v in by.items()}))]
    for scen, g in d.groupby("scenario"):
        n = g[g.solver == "svrg"].seed.nunique()
        out.append(f"\n## Logistic PPI accuracy study: mean test accuracy (%), {SCEN[scen]}, confirmation masks (n = {n})\n\n"
                   "Exact = exact PPI solution (passes 0). Budget in effective passes, SVRG snapshot cost included.\n\n")
        out.append(md(g.pivot_table(index=["lam", "solver"], columns="passes", values="accuracy_pct").round(2)))
    ref_path = R / "accuracy" / "convex_reference.csv"
    if ref_path.is_file():
        ref = pd.read_csv(ref_path).set_index("seed")
        out.append("\n## Logistic: exact soft distillation (reference) vs exact PPI, confirmation masks\n\n"
                   "Soft distillation = BBSE-weighted labelled CE + pool KL to the teacher (weight 1), same L2 strength "
                   "(mu selected for PPI lambda 1 on development masks), teacher and preprocessing. A fully optimised "
                   "reference for another objective, not an equal-budget baseline or an upper bound.\n\n")
        rows = []
        for lam in sorted(d.lam.unique()):
            e = d[(d.solver == "exact") & (d.lam == lam)].set_index("seed")
            for metric in ("accuracy_pct", "low_group_recall_pct"):
                r = pd.Series(C.paired_interval((e[metric] - ref.loc[e.index, metric]).values))
                rows.append({"exact PPI": f"lambda {lam:g}", "metric": metric, "PPI mean": round(e[metric].mean(), 2),
                             "soft distillation mean": round(ref.loc[e.index, metric].mean(), 2),
                             "PPI minus soft distillation": fmt(r)})
        out.append(md(pd.DataFrame(rows), index=False))
    edge = R / "accuracy" / "convex_edge_check.csv"
    if edge.is_file():
        e = pd.read_csv(edge)
        out.append("\n## Logistic: learning rates below the lower grid edge (severe MNAR, development masks only)\n\n"
                   "Mean validation accuracy at 5/10/20 passes. extension = values added after the confirmation run; the "
                   "chosen learning rates were not changed.\n\n")
        out.append(md(e.pivot_table(index=["lam", "solver"], columns="lr", values="validation_accuracy_pct").round(2)))
    from ppi_mnar.convex_accuracy import confirm_paired
    pr = confirm_paired(d)
    for (scen, metric), g in pr.groupby(["scenario", "metric"]):
        out.append(f"\n## Logistic PPI: SVRG minus each solver, {metric} (pp), {SCEN[scen]}, confirmation masks\n\n"
                   "Paired 95% t intervals, per comparison (no multiplicity correction); (k/n) = masks where SVRG is higher.\n\n")
        out.append(md(g.assign(cell=g.apply(fmt, axis=1), control=g.control.map(NAME))
                      .pivot_table(index=["lam", "control"], columns="passes", values="cell", aggfunc="first")))
    return out


def convex_precision_tables(R):
    out = []
    conv = pd.read_csv(R / "convex" / "convergence.csv")
    cap = conv.passes.max()
    out.append(f"\n## Logistic PPI precision study (study masks; solvers tuned for precision): median passes until within "
               f"delta SE of the exact solution (masks reaching; censored at {cap:g})\n\n")
    rows = []
    for (scen, lam, solver), g in conv.groupby(["scenario", "lam", "solver"]):
        row = {"setting": SCEN[scen], "lambda": lam, "solver": NAME[solver]}
        for delta in (0.3, 0.1, 0.03):
            hit = g[g.max_err_over_se <= delta].groupby("seed").passes.min().reindex(g.seed.unique())
            row[f"delta {delta:g}"] = f"{hit.fillna(cap).median():g} ({int(hit.notna().sum())}/{g.seed.nunique()})"
        rows.append(row)
    out.append(md(pd.DataFrame(rows), index=False))

    cov = pd.read_csv(R / "convex" / "coverage.csv")
    exact = cov[cov.estimator == "exact"].groupby("scenario").coverage.mean() * 100
    out.append("\n## Logistic PPI: 95% CI coverage (%) of ten pool-logit functionals (200 resamples, lambda 1)\n\n"
               f"Coverage of the exact PPI solution is {', '.join(f'{SCEN[s]} {v:.1f}%' for s, v in exact.items())}. "
               "Under MNAR it is below the nominal 95% because the standard errors treat the estimated BBSE class weights "
               "as known; these intervals are not guaranteed valid under MNAR.\n\n")
    out.append(md(cov.assign(coverage=100 * cov.coverage).pivot_table(index=["estimator", "passes"], columns="scenario",
                                                                       values="coverage").round(1)))

    m = pd.read_csv(R / "convex" / "methods.csv")
    out.append("\n## Logistic regression, exact solutions (study masks, mean test metrics)\n\n")
    cols = [c for c in m.columns if c.endswith("_pct")]
    out.append(md(m.groupby("scenario")[cols].mean().round(2).T))
    rows = []
    for scen in SCEN:
        g = m[m.scenario == scen]
        for nm in ("ppi_lam1", "ppi_lam05"):
            for metric in ("accuracy_pct", "low_group_recall_pct"):
                r = pd.Series(C.paired_interval(g[f"{nm}_{metric}"] - g[f"soft_distill_{metric}"]))
                rows.append({"setting": SCEN[scen], "method": nm, "metric": metric, "minus soft distillation": fmt(r)})
    out.append("\n" + md(pd.DataFrame(rows), index=False))
    return out


def run():
    R = C.RESULTS_DIR
    lines = ["# Summary tables\n\n",
             "Generated by `python run.py figures` from results/. Paired 95% t intervals; (k/n) = masks where the first "
             "method is higher. Masks: development 200-203 (all tuning), study 100-119 (MLP and precision studies), "
             "confirmation 120-139 (logistic accuracy study only).\n"]
    for part in (mlp_tables, noise_table, delayed_tables, convex_accuracy_tables, convex_precision_tables):
        lines += part(R)
    (R / "summary.md").write_text("".join(lines), encoding="utf-8")
