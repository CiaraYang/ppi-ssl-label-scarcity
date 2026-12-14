"""Summary tables (results/summary.md) from the CSVs and JSON files in results/; nothing is typed in by hand."""

from __future__ import annotations

import json

import numpy as np

import pandas as pd

from ppi_mnar import core as C
from ppi_mnar.report_style import NAME, SCEN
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
    return ["\n## MLP gradient noise: tr Cov relative to PPI (mean over study masks)\n\n",
            md(n[n.estimator != "ppi"].pivot_table(index=["scenario", "estimator"], columns="updates", values="ratio_to_ppi").round(2))]


def delayed_tables(R):
    p = R / "accuracy" / "delayed_paired.csv"
    if not p.is_file():
        return []
    chosen = json.loads((R / "accuracy" / "delayed_chosen_lr.json").read_text(encoding="utf-8"))
    d = pd.read_csv(p)
    d = d[d.metric.isin(("accuracy_pct", "low_group_recall_pct"))]
    out = [f"\n## MLP delayed snapshot (study masks): branch minus PPI branch (pp)\n\n"
           f"{chosen['start']} shared PPI updates, then branch. lr_after chosen on development masks: "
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
    pr = pd.read_csv(R / "accuracy" / "convex_confirm_paired.csv")
    for (scen, metric), g in pr.groupby(["scenario", "metric"]):
        out.append(f"\n## Logistic PPI: SVRG minus each solver, {metric} (pp), {SCEN[scen]}, confirmation masks\n\n"
                   "Paired 95% t intervals, per comparison (no multiplicity correction); (k/n) = masks where SVRG is higher.\n\n")
        out.append(md(g.assign(cell=g.apply(fmt, axis=1), control=g.control.map(NAME))
                      .pivot_table(index=["lam", "control"], columns="passes", values="cell", aggfunc="first")))
    return out


def pc_tables(R):
    p = R / "accuracy" / "pc_confirm.csv"
    if not p.is_file():
        return []
    from ppi_mnar.convex_baselines import TARGET_DELTA, passes_to_target
    d = pd.read_csv(p)
    chosen = json.loads((R / "accuracy" / "pc_chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    base = json.loads((R / "accuracy" / "convex_chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    out = ["\n## Logistic PPI, precomputed theta-free terms: learning rates (development masks, severe MNAR)\n\n"
           "_pc = labelled rectifier lambda (q - y) x precomputed; _pcall = every theta-free term precomputed; one effective "
           "pass charged for the precomputation. Base solver's learning rate in brackets.\n\n",
           md(pd.DataFrame({f"lambda {lam}": {s: f"{lr:g} ({base[lam]['mnar_severe'][s.partition('_pc')[0]]:g})"
                                              for s, lr in by.items()} for lam, by in chosen.items()}))]
    keep = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    for lam, g in d.groupby("lam"):
        ex = g[g.solver == "exact"]
        out.append(f"\n## Logistic PPI, masks 140-159, severe MNAR, lambda {lam:g}: mean test accuracy (%) by effective passes "
                   f"(exact PPI {ex.accuracy_pct.mean():.2f}%)\n\n")
        out.append(md(g[g.solver != "exact"].pivot_table(index="solver", columns="passes", values="accuracy_pct")[keep].round(2)))
        out.append(f"\nMedian max functional error / SE (distance to the exact PPI solution), lambda {lam:g}:\n\n")
        out.append(md(g[g.solver != "exact"].pivot_table(index="solver", columns="passes", values="max_err_over_se",
                                                         aggfunc="median")[keep].round(3)))
    pr = pd.read_csv(R / "accuracy" / "pc_paired.csv")
    for metric in ("accuracy_pct", "low_group_recall_pct"):
        g = pr[(pr.metric == metric) & pr.passes.isin((5.0, 10.0, 20.0, 50.0))]
        out.append(f"\n## Logistic PPI, masks 140-159: paired differences, {metric} (pp), equal effective passes\n\n"
                   "Rows: SVRG minus each solver, and each pc baseline minus its base solver.\n\n")
        out.append(md(g.assign(cell=g.apply(fmt, axis=1))
                      .pivot_table(index=["lam", "treatment", "control"], columns="passes", values="cell", aggfunc="first")))
    out.append(f"\n## Logistic PPI, masks 140-159 (exploratory): effective passes until test accuracy is within {TARGET_DELTA} pp "
               "of the exact PPI solution on the same mask\n\n"
               "median over all masks (including non-attainment); first = first recorded budget at target; "
               "stay = target met at that and every later recorded checkpoint. This is a one-sided test-accuracy "
               "target: accuracy >= reference accuracy minus the tolerance, not a two-sided equivalence test.\n\n")
    rows = []
    for stay in (False, True):
        t = passes_to_target(d, stay=stay)
        for (lam, solver), g in t.groupby(["lam", "solver"]):
            rows.append({"lambda": lam, "solver": solver, "rule": "stay" if stay else "first",
                         "passes": f"{g.passes.median():g} ({int((g.passes < float('inf')).sum())}/{len(g)})"})
    out.append(md(pd.DataFrame(rows).pivot_table(index=["lambda", "solver"], columns="rule", values="passes", aggfunc="first")))
    return out


def noise_tables(R):
    p = R / "accuracy" / "adam_noise.csv"
    if not p.is_file():
        return []
    d = pd.read_csv(p)
    out = ["\n## Adam noise intervention (lambda 1, masks 140-159, equal updates, fixed learning rate)\n\n"
           "gamma scales the labelled-rectifier sampling noise (0 = adam_pc, 1 = original Adam); decoupled = gamma 1 with the "
           "noise drawn from an independent minibatch. grad_mse = exact E|g - grad L|^2 per minibatch.\n\n"]
    for metric, agg in (("accuracy_pct", "mean"), ("low_group_recall_pct", "mean"), ("suboptimality", "median"),
                        ("grad_mse", "median"), ("mean_step_norm", "median")):
        out.append(f"\n{metric} ({agg}):\n\n")
        out.append(md(d[d.passes.isin((5.0, 20.0, 50.0))].pivot_table(index=["lr", "arm"], columns="passes", values=metric,
                                                                       aggfunc=agg).round(4 if agg == "median" else 2)))
    pr = pd.read_csv(R / "accuracy" / "adam_noise_paired.csv")
    pr = pr[pr.horizon.isin((5.0, 20.0, 50.0))]
    out.append("\nPaired accuracy differences (pp):\n\n")
    out.append(md(pr.assign(cell=pr.apply(fmt, axis=1))
                  .pivot_table(index=["treatment", "control"], columns="horizon", values="cell", aggfunc="first")))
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
            med = np.median(hit.fillna(np.inf).to_numpy())
            shown = f">{cap:g}" if not np.isfinite(med) else f"{med:g}"
            row[f"delta {delta:g}"] = f"{shown} ({int(hit.notna().sum())}/{g.seed.nunique()})"
        rows.append(row)
    out.append(md(pd.DataFrame(rows), index=False))

    cov = pd.read_csv(R / "convex" / "coverage.csv")
    exact = cov[cov.estimator == "exact"].groupby("scenario").coverage.mean() * 100
    out.append("\n## Logistic PPI: 95% CI coverage (%) of ten pool-logit functionals (200 resamples, lambda 1)\n\n"
               f"Coverage of the exact PPI solution is {', '.join(f'{SCEN[s]} {v:.1f}%' for s, v in exact.items())}. "
               "Under MNAR it is below the nominal 95%; a likely reason is that the standard errors treat the estimated BBSE "
               "class weights as known (not tested against oracle weights). These intervals are not guaranteed valid under "
               "MNAR.\n\n")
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


def precision_budget_tables(R):
    """Precision-budget study (protocol: results/precision_budget/protocol.md), masks 160-179."""
    P = R / "precision_budget"
    if not (P / "passes_to_threshold.csv").is_file():
        return []
    chosen = json.loads((P / "chosen_lr.json").read_text(encoding="utf-8"))
    out = ["\n## Precision-budget study (masks 160-179; every method tuned for precision by one rule)\n\n"
           "Learning rates: min mean log10(max_err/SE) over development masks 200-203 at 5/10/20 passes, so they target the "
           "first 20 passes; 50 passes checks how these fixed configurations continue. Still at a grid end after "
           f"extension: {json.dumps(chosen['still_at_grid_end'])}.\n\n"]
    out.append(md(pd.DataFrame(chosen["chosen"]).rename(index=NAME)))
    ref = pd.read_csv(P / "reference_check.csv")
    out.append(f"\nReference solutions: L-BFGS success on {int(ref.lbfgs_success.sum())}/{len(ref)}; largest gradient norm "
               f"{ref.grad_norm.max():.2e}; largest gap bound |grad|^2/(2 mu) {ref.gap_bound.max():.2e} (required <= 1e-7).\n\n")
    t = pd.read_csv(P / "passes_to_threshold.csv")
    cell = lambda v: ">50" if not np.isfinite(v) else f"{v:g}"
    t["cell"] = [f"{cell(f)} / {cell(s)} ({a}/{n})" for f, s, a, n in
                 zip(t.median_first, t.median_stay, t.reached_stay, t.masks)]
    t["solver"] = t.solver.map(lambda x: NAME.get(x, x))
    for metric, title in (("functional_se", "max functional error / SE"), ("objective_gap", "objective gap (signed)")):
        out.append(f"\nMedian passes to reach {title} <= threshold: first / from then on at every later checkpoint "
                   "(masks staying below / masks); right-censored at 50:\n\n")
        out.append(md(t[t.metric == metric].pivot_table(index=["lam", "solver"], columns="threshold", values="cell",
                                                        aggfunc="first").sort_index(axis=1, ascending=False)))
    d = pd.read_csv(P / "confirm.csv")
    for metric in ("accuracy_pct", "low_group_recall_pct"):
        out.append(f"\nMean {metric} (precision-tuned configurations):\n\n")
        g = d[d.passes.isin((5.0, 10.0, 20.0, 50.0)) | (d.solver == "exact")]
        out.append(md(g.assign(solver=g.solver.map(lambda x: NAME.get(x, x))).pivot_table(
            index=["lam", "solver"], columns="passes", values=metric).round(2)))
    pr = pd.read_csv(P / "paired.csv")
    out.append("\nSVRG minus each method, equal effective passes (pp):\n\n")
    out.append(md(pr.assign(cell=pr.apply(fmt, axis=1), control=pr.control.map(lambda x: NAME.get(x, x)))
                  .pivot_table(index=["metric", "lam", "control"], columns="passes", values="cell", aggfunc="first")))
    return out


def run():
    R = C.RESULTS_DIR
    lines = ["# Summary tables\n\n",
             "Generated by `python run.py tables` (also part of `python run.py report`) from results/. Paired 95% t intervals; (k/n) = masks where the first "
             "method is higher. Masks: development 200-203 (all tuning), study 100-119 (MLP and precision studies), "
             "confirmation 120-139 (logistic accuracy study only), new masks 140-159 (precomputed-constant baselines and the "
             "Adam noise intervention), new masks 160-179 (precision-budget study), new masks 180-199 (label-fraction "
             "study, summarised in [label_fraction/README.md](label_fraction/README.md)).\n"]
    lines.append("\nThe precision-budget confirmation and current accuracy comparisons come first. "
                 "Earlier precision/coverage studies and secondary MLP ablations are retained as supplementary evidence. "
                 "The three report figures and their plotted data are described in [figures/README.md](../figures/README.md).\n")
    for part in (precision_budget_tables, mlp_tables, pc_tables, noise_tables, convex_accuracy_tables,
                 noise_table, delayed_tables, convex_precision_tables):
        lines += part(R)
    (R / "summary.md").write_text("".join(lines), encoding="utf-8")
