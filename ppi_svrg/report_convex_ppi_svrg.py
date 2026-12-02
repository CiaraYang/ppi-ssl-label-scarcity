"""Tables for the convex PPI + SVRG study (runs/convex_ppi_svrg -> report/convex_ppi_svrg)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"mcar": "MCAR", "mnar_severe": "Severe MNAR (design-known class weights)"}
SOLVERS = {"sgd_const": "SGD, constant lr", "sgd_decay": "SGD, 1/t decay", "adam": "Adam", "svrg": "SVRG (snapshot)"}
PASSES = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default="convex_ppi_svrg")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    src = args.runs / args.name
    args.out = args.out or ROOT / "report" / args.name
    curves = pd.read_csv(src / "curves.csv", encoding="utf-8-sig")
    target = pd.read_csv(src / "passes_to_target.csv", encoding="utf-8-sig")
    masks = pd.read_csv(src / "masks.csv", encoding="utf-8-sig")
    design = json.loads((src / "study_design.json").read_text(encoding="utf-8"))
    lrs = json.loads((src / "chosen_lrs.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# SVRG snapshot on a convex PPI objective\n\n",
            f"Multinomial logistic regression on unit-norm pixels, L2 = {design['mu']}, PPI λ = {design['lambda']}, "
            f"minibatch {design['batch']}, teacher = OOF cross-fit soft labels. {masks.mask_seed.nunique()} masks per "
            "setting. x-axis: effective passes = cumulative item gradients / (n + N); SVRG's snapshot passes are "
            "counted. Error is measured against the exact PPI solution θ̂ (L-BFGS) in units of the PPI standard "
            "error of the 10 mean centred pool logits. Learning rates tuned per solver on development masks 200–203 "
            f"by suboptimality at {design['tune_passes']:g} passes: {lrs}.\n"]
    for scenario, name in SCENARIOS.items():
        c = curves[(curves.scenario == scenario) & curves.passes.isin(PASSES)]
        m = masks[masks.scenario == scenario]
        text.append(f"\n## {name}\n\nLabelled ESS {m.ess.mean():.0f}; θ̂ test accuracy {m.reference_test_accuracy_pct.mean():.2f}%.\n")
        sub = c.groupby(["solver", "passes"]).suboptimality.median().unstack().reindex(list(SOLVERS))
        sub.index = [SOLVERS[s] for s in sub.index]
        text += ["\n### Median suboptimality L(θ) − L(θ̂)\n\n", sub.map(lambda v: f"{v:.1e}").to_markdown(), "\n"]
        err = c.groupby(["solver", "passes"]).max_err_over_se.median().unstack().reindex(list(SOLVERS))
        err.index = [SOLVERS[s] for s in err.index]
        text += ["\n### Median optimisation error / PPI standard error (max over the 10 functionals)\n\n",
                 err.map(lambda v: f"{v:.2f}").to_markdown(), "\n"]
        share = c.assign(ok=c.max_err_over_se <= design["target_se"]).groupby(["solver", "passes"]).ok.mean().unstack()
        share = (100 * share.reindex(list(SOLVERS))).round(0)
        share.index = [SOLVERS[s] for s in share.index]
        text += [f"\n### Masks with error ≤ {design['target_se']} SE (%)\n\n", share.to_markdown(), "\n"]
        acc = c.groupby(["solver", "passes"]).test_accuracy_pct.mean().unstack().reindex(list(SOLVERS))
        acc.index = [SOLVERS[s] for s in acc.index]
        text += ["\n### Mean test accuracy (%)\n\n", acc.round(2).to_markdown(), "\n"]
        t = target[target.scenario == scenario].copy()
        rows = []
        for _, r in t.iterrows():
            row = {"Solver": SOLVERS[r.solver], "Median passes to ≤0.1 SE": f"{r.median_passes_to_target:g}",
                   "Masks reaching it": f"{int(r.masks_reaching_target)}/{masks[masks.scenario == scenario].mask_seed.nunique()}"}
            if r.solver != "svrg":
                row["Passes ratio vs SVRG (geo. mean, 95% CI)"] = (f"{r.ratio_vs_svrg:.2f} "
                                                                    f"[{r.ratio_ci95_low:.2f}, {r.ratio_ci95_high:.2f}]")
                row["Masks SVRG faster"] = int(r.masks_svrg_faster)
                row["Note"] = r.note if isinstance(r.note, str) else ""
            rows.append(row)
        text += [f"\n### Passes to reach ≤{design['target_se']} SE (censored at {design['budget_passes']:g})\n\n",
                 pd.DataFrame(rows).fillna("").to_markdown(index=False), "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
