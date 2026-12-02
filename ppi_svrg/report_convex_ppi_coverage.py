"""Tables for the convex PPI coverage study (runs/convex_ppi_coverage -> report/convex_ppi_coverage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"mcar": "MCAR", "mnar_severe": "Severe MNAR (design-known class weights)"}
NAMES = {"exact": "Exact PPI solution (L-BFGS)", "sgd_const": "SGD, constant lr", "adam": "Adam", "svrg": "SVRG (snapshot)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default="convex_ppi_coverage_v2")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    src = args.runs / args.name
    args.out = args.out or ROOT / "report" / args.name
    d = pd.read_csv(src / "coverage.csv", encoding="utf-8-sig")
    design = json.loads((src / "study_design.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Coverage of PPI confidence intervals when the PPI objective is optimised inexactly\n\n",
            f"Convex PPI (λ = 1, multinomial logistic, L2 = {design['mu']}), teacher fixed (mask {design['teacher_mask']}, its "
            f"labels removed from the population), {design['resamples']} labelled resamples per setting. Nominal 95% CIs for the "
            "10 mean centred logits (sandwich SE, Hessian computed per resample at the exact solution), centred at the solver's estimate after a given number of effective passes (SVRG's "
            "snapshot passes counted). Coverage = share of (resample, functional) pairs whose CI contains the true value "
            "c_k(θ*), θ* fitted on the hidden true labels; Monte-Carlo SE of a coverage near 95% with 200 resamples ≈ 1.5 pp "
            "per functional (pairs within a resample are correlated).\n"]
    for scenario, name in SCENARIOS.items():
        s = d[d.scenario == scenario].copy()
        s["passes"] = s.passes.astype(object).where(s.estimator != "exact", "exact")
        rows = []
        for (est, passes), g in s.groupby(["estimator", "passes"], sort=False):
            rows.append({"Estimator": NAMES[est], "Passes": passes,
                         "Coverage (%)": f"{100 * g.coverage_mean.mean():.1f}",
                         "All 10 covered (%)": f"{100 * g.all_covered.mean():.1f}",
                         "Mean CI half-width": f"{g.half_width_mean.mean():.3f}",
                         "Median opt. error / SE": f"{g.opt_error_over_se_max.median():.2f}"})
        order = {n: i for i, n in enumerate(NAMES.values())}
        table = pd.DataFrame(rows).sort_values(["Estimator", "Passes"], key=lambda c: c.map(order) if c.name == "Estimator"
                                               else c.map(lambda v: 1e9 if v == "exact" else float(v)))
        text += [f"\n## {name}\n\nResamples: {s['resample'].nunique()}; mean labels {s.labels.mean():.0f}, mean ESS {s.ess.mean():.0f}.\n\n",
                 table.to_markdown(index=False), "\n"]
        per = s[s.estimator == "exact"][[f"covered_{k}" for k in range(10)]].mean() * 100
        text += ["\nExact-solution coverage by functional (%): " + ", ".join(f"class {k} {v:.0f}" for k, v in enumerate(per)) + "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
