"""Tables for the alpha-SVRG cross-fit study (runs/crossfit_alpha_<scenario> -> report/crossfit_alpha_<scenario>)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"soft_distill": "Soft distillation", "ppi_only": "PPI-only", "original_svrg": "PPI-SVRG (archived)",
           "svrg_pool": "SVRG on pool term (α = 1)", "alpha_linear": "α-SVRG, linear decay 1→0",
           "alpha_optimal": "α-SVRG, estimated α*"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}
TREATED = ("original_svrg", "svrg_pool", "alpha_linear", "alpha_optimal")
CONDITIONS = {"same_updates": "Same updates", "same_work": "Same gradient budget"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--scenario", choices=("mnar_severe", "mcar"), default="mnar_severe")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    name = f"crossfit_alpha_{args.scenario}"
    out = args.out or ROOT / "report" / name
    src = args.runs / name
    summary = pd.read_csv(src / "summary.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    masks = int(summary.masks.iloc[0])
    setting = {"mnar_severe": "severe MNAR", "mcar": "MCAR"}[args.scenario]
    out.mkdir(parents=True, exist_ok=True)
    text = [f"# α-SVRG on the PPI pool term ({setting}, equal-label-budget cross-fit teacher)\n\n",
            "Update: g_sup + β[P_b(θ) − L_b(θ) − α(P_b(θ̃) − A(θ̃))]; α = 0 is PPI-only, α = 1 is textbook SVRG on "
            "the pool term. The archived PPI-SVRG (g_sup + β[A(θ̃) − L_b(θ̃)]) is shown for reference. "
            f"{masks} masks; paired 95% t intervals. Same gradient budget: the control's last checkpoint whose "
            "cumulative sample gradients do not exceed the snapshot arm's (snapshot pool batches and anchor "
            "refreshes counted).\n"]
    rows = []
    for step in sorted({int(c[5:]) for c in summary.checkpoint if c.startswith("step_")}):
        for method, label in METHODS.items():
            v = summary[(summary.method == method) & (summary.checkpoint == f"step_{step}")].iloc[0]
            alpha = v.get("mean_alpha")
            rows.append({"Updates": step, "Method": label, "Sample gradients": f"{v.gradient_examples:,.0f}",
                         "Mean α so far": "" if pd.isna(alpha) else f"{alpha:.2f}",
                         **{l: f"{v[m] * s:.2f}" for m, (l, s) in METRICS.items()}})
    text += ["\n## Same updates (means)\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
    for condition, clabel in CONDITIONS.items():
        for short, control in (("ppi", "PPI-only"), ("distill", "soft distillation")):
            rows = []
            for arm in TREATED:
                sub = paired[(paired.contrast == f"{arm}_vs_{short}") & (paired.condition == condition)]
                for step in sorted(sub.horizon.unique()):
                    cell = sub[sub.horizon == step]
                    first = cell.iloc[0]
                    row = {"Arm": METHODS[arm], "Horizon": step,
                           "Updates (arm / control)": f"{first.treated_updates} / {first.control_updates}"}
                    for metric, (label, scale) in METRICS.items():
                        c = cell[cell.metric == metric].iloc[0]
                        row[label] = f"{c.mean_delta * scale:+.2f} [{c.ci95_low * scale:+.2f}, {c.ci95_high * scale:+.2f}]"
                    row["Masks arm > control (acc.)"] = int(cell[cell.metric == "accuracy_pct"].improved_masks.iloc[0])
                    rows.append(row)
            text += [f"\n## {clabel}: arm − {control} (mean [95% CI])\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
    (out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {out / 'tables.md'}")


if __name__ == "__main__":
    main()
