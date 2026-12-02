"""Tables for the bounded-PPI snapshot study (runs/bounded_svrg_<scenario> -> report/bounded_svrg_<scenario>)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"soft_distill": "Soft distillation", "ppi_only": "Bounded PPI", "original_svrg": "PPI-SVRG (GYX standard)",
           "subsampled_svrg": "PPI-SVRG (GYX light)", "svrg_pool": "SVRG on pool term (α = 1)",
           "alpha_linear": "α-SVRG, linear decay 1→0"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}
TREATED = ("original_svrg", "subsampled_svrg", "svrg_pool", "alpha_linear")
CONDITIONS = {"same_updates": "Same updates", "same_work": "Same gradient budget"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--scenario", choices=("mnar_severe", "mcar"), default="mnar_severe")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--lr-mult", type=float, default=1.0)
    args = parser.parse_args()
    name = f"bounded_svrg_{args.scenario}" if args.lr_mult == 1 else f"bounded_svrg_lr{args.lr_mult:g}_{args.scenario}"
    out = args.out or ROOT / "report" / name
    src = args.runs / name
    summary = pd.read_csv(src / "summary.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    masks = int(summary.masks.iloc[0])
    setting = {"mnar_severe": "severe MNAR", "mcar": "MCAR"}[args.scenario]
    out.mkdir(parents=True, exist_ok=True)
    text = [f"# Snapshot arms on bounded PPI ({setting}, equal-label-budget cross-fit teacher)\n\n",
            "Base: bounded PPI, g_sup + β[P_b(θ) − L_b^cap(θ)] with the labelled KL capped at 1 nat (also at the snapshot). "
            "GYX standard: g_sup + β[A(θ̃) − L_b^cap(θ̃)], 1500-image anchor every 11 updates; GYX light: 160-image "
            "snapshot correction, 1050-image anchor. α-SVRG: g_sup + β[P_b(θ) − L_b^cap(θ) − α(P_b(θ̃) − A(θ̃))]. "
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
        for short, control in (("ppi", "bounded PPI"), ("distill", "soft distillation")):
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
