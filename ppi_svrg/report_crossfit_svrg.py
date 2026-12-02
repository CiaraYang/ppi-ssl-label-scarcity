"""Tables for the cross-fit snapshot study (runs/crossfit_svrg -> report/crossfit_svrg)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"soft_distill": "Soft distillation", "ppi_only": "PPI-only", "original_svrg": "PPI-SVRG (standard)",
           "subsampled_svrg": "PPI-SVRG (light)"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}
CONTRASTS = {"original_svrg_vs_ppi": "Standard SVRG − PPI-only", "original_svrg_vs_distill": "Standard SVRG − soft distillation",
             "subsampled_svrg_vs_ppi": "Light SVRG − PPI-only", "subsampled_svrg_vs_distill": "Light SVRG − soft distillation",
             "ppi_vs_distill": "PPI-only − soft distillation"}
CONDITIONS = {"same_updates": "Same updates", "same_work": "Same gradient budget"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--scenario", choices=("mnar_severe", "mcar"), default="mnar_severe")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    name = "crossfit_svrg" if args.scenario == "mnar_severe" else f"crossfit_svrg_{args.scenario}"
    args.out = args.out or ROOT / "report" / name
    src = args.runs / name
    summary = pd.read_csv(src / "summary.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    teachers = pd.read_csv(src / "crossfit_teachers.csv", encoding="utf-8-sig")
    masks = int(summary.masks.iloc[0])
    args.out.mkdir(parents=True, exist_ok=True)
    setting = {"mnar_severe": "severe MNAR", "mcar": "MCAR"}[args.scenario]
    text = [f"# Is adding an SVRG snapshot to PPI worth it? ({setting}, equal-label-budget teacher)\n\n",
            f"Teacher: pool-wide OOF cross-fit on the student's own visible labels (mean {teachers.train_labels.mean():.0f} "
            f"labels, {teachers.train_labels_0_4.mean():.0f} of them digits 0–4; fold-teacher test accuracy "
            f"{teachers.teacher_test_accuracy_pct.mean():.1f}%, 0–4 recall {teachers.teacher_test_low_group_recall_pct.mean():.1f}%). "
            f"All arms read identical OOF logits, initialisation, batch streams and β schedule. {masks} masks; "
            "paired 95% t intervals over masks. Same gradient budget: the control's last checkpoint whose cumulative "
            "sample gradients do not exceed the snapshot arm's, snapshot refreshes included.\n"]

    rows = []
    for step in sorted({int(c[5:]) for c in summary.checkpoint if c.startswith("step_")}):
        for method, label in METHODS.items():
            v = summary[(summary.method == method) & (summary.checkpoint == f"step_{step}")].iloc[0]
            rows.append({"Updates": step, "Method": label, "Sample gradients": f"{v.gradient_examples:,.0f}",
                         **{l: f"{v[m] * s:.2f}" for m, (l, s) in METRICS.items()}})
    text += ["\n## Same updates (means)\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]

    for condition, clabel in CONDITIONS.items():
        rows = []
        for contrast, name in CONTRASTS.items():
            sub = paired[(paired.contrast == contrast) & (paired.condition == condition)]
            for step in sorted(sub.horizon.unique()):
                cell = sub[sub.horizon == step]
                first = cell.iloc[0]
                row = {"Comparison": name, "Horizon": step,
                       "Updates (treated / control)": f"{first.treated_updates} / {first.control_updates}",
                       "Gradients (treated / control)": f"{first.treated_gradient_examples:,} / {first.control_gradient_examples:,}"}
                for metric, (label, scale) in METRICS.items():
                    c = cell[cell.metric == metric].iloc[0]
                    row[label] = f"{c.mean_delta * scale:+.2f} [{c.ci95_low * scale:+.2f}, {c.ci95_high * scale:+.2f}]"
                row["Masks treated > control (acc.)"] = int(cell[cell.metric == "accuracy_pct"].improved_masks.iloc[0])
                rows.append(row)
        if rows:
            text += [f"\n## Paired differences: {clabel} (mean [95% CI])\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
