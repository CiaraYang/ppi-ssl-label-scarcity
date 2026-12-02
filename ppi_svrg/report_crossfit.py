"""Tables for the equal-label-budget cross-fit study (runs/crossfit_study -> report/crossfit_study)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"mcar": "MCAR", "mnar_severe": "Severe MNAR"}
METHODS = {"supervised": "Supervised", "soft_distill": "Soft distillation", "ppi_only": "PPI"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}
CONTRASTS = {"ppi_vs_distill": "PPI − soft distillation", "distill_vs_supervised": "Soft distillation − supervised",
             "ppi_vs_supervised": "PPI − supervised"}


def md(frame):
    return frame.to_markdown(index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "crossfit_study")
    args = parser.parse_args()
    src = args.runs / "crossfit_study"
    summary = pd.read_csv(src / "summary.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    teachers = pd.read_csv(src / "crossfit_teachers.csv", encoding="utf-8-sig")
    splits = pd.read_csv(src / "split_counts.csv", encoding="utf-8-sig")
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Equal-label-budget study: PPI vs soft distillation with a pool-wide OOF cross-fit teacher\n\n",
            "Every arm uses only the student's visible training labels; the teacher is trained on those labels "
            "with 5 label-independent folds of the 24,000-image pool, so every training image has exactly one "
            "out-of-fold prediction. Soft distillation and PPI read identical teacher logits, initialisation, "
            "batch order, updates and β schedule. 20 label masks per setting; paired 95% t intervals over masks.\n"]

    rows = []
    for scenario, name in SCENARIOS.items():
        t, sp = teachers[teachers.scenario == scenario], splits[splits.scenario == scenario]
        rows.append({"Setting": name, "Visible train labels": f"{t.train_labels.mean():.0f}",
                     "of which digits 0–4": f"{t.train_labels_0_4.mean():.0f}",
                     "Teacher OOF acc. on visible (%)": f"{t.oof_accuracy_on_visible_pct.mean():.1f}",
                     "Fold-teacher test acc. (%)": f"{t.teacher_test_accuracy_pct.mean():.1f}",
                     "Fold-teacher 0–4 test recall (%)": f"{t.teacher_test_low_group_recall_pct.mean():.1f}",
                     "Oracle-IPW ESS (simulation only)": f"{sp.simulation_only_oracle_ipw_ess.mean():.0f}"})
    text += ["\n## Table 1. Labels and cross-fit teacher (means over masks)\n\n", md(pd.DataFrame(rows)), "\n"]

    for metric, (label, scale) in METRICS.items():
        rows = []
        for scenario, name in SCENARIOS.items():
            for step in sorted(summary.updates.unique()):
                row = {"Setting": name, "Updates": step}
                for method, mlabel in METHODS.items():
                    v = summary[(summary.scenario == scenario) & (summary.method == method) & (summary.updates == step)]
                    row[mlabel] = f"{float(v[metric].iloc[0]) * scale:.2f}"
                rows.append(row)
        text += [f"\n## {label}\n\n", md(pd.DataFrame(rows)), "\n"]

    rows = []
    for scenario, name in SCENARIOS.items():
        for contrast, clabel in CONTRASTS.items():
            for step in sorted(paired.updates.unique()):
                row = {"Setting": name, "Comparison": clabel, "Updates": step}
                for metric, (label, scale) in METRICS.items():
                    c = paired[(paired.scenario == scenario) & (paired.contrast == contrast)
                               & (paired.updates == step) & (paired.metric == metric)].iloc[0]
                    row[label] = (f"{c.mean_delta * scale:+.2f} [{c.ci95_low * scale:+.2f}, {c.ci95_high * scale:+.2f}]")
                row["Masks treated > control (acc.)"] = int(paired[(paired.scenario == scenario)
                                                                  & (paired.contrast == contrast)
                                                                  & (paired.updates == step)
                                                                  & (paired.metric == "accuracy_pct")].improved_masks.iloc[0])
                rows.append(row)
    text += ["\n## Paired differences (mean [95% CI], 20 masks)\n\n", md(pd.DataFrame(rows)), "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
