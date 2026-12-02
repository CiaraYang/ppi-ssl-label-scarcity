"""Tables for the bounded-PPI study (runs/bounded_ppi -> report/bounded_ppi)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"mnar_severe": "Severe MNAR", "mcar": "MCAR"}
METHODS = {"soft_distill": "Soft distillation", "ppi_only": "PPI-only", "ppi_bounded": "Bounded PPI (KL cap 1)"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "bounded_ppi")
    args = parser.parse_args()
    src = args.runs / "bounded_ppi"
    scores = pd.read_csv(src / "scores.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    signal = pd.read_csv(src / "overfit_signal.csv", encoding="utf-8-sig")
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Bounded PPI (equal-label-budget cross-fit teacher)\n\n",
            f"{scores.mask_seed.nunique()} masks per setting; paired 95% t intervals; equal updates and equal sample "
            "gradients (all arms cost 512 per update). Bounded PPI caps the labelled-side KL(q‖p_T) at 1 nat; the cap "
            "was chosen on development masks 200–203.\n"]
    for scenario, name in SCENARIOS.items():
        s = scores[scores.scenario == scenario]
        for metric, (label, scale) in METRICS.items():
            t = s.pivot_table(index="method", columns="updates", values=metric) * scale
            t.index = [METHODS[m] for m in t.index]
            text += [f"\n## {name}: {label} (means)\n\n", t.round(2).to_markdown(), "\n"]
        rows = []
        for contrast in paired.contrast.unique():
            t, c = contrast.split("_vs_")
            for step in sorted(paired.updates.unique()):
                cell = paired[(paired.scenario == scenario) & (paired.contrast == contrast) & (paired.updates == step)]
                row = {"Contrast": f"{METHODS[t]} − {METHODS[c]}", "Updates": step}
                for metric, (label, scale) in METRICS.items():
                    v = cell[cell.metric == metric].iloc[0]
                    row[label] = f"{v.mean_delta * scale:+.2f} [{v.ci95_low * scale:+.2f}, {v.ci95_high * scale:+.2f}]"
                row["Masks better (acc.)"] = int(cell[cell.metric == "accuracy_pct"].improved_masks.iloc[0])
                rows.append(row)
        text += [f"\n## {name}: paired differences\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
        g = (signal[(signal.scenario == scenario) & signal.updates.isin([200, 350, 500, 700, 875])]
             .groupby(["method", "updates"])[["labelled_logit_norm", "ce_visible_labels", "kd_gap_same_teacher_class",
                                              "kd_gap_teacher_class_0_4"]].mean().round(3).reset_index())
        text += [f"\n## {name}: labelled logit norm and overfitting signal (means)\n\n", g.to_markdown(index=False), "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
