"""Tables for the rectifier diagnostics (runs/rectifier_diagnostic -> report/rectifier_diagnostic)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"mnar_severe": "Severe MNAR", "mcar": "MCAR"}
TERMS = {"sup": "CE (labelled)", "beta_kd_lab": "β·KD (labelled)", "rect": "Rectifier", "rect_0_4": "Rectifier, 0–4",
         "rect_5_9": "Rectifier, 5–9", "beta_kd_pool": "β·KD (pool)", "total": "PPI gradient"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}
SIGNAL = {"ce_visible_labels": "CE on visible labels", "kd_labelled": "KD, labelled", "kd_unlabelled": "KD, unlabelled",
          "kd_gap_same_teacher_class": "KD gap (all)", "kd_gap_teacher_class_0_4": "KD gap (teacher class 0–4)",
          "kd_gap_teacher_class_5_9": "KD gap (teacher class 5–9)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "rectifier_diagnostic")
    args = parser.parse_args()
    src = args.runs / "rectifier_diagnostic"
    probes = pd.read_csv(src / "gradient_probe_summary.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    scores = pd.read_csv(src / "scores.csv", encoding="utf-8-sig")
    signal = pd.read_csv(src / "overfit_signal.csv", encoding="utf-8-sig")
    masks = scores.mask_seed.nunique()
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Rectifier diagnostics (equal-label-budget cross-fit teacher)\n\n",
            f"{masks} masks per setting. Gradient variance: tr Cov of each term's 256-image batch mean at θ_t on the "
            "PPI-only trajectory, 20 independent draws per point; share = term / PPI gradient (rectifier and pool "
            "batches are independent, so their shares add to ≈1). Full-labelled rectifier: every update averages the "
            "rectifier over all visible labels (no labelled sampling variance). KD gap: mean KD to the teacher on "
            "labelled images minus unlabelled pool images with the same teacher-predicted class.\n"]
    for scenario, name in SCENARIOS.items():
        s = probes[probes.scenario == scenario]
        share = s.pivot_table(index="updates", columns="term", values="share_of_total_tr_cov")[list(TERMS)]
        share.columns = [TERMS[c] for c in share.columns]
        text += [f"\n## {name}: share of PPI-gradient variance\n\n", share.round(2).reset_index().to_markdown(index=False), "\n"]
    rows = []
    for scenario, name in SCENARIOS.items():
        for step in sorted(paired.updates.unique()):
            row = {"Setting": name, "Updates": step}
            for method, label in (("ppi_only", "PPI-only acc."), ("full_rectifier", "Full rectifier acc.")):
                row[label] = f"{scores[(scores.scenario == scenario) & (scores.method == method) & (scores.updates == step)].accuracy_pct.mean():.2f}"
            for metric, (label, scale) in METRICS.items():
                c = paired[(paired.scenario == scenario) & (paired.updates == step) & (paired.metric == metric)].iloc[0]
                row[f"Δ {label}"] = f"{c.mean_delta * scale:+.2f} [{c.ci95_low * scale:+.2f}, {c.ci95_high * scale:+.2f}]"
            rows.append(row)
    text += ["\n## Full-labelled rectifier − PPI-only (same updates, mean [95% CI])\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
    for scenario, name in SCENARIOS.items():
        g = (signal[(signal.scenario == scenario) & signal.updates.isin([0, 100, 200, 350, 500, 700, 884])]
             .groupby(["trajectory", "updates"])[list(SIGNAL)].mean().round(3).rename(columns=SIGNAL).reset_index())
        text += [f"\n## {name}: overfitting signal (means over masks)\n\n", g.to_markdown(index=False), "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
