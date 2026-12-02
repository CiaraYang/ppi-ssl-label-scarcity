"""Tables for the rectifier-schedule study (runs/rectifier_schedule -> report/rectifier_schedule)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"mnar_severe": "Severe MNAR", "mcar": "MCAR"}
METHODS = {"soft_distill": "Soft distillation (κ = 0)", "ppi_only": "PPI-only (κ = 1)",
           "kappa_linear": "κ linear 1→0 over 500 updates", "kappa_monitor": "κ = 0 once KD gap > 0"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}
CONTRASTS = {"kappa_linear_vs_ppi": ("κ linear", "PPI-only"), "kappa_linear_vs_distill": ("κ linear", "soft distillation"),
             "kappa_monitor_vs_ppi": ("κ monitor", "PPI-only"), "kappa_monitor_vs_distill": ("κ monitor", "soft distillation"),
             "ppi_vs_distill": ("PPI-only", "soft distillation")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "rectifier_schedule")
    args = parser.parse_args()
    src = args.runs / "rectifier_schedule"
    scores = pd.read_csv(src / "scores.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    signal = pd.read_csv(src / "overfit_signal.csv", encoding="utf-8-sig")
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Decaying the PPI rectifier (equal-label-budget cross-fit teacher)\n\n",
            f"{scores.mask_seed.nunique()} masks per setting; paired 95% t intervals; equal updates. Update: "
            "CE(labelled) + β[KD(pool) − κ_t KD(labelled)]. All arms cost the same sample gradients per update; "
            "the monitor uses forward passes on training images only.\n"]
    for scenario, name in SCENARIOS.items():
        s = scores[scores.scenario == scenario]
        means = s.groupby(["updates", "method"])[list(METRICS)].mean().reset_index()
        rows = [{"Updates": r.updates, "Method": METHODS[r.method],
                 **{l: f"{r[m] * sc:.2f}" for m, (l, sc) in METRICS.items()}}
                for _, r in means.iterrows()]
        switch = pd.to_numeric(s[(s.method == "kappa_monitor") & (s.updates == s.updates.max())].monitor_switch_step,
                               errors="coerce")
        text += [f"\n## {name}: means\n\n", pd.DataFrame(rows).to_markdown(index=False),
                 f"\n\nMonitor switch step: median {switch.median():.0f}, range {switch.min():.0f}–{switch.max():.0f}, "
                 f"never switched on {int(switch.isna().sum())} masks.\n"]
        rows = []
        for contrast, (t, c) in CONTRASTS.items():
            for step in sorted(paired.updates.unique()):
                cell = paired[(paired.scenario == scenario) & (paired.contrast == contrast) & (paired.updates == step)]
                row = {"Contrast": f"{t} − {c}", "Updates": step}
                for metric, (label, sc) in METRICS.items():
                    v = cell[cell.metric == metric].iloc[0]
                    row[label] = f"{v.mean_delta * sc:+.2f} [{v.ci95_low * sc:+.2f}, {v.ci95_high * sc:+.2f}]"
                row["Masks better (acc.)"] = int(cell[cell.metric == "accuracy_pct"].improved_masks.iloc[0])
                rows.append(row)
        text += [f"\n## {name}: paired differences\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
        g = (signal[(signal.scenario == scenario) & signal.updates.isin([200, 350, 500, 700, 884])]
             .groupby(["method", "updates"])[["ce_visible_labels", "kd_gap_same_teacher_class", "kd_gap_teacher_class_0_4"]]
             .mean().round(3).reset_index())
        text += [f"\n## {name}: overfitting signal (means)\n\n", g.to_markdown(index=False), "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
