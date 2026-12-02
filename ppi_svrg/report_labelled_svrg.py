"""Tables for the labelled-side SVRG study (runs/labelled_svrg -> report/labelled_svrg)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REGIMES = {"unit": "Severe MNAR, unit weights", "bbse": "Severe MNAR, estimated label-shift weights (BBSE)",
           "mcar_unit": "MCAR, unit weights"}
METHODS = {"soft_distill": "Soft distillation", "ppi": "Bounded PPI", "lsvrg": "Labelled-side PPI-SVRG",
           "full_rectifier": "Full-labelled rectifier (mechanism reference)"}
METRICS = {"accuracy_pct": ("Accuracy (%)", 1), "macro_f1": ("Macro-F1 (×100)", 100),
           "low_group_recall_pct": ("0–4 recall (%)", 1)}
STEPS = (200, 350, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default="labelled_svrg_v2")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    src = args.runs / args.name
    args.out = args.out or ROOT / "report" / args.name
    scores = pd.read_csv(src / "scores.csv", encoding="utf-8-sig")
    paired = pd.read_csv(src / "paired_comparisons.csv", encoding="utf-8-sig")
    weights = pd.read_csv(src / "weights.csv", encoding="utf-8-sig")
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Labelled-side PPI-SVRG on bounded PPI\n\n",
            f"{scores.mask_seed.nunique()} masks per regime; paired 95% t intervals. Update: β·P_b(θ) + r_b(θ) − "
            "(r_b(θ̃) − R̄(θ̃)), R̄ = full weighted rectifier over all visible labels at the snapshot, refreshed every "
            "11 updates; each snapshot term is one backward pass, so cost = 3×256 per update + ≈2,400 per refresh in "
            "per-image backward passes. Same "
            "gradient budget: the control checkpoint at exactly ⌊budget / 512⌋ updates. The full-labelled rectifier "
            "removes labelled minibatch sampling noise at fixed θ; it is a mechanism reference, not a hard upper bound "
            "on test accuracy. Choices (KL cap, refresh) were selected on development masks by validation "
            "labels, never test images.\n"]
    ess = weights.groupby("regime").ess.mean()
    text.append("\nMean labelled ESS: " + ", ".join(f"{REGIMES[r]} {ess[r]:.0f}" for r in REGIMES if r in ess) + ".\n")
    for regime, name in REGIMES.items():
        s = scores[(scores.regime == regime) & scores.updates.isin(STEPS)]
        rows = []
        for (step, method), g in s.groupby(["updates", "method"]):
            rows.append({"Updates": step, "Method": METHODS[method], "Sample gradients": f"{g.gradient_examples.mean():,.0f}",
                         **{l: f"{g[m].mean() * sc:.2f}" for m, (l, sc) in METRICS.items()}})
        text += [f"\n## {name}: means\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
        rows = []
        p = paired[paired.regime == regime]
        for (contrast, condition), g in p.groupby(["contrast", "condition"], sort=False):
            for step in STEPS:
                cell = g[g.horizon == step]
                row = {"Contrast": contrast.replace("_vs_", " − "), "Condition": condition.replace("_", " "),
                       "Horizon": step, "Control updates": f"{cell.control_updates_mean.iloc[0]:.0f}"}
                for metric, (label, sc) in METRICS.items():
                    v = cell[cell.metric == metric].iloc[0]
                    row[label] = f"{v.mean_delta * sc:+.2f} [{v.ci95_low * sc:+.2f}, {v.ci95_high * sc:+.2f}]"
                row["Masks better (acc.)"] = int(cell[cell.metric == "accuracy_pct"].improved_masks.iloc[0])
                rows.append(row)
        text += [f"\n## {name}: paired differences\n\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
    (args.out / "tables.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {args.out / 'tables.md'}")


if __name__ == "__main__":
    main()
