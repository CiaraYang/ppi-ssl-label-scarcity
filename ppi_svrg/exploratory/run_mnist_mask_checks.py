"""Check the fixed V2 candidates under new label masks; no test-based selection.

Each mask has its own guarded output folder. Seeds are paired within a mask;
the cross-mask summary averages seeds FIRST, then gives every mask equal weight.
This adds an experiment launcher, not a new optimizer or new performance claim.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

DEFAULT_METHODS = [
    "ppi_original", "stable_soft", "bounded_unweighted", "bounded_weighted",
    "quantile_bounded", "distill_only",
]
COMPARATORS = ["ppi_original", "stable_soft", "bounded_unweighted", "bounded_weighted", "distill_only"]


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(records):
    """Summarize independent masks, not an inflated number of optimizer seeds."""
    good = [r for r in records if r["status"] == "completed"]
    keys = [(r["mask_seed"], r["ratio"], r["method"], r["seed"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate mask/ratio/method/seed records")
    lookup = {k: r for k, r in zip(keys, records)}
    per_mask = []
    for mask, ratio, method in sorted({k[:3] for k in keys}):
        group = [r for r in records if (r["mask_seed"], r["ratio"], r["method"]) == (mask, ratio, method)]
        completed = [r for r in group if r["status"] == "completed"]
        per_mask.append({
            "mask_seed": mask, "ratio": ratio, "method": method,
            "successful_seeds": len(completed), "failed_seeds": len(group)-len(completed),
            **{metric: statistics.mean(r[metric] for r in completed) if completed else None
               for metric in ["accuracy_pct", "macro_f1", "focus_recall_pct", "other_recall_pct"]},
        })
    across = []
    for ratio, method in sorted({(r["ratio"], r["method"]) for r in per_mask}):
        group = [r for r in per_mask if (r["ratio"], r["method"]) == (ratio, method)]
        available = [r for r in group if r["successful_seeds"]]
        values = [r["accuracy_pct"] for r in available]
        across.append({
            "ratio": ratio, "method": method, "available_masks": len(available),
            "masks_with_failures": sum(r["failed_seeds"]>0 for r in group),
            "accuracy_mean_pct": statistics.mean(values) if values else None,
            "accuracy_sd_across_masks_pp": statistics.stdev(values) if len(values)>1 else None,
            "focus_recall_mean_pct": statistics.mean(r["focus_recall_pct"] for r in available) if available else None,
            "macro_f1_mean": statistics.mean(r["macro_f1"] for r in available) if available else None,
        })
    paired_masks = []
    for mask, ratio, method in sorted({(r["mask_seed"], r["ratio"], r["method"]) for r in good}):
        for comparator in COMPARATORS:
            if method == comparator:
                continue
            gains, focus = [], []
            for r in good:
                if (r["mask_seed"], r["ratio"], r["method"]) != (mask, ratio, method):
                    continue
                old = lookup.get((mask, ratio, comparator, r["seed"]))
                if old and old["status"] == "completed":
                    gains.append(r["accuracy_pct"]-old["accuracy_pct"])
                    focus.append(r["focus_recall_pct"]-old["focus_recall_pct"])
            if gains:
                paired_masks.append({"mask_seed":mask, "ratio":ratio, "method":method,
                    "comparator":comparator, "paired_optimizer_seeds":len(gains),
                    "accuracy_gain_pp":statistics.mean(gains), "focus_recall_gain_pp":statistics.mean(focus)})
    paired_across = []
    for ratio, method, comparator in sorted({(r["ratio"],r["method"],r["comparator"]) for r in paired_masks}):
        group = [r for r in paired_masks if (r["ratio"],r["method"],r["comparator"]) == (ratio,method,comparator)]
        gains = [r["accuracy_gain_pp"] for r in group]
        paired_across.append({"ratio":ratio, "method":method, "comparator":comparator,
            "paired_masks":len(gains), "mean_gain_pp":statistics.mean(gains),
            "sd_gain_across_masks_pp":statistics.stdev(gains) if len(gains)>1 else None,
            "positive_masks":sum(g>0 for g in gains),
            "focus_recall_gain_pp":statistics.mean(r["focus_recall_gain_pp"] for r in group)})
    return per_mask, across, paired_masks, paired_across


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/mnist_new_mask_checks"))
    parser.add_argument("--mask-seeds", type=int, nargs="+", default=[1,2,3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--ratios", type=float, nargs="+", default=[.2,.05])
    parser.add_argument("--focus-digits", type=int, nargs="+", default=[0,1,2,3,4])
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    for name in ["mask_seeds","seeds","ratios","methods","focus_digits"]:
        values = getattr(a,name)
        if len(values)!=len(set(values)):
            parser.error(f"Duplicate {name}")
    if any(x<0 for x in a.mask_seeds+a.seeds) or a.threads<1:
        parser.error("Seeds must be nonnegative; threads must be positive")
    if a.smoke and a.seeds != [0]:
        parser.error("Smoke uses optimizer seed 0; use --seeds 0")
    out = a.out.expanduser().resolve()
    reference = a.reference_run.expanduser().resolve()
    if out == reference or reference in out.parents:
        parser.error("Use an output outside the original teacher/reference folder")
    out.mkdir(parents=True, exist_ok=True)
    spec = {k: str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    spec["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec["test_policy"] = "fixed final epoch, all ten classes; no model selection by this launcher"
    guard = out/"mask_check_config.json"
    if guard.exists() and json.loads(guard.read_text()) != spec:
        parser.error("Output has a different experiment list; use a new --out")
    guard.write_text(json.dumps(spec,indent=2),encoding="utf-8")
    records = []
    env = os.environ.copy()
    for name,value in [("OMP_WAIT_POLICY","PASSIVE"),("KMP_BLOCKTIME","0"),("GOMP_SPINCOUNT","0")]:
        env.setdefault(name,value)
    for mask in a.mask_seeds:
        folder = out/f"mask_{mask}"
        cmd = [sys.executable,"-m","ppi_svrg.exploratory.run_mnist_classwise_ppi",
               "--data-dir",a.data_dir,"--reference-run",str(a.reference_run),
               "--out",str(folder),"--mask-seed",str(mask),"--threads",str(a.threads),"--device",a.device,
               "--ratios",*map(str,a.ratios),"--seeds",*map(str,a.seeds),
               "--focus-digits",*map(str,a.focus_digits),"--methods",*a.methods]
        if a.smoke:
            cmd.append("--smoke")
        print(f"\nLabel mask {mask}; fixed methods: {', '.join(a.methods)}",flush=True)
        subprocess.run(cmd, check=True, env=env)
        for f in sorted(folder.glob("*/*/final.json")):
            row = json.loads(f.read_text())
            if row["ratio"] in a.ratios and row["seed"] in a.seeds and row["method"] in a.methods:
                records.append({"mask_seed":mask,**row})
        write_csv(out/"all_final_metrics.csv",records)
        for name,rows in zip(["per_mask_summary.csv","summary_across_masks.csv",
                              "paired_gains_per_mask.csv","paired_gains_across_masks.csv"],aggregate(records)):
            write_csv(out/name,rows)
    print(f"\nSaved fixed-method mask comparisons to {out}",flush=True)
    if a.smoke:
        print("SMOKE ONLY: these scores are wiring checks, not research results.",flush=True)


if __name__ == "__main__":
    main()
