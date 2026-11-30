"""Measure when PPI-SVRG improves test accuracy at a fixed number of Adam updates."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math
import platform

from filelock import FileLock, Timeout
import numpy as np
from scipy.stats import t as student_t
import torch

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.run_mnist_missingness import METRICS, SCENARIOS, budget_schedule, interval_row


BASELINES = {
    "adam": ("ipw", "ipw"),
    "soft_distill": ("soft_distill", "ipw_ppi"),
    "ppi_only": ("ipw_ppi", "ipw_ppi"),
}
METHODS = {**BASELINES, "ppi_svrg": ("ipw_ppi_svrg", "ipw_ppi_svrg")}
UPDATE_LIMITS = tuple(range(50, 551, 50))
FAIR_PROTOCOL = fair.FAIR_PROTOCOL
SPLIT_SEED = fair.SPLIT_SEED


def read_frozen_masks(path, reference, logits_digest, scenarios, seeds):
    masks = {}
    if not path.is_file():
        return masks
    with np.load(path, allow_pickle=False) as stored:
        if (stored["teacher_logits_sha256"].item() != logits_digest
                or stored["reference_fingerprint"].item() != reference["fingerprint"]):
            return masks
        for scenario in scenarios:
            for seed in seeds:
                key = f"{scenario}_{seed}"
                if f"{key}_positions" in stored:
                    masks[scenario, seed] = (stored[f"{key}_positions"], stored[f"{key}_propensities"],
                                             {"expected_labels": stored[f"{key}_expected"].item()})
    return masks


def checkpoint_plan(updates):
    work_cap = FAIR_PROTOCOL.gradient_budget
    plans = {
        method: {**{f"updates_{step}": step for step in updates},
                 "same_work": len(budget_schedule(FAIR_PROTOCOL, budget_mode)) - 1}
        for method, (_, budget_mode) in METHODS.items()
    }
    snapshot_cost = fair.exposure("ipw_ppi_svrg", max(updates), FAIR_PROTOCOL)[1]
    budget = max(work_cap, max(updates) * 2 * FAIR_PROTOCOL.batch_size + snapshot_cost)
    return replace(FAIR_PROTOCOL, gradient_budget=budget), plans


def accuracy_p_value(result):
    n, delta, sd = (result[key] for key in ("paired_masks", "mean_delta", "sd"))
    if n < 2:
        return None
    if sd == 0.0:
        return 0.0 if delta > 0.0 else 1.0
    return float(student_t.sf(delta * math.sqrt(n) / sd, df=n - 1))


def adjust_win_tests(windows):
    """Holm across the fixed update limits and missingness mechanisms."""
    ranked = sorted((row for row in windows if row["p_win_all"] is not None),
                    key=lambda row: row["p_win_all"])
    adjusted = 0.0
    for rank, row in enumerate(ranked):
        adjusted = max(adjusted, min(1.0, (len(ranked) - rank) * row["p_win_all"]))
        row["p_win_all_holm"] = adjusted


def write_results(out, cases):
    scores = [row for case in cases for row in case["scores"]]
    by_group = {}
    for row in scores:
        key = (row["scenario"], row["checkpoint"])
        by_group.setdefault(key, {})[row["mask_seed"], row["method"]] = row
    summary, comparisons, windows = [], [], []
    keys = (*METRICS, "updates", "gradient_examples", "training_seconds",
            "validation_ipw_loss", "unique_aux_pool_images", "aux_pool_draws")
    for (scenario, checkpoint), rows in by_group.items():
        seeds = sorted({seed for seed, _ in rows})
        group = {"scenario": scenario, "checkpoint": checkpoint}
        means = {}
        for method in METHODS:
            means[method] = {
                key: float(np.mean([rows[seed, method][key] for seed in seeds]))
                for key in keys
            }
            summary.append({**group, "method": method, "masks": len(seeds),
                            **{f"{key}_mean": value for key, value in means[method].items()}})
        accuracy_tests = []
        for baseline in BASELINES:
            for metric in METRICS:
                differences = [rows[seed, "ppi_svrg"][metric] - rows[seed, baseline][metric]
                               for seed in seeds]
                result = interval_row(differences, metric)
                p_value = accuracy_p_value(result) if metric == "accuracy_pct" else None
                comparisons.append({**group, "baseline": baseline, **result, "p_one_sided_accuracy": p_value})
                if metric == "accuracy_pct":
                    accuracy_tests.append((result, p_value))
        if checkpoint == "same_work":
            continue
        best = max(BASELINES, key=lambda method: means[method]["accuracy_pct"])
        strongest_delta = means["ppi_svrg"]["accuracy_pct"] - means[best]["accuracy_pct"]
        windows.append({
            **group, "updates": int(means["ppi_svrg"]["updates"]), "masks": len(seeds),
            "strongest_baseline": best,
            "ppi_svrg_accuracy_pct": means["ppi_svrg"]["accuracy_pct"],
            "strongest_baseline_accuracy_pct": means[best]["accuracy_pct"],
            "delta_vs_strongest_accuracy_pp": strongest_delta,
            "ppi_svrg_gradient_examples": int(means["ppi_svrg"]["gradient_examples"]),
            "strongest_baseline_gradient_examples": int(means[best]["gradient_examples"]),
            "all_mean_deltas_positive": all(result["mean_delta"] > 0 for result, _ in accuracy_tests),
            "all_nominal_ci95_low_positive": all(result["ci95_low"] is not None and result["ci95_low"] > 0
                                                 for result, _ in accuracy_tests),
            "p_win_all": max(p for _, p in accuracy_tests) if len(seeds) > 1 else None,
            "p_win_all_holm": None,
        })
    adjust_win_tests(windows)
    fair.write_csv(out / "checkpoints.csv", scores)
    fair.write_csv(out / "split_counts.csv", [case["split"] for case in cases])
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", comparisons)
    fair.write_csv(out / "win_windows.csv", windows)


def run_case(scenario, seed, case, test, protocol, plans, reference, device):
    data, ipw, validation, counts = case
    print(f"{scenario} mask {seed}: {counts['train_labels']} training labels, "
          f"{counts['validation_labels']} validation labels", flush=True)
    scores = []
    for method, (mode, _) in METHODS.items():
        rows, _, _ = fair.fit(mode, data, torch.ones_like(ipw), validation, test, protocol, reference,
                             seed, device, (), False, fixed_checkpoints=plans[method])
        scores.extend({"scenario": scenario, "mask_seed": seed, "method": method, **row} for row in rows)
        last_fixed = rows[-2]  # The matched-work checkpoint is stored last.
        print(f"  {method}: {last_fixed['updates']} updates, accuracy "
              f"{last_fixed['accuracy_pct']:.2f}%, {last_fixed['training_seconds']:.1f}s", flush=True)
    return {"scores": scores, "split": counts}


def run(args):
    updates = sorted(set(args.updates))
    seeds = sorted(set(args.mask_seeds))
    scenarios = list(dict.fromkeys(args.scenarios))
    if updates[0] < 1 or seeds[0] < 0 or args.threads < 1:
        raise ValueError("Use positive update limits and thread count, and nonnegative mask seeds.")
    out, ref = args.out.resolve(), args.reference_run.resolve()
    if out == ref or ref in out.parents:
        raise ValueError("Use an output directory outside the teacher reference.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    reference, logits_digest, x, y, teacher, test_x, test_y, visible = fair.read_reference(args.data_dir, ref)
    if (len(x), reference["label_n"], reference["batch_size"]) != (30000, 3000, 256):
        raise ValueError("Use the v1.2 reference with a 30,000-image B pool and 3,000-label budget.")
    train_ids, train_map = fair.student_partition(len(x))
    val_ids = np.flatnonzero(train_map < 0)
    images = torch.from_numpy(x[:, None])
    test = torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y)
    protocol, plans = checkpoint_plan(updates)
    mask_path = ref.parent / "step_budget_masks.npz"
    frozen_masks = read_frozen_masks(mask_path, reference, logits_digest, scenarios, seeds)
    config = {
        "version": "mnist-step-budget-1.0", "updates": updates, "mask_seeds": seeds, "scenarios": scenarios,
        "primary_metric": "accuracy_pct", "secondary_metrics": [k for k in METRICS if k != "accuracy_pct"],
        "primary_tests": "paired one-sided t tests; maximum p for winning against all; Holm over update limits and scenarios",
        "same_work_cap": FAIR_PROTOCOL.gradient_budget, "method_checkpoints": plans,
        "split_seed": SPLIT_SEED, "b_train_pool": len(train_ids), "b_validation_pool": len(val_ids),
        "test_size": len(test_y), "expected_visible_labels_total": reference["label_n"],
        "train_pool_id_sha256": fair.id_digest(train_ids), "validation_pool_id_sha256": fair.id_digest(val_ids),
        "reference_fingerprint": reference["fingerprint"], "dataset_sha256": reference["dataset_sha256"],
        "teacher_logits_sha256": logits_digest, "train_weights": "ones",
        "frozen_masks_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest() if frozen_masks else None,
        "frozen_masks_used": len(frozen_masks),
        "validation_metric": "oracle-IPW cross-entropy on held-out visible labels",
        "optimizer": "adam", "lr": reference["adam_lr"], "ppi_config": fair.PPI_CONFIG["adam"],
        "device": str(device), "threads": args.threads, "python": platform.python_version(),
        "numpy": np.__version__, "torch": str(torch.__version__), "protocol": asdict(protocol),
    }

    def make_case(scenario, seed):
        case = fair.make_case(scenario, seed, images, teacher, y, visible, train_ids, train_map,
                              reference["label_n"], "oracle", None,
                              revealed_labels=frozen_masks.get((scenario, seed)))
        if len(case[0][-1]) < protocol.batch_size:
            raise ValueError("The fixed split produced fewer visible training labels than one batch.")
        return case

    if args.check_only:
        for scenario in scenarios:
            for seed in seeds:
                _, _, _, counts = make_case(scenario, seed)
                print(f"{scenario} mask {seed}: {counts['train_labels']} training labels, "
                      f"{counts['validation_labels']} validation labels")
        print("Verified the reference, split, masks, and update limits.")
        return
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(out / ".run.lock"), timeout=0):
            guard = out / "run_config.json"
            if guard.exists() and json.loads(guard.read_text(encoding="utf-8")) != config:
                raise ValueError("The output folder contains a different configuration. Use a new --out directory.")
            fair.save_json(guard, config)
            cases = []
            for scenario in scenarios:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.exists():
                        result = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        result = run_case(scenario, seed, make_case(scenario, seed), test, protocol, plans,
                                          reference, device)
                        fair.save_json(path, result)
                    cases.append(result)
                write_results(out, cases)
    except Timeout as error:
        raise SystemExit(f"Another experiment is writing to {out}.") from error
    print(f"Completed {len(cases)} scenario/mask pairs. Results: {out}", flush=True)

