"""One training campaign for the 350-step confirmation and the 100–500-step sweep."""

from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import platform

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.run_mnist_missingness import METRICS, budget_schedule, interval_row
from ppi_svrg.run_mnist_step_budget import accuracy_p_value, adjust_win_tests, read_frozen_masks

SCENARIO = "mnar_severe"
DEVELOPMENT_SEEDS = tuple(range(5))
CONFIRMATION_SEEDS = tuple(range(100, 120))
CONFIRM_STEP = 350
STEPS = tuple(range(100, 501, 50))
BATCH_SIZE = fair.FAIR_PROTOCOL.batch_size
CANDIDATES = {"snapshot_128": (128, 1400), "snapshot_160": (160, 1050)}
SWEEP_CANDIDATE = "snapshot_160"
BASELINES = {"ppi_only": "ipw_ppi", "soft_distill": "soft_distill"}
VARIANTS = ("original_svrg", "subsampled_svrg")
SNAPSHOT_MODE = "ipw_ppi_svrg"
MATCHED_WORK = 2 * BATCH_SIZE * CONFIRM_STEP
ORIGINAL_WORK = MATCHED_WORK + fair.exposure(SNAPSHOT_MODE, CONFIRM_STEP, fair.FAIR_PROTOCOL)[1]
BASELINE_CONTROLS = {"step_350": CONFIRM_STEP, "work_227200": ORIGINAL_WORK // (2 * BATCH_SIZE)}
HYPOTHESES = {
    "reduced_snapshot_matched_updates_and_work": ("subsampled_svrg", "step_350"),
    "original_snapshot_matched_updates": ("original_svrg", "step_350"),
    "original_snapshot_matched_work": ("original_svrg", "work_227200"),
}
SUMMARY_KEYS = (*METRICS, "updates", "gradient_examples", "training_seconds", "unique_aux_pool_images")


@dataclass
class Arm:
    mode: str
    protocol: fair.Protocol
    correction_size: int | None
    checkpoints: dict[str, int]

    def schedule(self):
        mode = "ipw_ppi" if self.mode == "soft_distill" else self.mode
        return budget_schedule(self.protocol, mode, snapshot_batch_size=self.correction_size)


def initialize(data_dir, reference_dir, threads):
    """Initialize the frozen inputs once per worker."""
    global inputs
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    reference, logits_digest, x, y, teacher, test_x, test_y, visible = fair.read_reference(data_dir, reference_dir)
    if (len(x), reference["label_n"], reference["batch_size"], len(test_y)) != (30000, 3000, 256, 10000):
        raise ValueError("Use the bundled v1.2 MNIST reference.")
    train_ids, train_map = fair.student_partition(len(x))
    manifest = reference_dir.parent / "step_budget_masks.npz"
    frozen = read_frozen_masks(manifest, reference, logits_digest, [SCENARIO], DEVELOPMENT_SEEDS)
    if len(frozen) != len(DEVELOPMENT_SEEDS):
        raise ValueError("The frozen development masks must match the bundled teacher reference.")
    inputs = {
        "reference": reference, "teacher_logits_sha256": logits_digest,
        "development_masks_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "case": (torch.from_numpy(x[:, None]), teacher, y, visible, train_ids, train_map,
                 reference["label_n"], "oracle", None),
        "frozen": frozen, "test": (torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y)),
        "train_pool_id_sha256": fair.id_digest(train_ids),
        "validation_pool_id_sha256": fair.id_digest(np.flatnonzero(train_map < 0)),
    }


def collect(pool, out, phase, seeds, plan=None, *, run_case):
    cases, pending = {}, {}
    for seed in seeds:
        path = out / f"{phase}_{seed}.json"
        if path.is_file():
            cases[seed] = json.loads(path.read_text(encoding="utf-8"))
        else:
            pending[pool.submit(run_case, seed, plan)] = (seed, path)
    for future in as_completed(pending):
        seed, path = pending[future]
        cases[seed] = future.result()
        fair.save_json(path, cases[seed])
        print(f"{phase} mask {seed} complete ({len(cases)}/{len(seeds)})", flush=True)
    return [cases[seed] for seed in seeds]


def development_plan():
    plan = {}
    for name, (size, anchor) in CANDIDATES.items():
        protocol = replace(fair.FAIR_PROTOCOL, gradient_budget=MATCHED_WORK, anchor_size=anchor)
        arm = Arm(SNAPSHOT_MODE, protocol, size, {"step_350": CONFIRM_STEP})
        work = arm.schedule()
        if len(work) != CONFIRM_STEP + 1 or work[-1] != MATCHED_WORK:
            raise ValueError(f"{name} does not match the 350-step PPI-only budget.")
        plan[name] = arm
    return plan


def sweep_plan(steps):
    max_step = max(steps)
    cap = 2 * BATCH_SIZE * max_step + fair.exposure(SNAPSHOT_MODE, max_step, fair.FAIR_PROTOCOL)[1]
    protocol = replace(fair.FAIR_PROTOCOL, gradient_budget=cap)
    size, anchor = CANDIDATES[SWEEP_CANDIDATE]
    points = {f"step_{step}": step for step in steps}
    arms = {name: Arm(mode, protocol, None, points.copy()) for name, mode in BASELINES.items()}
    arms["original_svrg"] = Arm(SNAPSHOT_MODE, protocol, None, points.copy())
    arms["subsampled_svrg"] = Arm(SNAPSHOT_MODE, replace(protocol, anchor_size=anchor), size, points.copy())
    work = {name: arm.schedule() for name, arm in arms.items()}
    for variant in VARIANTS:
        for step in steps:
            for baseline in BASELINES:
                arms[baseline].checkpoints[f"{variant}_work_{step}"] = bisect_right(
                    work[baseline], work[variant][step],
                ) - 1
    return arms, work


def merged_plan(sweep, selected, candidates):
    # The original/selected sweep uses the same RNG, ramp, and fixed 350/443 steps.
    # Train a separate selected arm only if the validation choice changes.
    arms = {name: replace(arm, checkpoints=arm.checkpoints.copy()) for name, arm in sweep.items()}
    for baseline in BASELINES:
        arms[baseline].checkpoints.update(BASELINE_CONTROLS)
    lightweight = "subsampled_svrg"
    if selected != SWEEP_CANDIDATE:
        lightweight = "confirmation_light"
        arms[lightweight] = candidates[selected]
    return arms, lightweight


def run_development_mask(seed, arms):
    return train_mask(seed, arms, score_test=False)


def run_evaluation_mask(seed, arms):
    return train_mask(seed, arms, score_test=True)


def train_mask(seed, arms, *, score_test):
    frozen = inputs["frozen"].get((SCENARIO, seed))
    data, ipw, validation, counts = fair.make_case(SCENARIO, seed, *inputs["case"], revealed_labels=frozen)
    weights = torch.ones_like(ipw)
    scores = []
    test = inputs["test"] if score_test else None
    for name, arm in arms.items():
        rows, _, _ = fair.fit(
            arm.mode, data, weights, validation, test, arm.protocol, inputs["reference"], seed,
            torch.device("cpu"), (), False, fixed_checkpoints=arm.checkpoints,
            snapshot_batch_size=arm.correction_size,
        )
        scores.extend({"mask_seed": seed, "method": name, **row} for row in rows)
    return {"split": counts, "scores": scores}


def project_results(cases, views):
    results = []
    for case in cases:
        lookup = {(r["method"], r["checkpoint"]): r for r in case["scores"]}
        rows = []
        for method, (trained_arm, points) in views.items():
            rows.extend({**lookup[trained_arm, point], "method": method} for point in points)
        results.append({"split": case["split"], "scores": rows})
    return results


def summarize(cases):
    scores = [row for case in cases for row in case["scores"]]
    grouped = {}
    for row in scores:
        grouped.setdefault((row["method"], row["checkpoint"]), {})[row["mask_seed"]] = row
    seeds = {case["split"]["mask_seed"] for case in cases}
    means = {}
    for key, rows in grouped.items():
        if set(rows) != seeds:
            raise ValueError(f"Unpaired results for {key}")
        means[key] = {metric: float(np.mean([row[metric] for row in rows.values()])) for metric in SUMMARY_KEYS}
    return scores, grouped, means, len(seeds)


def paired_tests(grouped, treatment, control_point):
    pairs, p_values = [], []
    for baseline in BASELINES:
        control = grouped[baseline, control_point]
        for metric in METRICS:
            result = interval_row([row[metric] - control[seed][metric] for seed, row in treatment.items()], metric)
            p_value = accuracy_p_value(result) if metric == "accuracy_pct" else None
            pairs.append({"baseline": baseline, **result, "p_one_sided_accuracy": p_value})
            if p_value is not None:
                p_values.append(p_value)
    return pairs, max(p_values) if p_values else None


def write_confirmation(out, cases):
    scores, grouped, means, count = summarize(cases)
    summary = [{"method": method, "checkpoint": point, "masks": count,
                **{f"{metric}_mean": value for metric, value in values.items()}}
               for (method, point), values in means.items()]
    paired, tests = [], []
    for hypothesis, (method, control_point) in HYPOTHESES.items():
        rows, p = paired_tests(grouped, grouped[method, "step_350"], control_point)
        paired.extend({"hypothesis": hypothesis, **row} for row in rows)
        tests.append({"hypothesis": hypothesis, "masks": count, "p_win_all": p, "p_win_all_holm": None})
    adjust_win_tests(tests)
    fair.write_csv(out / "confirmation_scores.csv", scores)
    fair.write_csv(out / "split_counts.csv", [case["split"] for case in cases])
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "hypothesis_tests.csv", tests)


def write_sweep(out, cases, steps):
    scores, grouped, means, count = summarize(cases)
    summary = [{"method": method, "checkpoint": point, "masks": count, **values}
               for (method, point), values in means.items()]
    paired, tests = [], []
    for step in steps:
        point = f"step_{step}"
        for variant in VARIANTS:
            svrg = means[variant, point]
            for condition, control_point in (("same_steps", point), ("same_work", f"{variant}_work_{step}")):
                group = {"horizon": step, "method": variant, "condition": condition}
                rows, p = paired_tests(grouped, grouped[variant, point], control_point)
                paired.extend({**group, **row} for row in rows)
                strongest = max(BASELINES, key=lambda b: means[b, control_point]["accuracy_pct"])
                control = means[strongest, control_point]
                tests.append({
                    **group, "masks": count, "strongest_baseline": strongest,
                    "delta_vs_strongest_accuracy_pp": svrg["accuracy_pct"] - control["accuracy_pct"],
                    "svrg_accuracy_pct": svrg["accuracy_pct"],
                    "strongest_baseline_accuracy_pct": control["accuracy_pct"],
                    "baseline_updates": int(control["updates"]),
                    "svrg_gradient_examples": int(svrg["gradient_examples"]),
                    "baseline_gradient_examples": int(control["gradient_examples"]),
                    "p_win_all": p, "p_win_all_holm": None,
                })
    adjust_win_tests(tests)
    fair.write_csv(out / "checkpoints.csv", scores)
    fair.write_csv(out / "split_counts.csv", [case["split"] for case in cases])
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "win_windows.csv", tests)


def run(args):
    check_steps = (100, 350, 400) if args.quick else STEPS
    development_seeds = DEVELOPMENT_SEEDS[:1] if args.quick else DEVELOPMENT_SEEDS
    evaluation_seeds = CONFIRMATION_SEEDS[:2] if args.quick else CONFIRMATION_SEEDS
    worker_args = (args.data_dir, args.reference_run, args.threads)
    initialize(*worker_args)
    candidates = development_plan()
    sweep, work = sweep_plan(check_steps)
    if args.check_only:
        print("Verified MNIST, the teacher cache, development masks, and snapshot budgets.")
        return

    out = args.out / "snapshot_runs"
    out.mkdir(parents=True, exist_ok=True)
    design = {
        "version": "mnist-snapshots-consolidated-1", "scenario": SCENARIO, "quick": args.quick,
        "development_seeds": list(development_seeds), "confirmation_seeds": list(evaluation_seeds),
        "sweep_steps": list(check_steps), "confirm_step": CONFIRM_STEP,
        "candidates": {name: list(config) for name, config in CANDIDATES.items()},
        "sweep_candidate": SWEEP_CANDIDATE, "split_seed": fair.SPLIT_SEED, "train_weights": "ones",
        "selection_metric": "mean_oracle_ipw_validation_cross_entropy_at_350",
        "reference_fingerprint": inputs["reference"]["fingerprint"],
        "dataset_sha256": inputs["reference"]["dataset_sha256"],
        **{key: inputs[key] for key in ("teacher_logits_sha256", "development_masks_sha256",
                                        "train_pool_id_sha256", "validation_pool_id_sha256")},
        "protocol": asdict(fair.FAIR_PROTOCOL), "ppi_config": fair.PPI_CONFIG["adam"],
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "jobs": args.jobs, "threads": args.threads,
    }
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != design:
            raise ValueError(f"{out} contains a different study design. Choose another --out directory.")
        fair.save_json(config, design)
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"),
                                 initializer=initialize, initargs=worker_args) as pool:
            development = collect(pool, out, "development", development_seeds, candidates,
                                  run_case=run_development_mask)
            validation = [row for case in development for row in case["scores"]]
            losses = {name: float(np.mean([r["validation_ipw_loss"] for r in validation if r["method"] == name]))
                      for name in CANDIDATES}
            selected = min(losses, key=losses.get)
            selection = {"candidate": selected, "mean_validation_ipw_loss": losses}
            selection_file = out / "selection.json"
            if selection_file.is_file() and json.loads(selection_file.read_text(encoding="utf-8")) != selection:
                raise ValueError("Validation selection disagrees with the existing run.")
            fair.save_json(selection_file, selection)
            print(f"Validation selected {selected}.", flush=True)
            arms, lightweight = merged_plan(sweep, selected, candidates)
            evaluation = collect(pool, out, "evaluation", evaluation_seeds, arms, run_case=run_evaluation_mask)

        confirmation = args.out / "snapshot_confirm"
        scans = args.out / "snapshot_sweep"
        confirmation.mkdir(exist_ok=True)
        scans.mkdir(exist_ok=True)
        confirm_view = {name: (name, BASELINE_CONTROLS) for name in BASELINES}
        confirm_view.update(subsampled_svrg=(lightweight, ("step_350",)), original_svrg=("original_svrg", ("step_350",)))
        write_confirmation(confirmation, project_results(evaluation, confirm_view))
        fair.write_csv(confirmation / "development_scores.csv", validation)
        fair.save_json(confirmation / "selection.json", selection)
        fair.save_json(confirmation / "study_design.json", {
            **design, "student_updates": CONFIRM_STEP, "matched_work": MATCHED_WORK,
            "original_work": ORIGINAL_WORK, "baseline_checkpoints": BASELINE_CONTROLS,
            "test": "One-sided paired t tests. Maximum p across the two baselines, Holm across 3 hypotheses.",
        })

        sweep_view = {name: (name, arm.checkpoints) for name, arm in sweep.items()}
        write_sweep(scans, project_results(evaluation, sweep_view), check_steps)
        fair.save_json(scans / "study_design.json", {
            **design,
            "method_checkpoints": {
                name: {key: {"updates": step, "gradient_examples": work[name][step]}
                       for key, step in arm.checkpoints.items()}
                for name, arm in sweep.items()
            },
            "tests": "One-sided paired t tests. Maximum p across the two baselines, then Holm over the scan.",
        })
    print(f"Saved confirmation and sweep results under {args.out}", flush=True)
