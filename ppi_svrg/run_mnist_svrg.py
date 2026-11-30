"""Compare labeled SVRG and a two-epoch snapshot with the MNIST reproduction."""

from __future__ import annotations

import hashlib
import json
import platform
from types import SimpleNamespace

import numpy as np
from filelock import FileLock, Timeout

from ppi_svrg.mnist_data import load_mnist
from ppi_svrg.ppi_core import PPI_CONFIG
from ppi_svrg.run_mnist_ppi_svrg import make_splits, mean_ci, save_json, student_run, write_csv
from ppi_svrg.svrg_core import SNAPSHOT_INTERVALS

import torch


METHODS = ("baseline", "svrg", "svrg_2epoch", "soft_distill", "ppi_only", "ppi_svrg")
RATIOS = {"mnar_mild": 0.2, "mnar_severe": 0.05}
COMPARISONS = (("svrg", "baseline"), ("svrg_2epoch", "svrg"), ("ppi_svrg", "svrg"))
PPI_COMPARISONS = (("ppi_only", "baseline"), ("ppi_svrg", "ppi_only"), ("ppi_svrg", "baseline"))
TEACHER_COMPARISONS = (("soft_distill", "baseline"), ("ppi_only", "soft_distill"))


def read_reference(data_dir, reference_run):
    reference = reference_run.resolve()
    config = json.loads((reference / "run_config.json").read_text(encoding="utf-8-sig"))
    if config.get("smoke") or config.get("ppi_config") != PPI_CONFIG:
        raise ValueError("Use the full MNIST reproduction as the reference.")
    x, y, test_x, test_y, data = load_mnist(data_dir)
    if data["array_sha256"] != config["dataset_sha256"]:
        raise ValueError("MNIST arrays differ from the teacher reference dataset.")
    ref_a, ref_b, labeled = make_splits(
        len(x), config["teacher_n"], config["main_n"], config["label_n"],
        config["split_seed"], [0], config["labeling_seed"],
    )
    with np.load(reference / "split_manifest.npz", allow_pickle=False) as manifest:
        if not (np.array_equal(ref_a, manifest["A_train_indices"])
                and np.array_equal(ref_b, manifest["B_train_indices"])):
            raise ValueError("Stored A/B splits differ from the reference settings.")
        for key in manifest.files:
            if key.endswith("_visible_positions_in_B") and not np.array_equal(manifest[key], labeled[0]):
                raise ValueError("Stored visible-label split differs from the reference settings.")
    cache = reference / "teacher_logits_B.pt"
    cache_digest = hashlib.sha256(cache.read_bytes()).hexdigest()
    teacher = torch.load(cache, map_location="cpu", weights_only=True)
    if teacher.shape != (len(ref_b), 10) or not torch.isfinite(teacher).all():
        raise ValueError("Invalid teacher predictions for the MNIST B split.")

    return (config, cache_digest, x[ref_b], y[ref_b], teacher, test_x, test_y, labeled[0])


def read_inputs(args):
    config, cache_digest, images, labels, teacher, test_x, test_y, positions = read_reference(
        args.data_dir, args.reference_run,
    )
    if args.scenario in RATIOS:
        from ppi_svrg.exploratory.classwise_core import make_class_mask

        positions, _, _ = make_class_mask(
            labels, config["label_n"], RATIOS[args.scenario], range(5), args.mask_seed,
        )
    if args.smoke:
        positions = positions[:300]
        other = np.setdiff1d(np.arange(len(images)), positions)[:900]
        selected = np.concatenate((positions, other))
        images, labels, teacher = images[selected], labels[selected], teacher[selected]
        positions = np.arange(len(positions))
        test_x, test_y = test_x[:2000], test_y[:2000]

    return (config, cache_digest, torch.from_numpy(images[:, None]), positions,
            torch.from_numpy(labels[positions]), teacher,
            torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y))


def summarize(rows, out, pairs):
    summaries, comparisons = [], []
    for optimizer in sorted({row["optimizer"] for row in rows}):
        by_method = {}
        for method in METHODS:
            group = {r["seed"]: r for r in rows if r["optimizer"] == optimizer and r["method"] == method}
            if not group:
                continue
            by_method[method] = group
            mean, sd, low, high = mean_ci([r["test_accuracy_pct"] for r in group.values()])
            summaries.append({
                "optimizer": optimizer, "method": method, "seeds": len(group),
                "accuracy_mean_pct": mean, "accuracy_sd_pp": sd, "ci95_low_pct": low, "ci95_high_pct": high,
                "test_loss_mean": np.mean([r["test_loss"] for r in group.values()]),
                "gradient_examples": next(iter(group.values()))["gradient_examples"],
                "training_seconds_mean": np.mean([r["training_seconds"] for r in group.values()]),
            })
        for method, comparator in pairs:
            left, right = by_method.get(method, {}), by_method.get(comparator, {})
            common = sorted(left.keys() & right.keys())
            if not common:
                continue
            gains = [left[seed]["test_accuracy_pct"] - right[seed]["test_accuracy_pct"] for seed in common]
            mean, sd, low, high = mean_ci(gains)
            comparisons.append({
                "optimizer": optimizer, "method": method, "comparator": comparator, "paired_seeds": len(common),
                "accuracy_gain_mean_pp": mean, "sd_pp": sd, "ci95_low_pp": low, "ci95_high_pp": high,
                "positive_gain_seeds": sum(gain > 0 for gain in gains),
                "gradient_examples_change_pct": 100 * (left[common[0]]["gradient_examples"] /
                                                       right[common[0]]["gradient_examples"] - 1),
            })
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "paired_comparisons.csv", comparisons)


def train_comparison(args, out, run_config, training, inputs, device):
    guard = out / "run_config.json"
    if guard.exists() and json.loads(guard.read_text(encoding="utf-8")) != run_config:
        raise ValueError("This output has different experiment settings. Use a new --out directory.")
    save_json(guard, run_config)

    images, positions, labels, teacher, test_x, test_y = inputs
    rows, learning_curves = [], []
    methods = list(METHODS)
    pairs = COMPARISONS
    if args.include_ppi_only:
        pairs += PPI_COMPARISONS
    else:
        methods.remove("ppi_only")
    if args.include_soft_distill:
        pairs += TEACHER_COMPARISONS
    else:
        methods.remove("soft_distill")
    print(f"{args.scenario}: {len(labels):,} visible labels; {len(images):,} pool images; {device}", flush=True)
    for seed in args.seeds:
        for optimizer in args.optimizers:
            for method in methods:
                uses_teacher = method in ("soft_distill", "ppi_only", "ppi_svrg")
                row, curves = student_run(
                    training, optimizer, method, seed, images, positions, labels,
                    teacher if uses_teacher else None, test_x, test_y, out, device,
                )
                interval = SNAPSHOT_INTERVALS.get(method)
                anchor_size = len(images) if method == "ppi_svrg" else len(labels)
                gradient_batches_per_step = 2 if interval or uses_teacher else 1
                for epoch in curves:
                    refreshes = (epoch["epoch"] + interval - 1) // interval if interval else 0
                    batch_examples = epoch["updates"] * training.batch_size
                    if training.keep_last_batch:
                        batch_examples = epoch["epoch"] * len(labels)
                    work = gradient_batches_per_step * batch_examples + refreshes * anchor_size
                    learning_curves.append({**epoch, "snapshot_refreshes": refreshes, "gradient_examples": work})
                last = learning_curves[-1]
                rows.append({**row, "snapshot_refreshes": last["snapshot_refreshes"],
                             "gradient_examples": last["gradient_examples"]})
                write_csv(out / "final_metrics.csv", rows)
                write_csv(out / "learning_curves.csv", learning_curves)
                summarize(rows, out, pairs)
    print(f"Completed {len(rows)} fits. Results: {out}", flush=True)


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    selected_device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    device = torch.device(selected_device)
    out, reference = args.out.resolve(), args.reference_run.resolve()
    if out == reference or reference in out.parents:
        raise ValueError("Choose a run output outside the teacher reference.")
    config, cache_digest, images, positions, labels, teacher, test_x, test_y = read_inputs(args)
    training = SimpleNamespace(**{key: config[key] for key in (
        "epochs", "adam_lr", "momentum_lr", "batch_size", "anchor_batch_size",
        "eval_batch_size", "keep_last_batch",
    )}, log_every=10)
    if args.smoke:
        training.epochs, training.batch_size, training.log_every = 3, 64, 1
    if len(positions) < training.batch_size and not training.keep_last_batch:
        raise ValueError("The visible-label pool is smaller than the batch size.")
    run_config = {
        "version": "mnist-svrg-comparison-1.0", "smoke": args.smoke, "scenario": args.scenario,
        "mask_seed": args.mask_seed if args.scenario in RATIOS else None, "seeds": args.seeds,
        "optimizers": args.optimizers, "dataset_sha256": config["dataset_sha256"],
        "reference_fingerprint": config["fingerprint"], "teacher_logits_sha256": cache_digest,
        "anchor_pool": len(images), "visible_labels": len(labels), "test_examples": len(test_y),
        "device": str(device), "threads": args.threads, "python": platform.python_version(),
        "numpy": np.__version__, "torch": str(torch.__version__), **vars(training),
    }
    if args.include_ppi_only:
        run_config.update(version="mnist-ppi-ablation-1.0",
                          ppi_only_pool_batch="uniform_with_replacement_same_size_as_labeled_batch")
    if args.include_soft_distill:
        run_config.update(version="mnist-teacher-ablation-1.0", soft_distill="same_pool_and_weight_as_ppi_only")
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(out / ".run.lock"), timeout=0):
            train_comparison(args, out, run_config, training,
                             (images, positions, labels, teacher, test_x, test_y), device)
    except Timeout as error:
        raise SystemExit(f"Another experiment is writing to {out}.") from error

