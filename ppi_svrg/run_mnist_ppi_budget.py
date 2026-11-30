"""Compare three PPI training routes under one student gradient budget."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import math
import platform
import time

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, anchor_gradient, auxiliary_loss, corrected_gradients, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_ppi_svrg import (
    epoch_batches, evaluate, mean_ci, save_checkpoint, save_json, seed_everything, sync, to_x, write_csv,
)
from ppi_svrg.run_mnist_svrg import read_inputs


METHODS = ("ppi_only", "ppi_wide", "late_snapshot")
PAIRS = (("ppi_wide", "ppi_only"), ("late_snapshot", "ppi_only"), ("late_snapshot", "ppi_wide"))


@dataclass(frozen=True)
class Protocol:
    batch: int
    wide_batch: int
    anchor_size: int
    refresh_interval: int
    prefix_updates: int
    max_updates: int
    budgets: tuple[int, ...]


@dataclass
class Progress:
    updates: int = 0
    work: int = 0
    refreshes: int = 0
    seconds: float = 0.0


def minibatches(protocol, seed, labeled_count, pool_count):
    """Preserve v1.2 draws, with a separate stream for the wide batch's extra images."""
    steps = labeled_count // protocol.batch
    batches = []
    for epoch in range(math.ceil(protocol.max_updates / steps)):
        base_rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 5127]))
        extra_rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 12089]))
        base = base_rng.integers(pool_count, size=(steps, protocol.batch))
        extra = extra_rng.integers(pool_count, size=(steps, protocol.wide_batch - protocol.batch))
        for step, local in enumerate(epoch_batches(labeled_count, protocol.batch, seed, epoch, False)):
            pool = torch.from_numpy(base[step])
            wide = torch.from_numpy(np.concatenate((base[step], extra[step])))
            batches.append((local, pool, wide))
    return batches[:protocol.max_updates]


def train_phase(method, progress, model, optimizer, inputs, batches, protocol, seed,
                device, reference, budgets, stop_updates):
    images, positions, labels, teacher, test_x, test_y = inputs
    ppi = PPI_CONFIG["adam"]
    temperature = ppi["temperature"]
    rho = 1 - len(labels) / len(images)
    uses_snapshot = method == "late_snapshot"
    anchor = snapshot = None
    records = []
    marks = iter(budgets)
    cap = next(marks, None)
    model.train()
    sync(device)
    start = time.perf_counter()

    def record(budget):
        sync(device)
        progress.seconds += time.perf_counter() - start
        scores = evaluate(model, test_x, test_y, device, reference["eval_batch_size"])
        records.append({"method": method, "seed": seed, "budget": budget, "updates": progress.updates,
                        "gradient_examples": progress.work, "snapshot_refreshes": progress.refreshes,
                        "test_accuracy_pct": scores["accuracy_pct"], "test_loss": scores["loss"],
                        "training_seconds": progress.seconds})
        model.train()
        sync(device)
        return time.perf_counter()

    while progress.updates < stop_updates:
        update = progress.updates
        local, pool, wide = batches[update]
        if method == "ppi_wide":
            pool = wide
        refresh = uses_snapshot and (update - protocol.prefix_updates) % protocol.refresh_interval == 0
        cost = len(local) + (len(local) if uses_snapshot else len(pool))
        if refresh:
            cost += protocol.anchor_size
        while cap is not None and progress.work + cost > cap:
            start = record(cap)
            cap = next(marks, None)
        if cap is None:
            break

        actual = positions[local]
        x, y = to_x(images, actual, device), labels[local].to(device)
        teacher_labeled = teacher[actual].to(device)
        strength = ramp_strength(update, protocol.max_updates, ppi, rho)
        optimizer.zero_grad(set_to_none=True)
        if uses_snapshot:
            if refresh:
                if snapshot is None:
                    snapshot = copy.deepcopy(model)
                else:
                    snapshot.load_state_dict(model.state_dict())
                rng = np.random.default_rng(np.random.SeedSequence([seed, update, 29871]))
                sample = torch.from_numpy(rng.choice(len(images), protocol.anchor_size, replace=False))
                anchor = anchor_gradient(snapshot, images[sample], teacher[sample], temperature,
                                         reference["anchor_batch_size"], device)
                progress.refreshes += 1
            directions, loss_value = corrected_gradients(model, snapshot, x, y, teacher_labeled,
                                                         anchor, temperature, strength)
            for param, direction in zip(model.parameters(), directions):
                param.grad = direction
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            labeled_aux = auxiliary_loss(logits, teacher_labeled, temperature)
            pool_aux = auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature)
            (loss + strength * (pool_aux - labeled_aux)).backward()
            loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite student loss for {method}, seed {seed}, update {update}.")
        optimizer.step()
        progress.updates += 1
        progress.work += cost

    while cap is not None:
        start = record(cap)
        cap = next(marks, None)
    return records


def run_seed(seed, inputs, protocol, reference, device, out):
    seed_everything(seed)
    batches = minibatches(protocol, seed, len(inputs[2]), len(inputs[0]))
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    prefix_path = out / f"prefix_seed{seed}.pt"
    if not prefix_path.exists():
        prefix = Progress()
        prefix_budget = protocol.prefix_updates * 2 * protocol.batch
        prefix_row, = train_phase("ppi_only", prefix, model, optimizer, inputs, batches, protocol,
                                   seed, device, reference, (prefix_budget,), protocol.prefix_updates)
        save_checkpoint(prefix_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                      "progress": asdict(prefix), "metrics": prefix_row})

    records = []
    for method in METHODS:
        # Loading separately gives each route independent optimizer moment tensors.
        common = torch.load(prefix_path, map_location=device, weights_only=True)
        model.load_state_dict(common["model"])
        optimizer.load_state_dict(common["optimizer"])
        progress = Progress(**common["progress"])
        curve = train_phase(method, progress, model, optimizer, inputs, batches, protocol, seed,
                            device, reference, protocol.budgets, protocol.max_updates)
        final = curve[-1]
        print(f"seed {seed} {method}: {final['test_accuracy_pct']:.2f}%, "
              f"CE {final['test_loss']:.4f}, {final['gradient_examples']:,} gradients, "
              f"{final['updates']} updates, {final['training_seconds']:.1f}s", flush=True)
        records.extend([{**common["metrics"], "method": method}, *curve])
    return records


def write_results(out, records, budgets):
    final = [row for row in records if row["budget"] == budgets[-1]]
    summaries, comparisons = [], []
    for budget in budgets:
        groups = {method: {r["seed"]: r for r in records if r["method"] == method and r["budget"] == budget}
                  for method in METHODS}
        for method, group in groups.items():
            acc, sd, low, high = mean_ci([r["test_accuracy_pct"] for r in group.values()])
            summaries.append({"budget": budget, "method": method, "seeds": len(group),
                              "accuracy_mean_pct": acc, "accuracy_sd_pp": sd,
                              "accuracy_ci95_low_pct": low, "accuracy_ci95_high_pct": high,
                              "test_loss_mean": np.mean([r["test_loss"] for r in group.values()]),
                              "gradient_examples": next(iter(group.values()))["gradient_examples"],
                              "updates": next(iter(group.values()))["updates"],
                              "snapshot_refreshes": next(iter(group.values()))["snapshot_refreshes"],
                              "training_seconds_mean": np.mean([r["training_seconds"] for r in group.values()])})
        for method, comparator in PAIRS:
            a, b = groups[method], groups[comparator]
            seeds = sorted(a.keys() & b.keys())
            accuracy = [a[s]["test_accuracy_pct"] - b[s]["test_accuracy_pct"] for s in seeds]
            loss = [a[s]["test_loss"] - b[s]["test_loss"] for s in seeds]
            acc, _, acc_low, acc_high = mean_ci(accuracy)
            ce, _, ce_low, ce_high = mean_ci(loss)
            comparisons.append({"budget": budget, "method": method, "comparator": comparator,
                                "paired_seeds": len(seeds), "accuracy_gain_mean_pp": acc,
                                "accuracy_ci95_low_pp": acc_low, "accuracy_ci95_high_pp": acc_high,
                                "positive_accuracy_seeds": sum(x > 0 for x in accuracy),
                                "loss_change_mean": ce, "loss_ci95_low": ce_low, "loss_ci95_high": ce_high})
    write_csv(out / "final_metrics.csv", final)
    write_csv(out / "learning_curves.csv", records)
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "paired_comparisons.csv", comparisons)


def run(args):
    seeds = args.seeds or ([0] if args.smoke else [0, 1, 2, 3, 4])
    if args.threads < 1 or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Use positive threads and distinct nonnegative seeds.")
    out, ref = args.out.resolve(), args.reference_run.resolve()
    if out == ref or ref in out.parents:
        raise ValueError("Choose an output outside the reference directory.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    requested = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    device = torch.device(requested)
    args.scenario = "mcar"
    reference, cache_digest, *inputs = read_inputs(args)
    if args.smoke:
        protocol = Protocol(64, 96, 128, 4, 4, 12, (900, 1536))
    else:
        if (len(inputs[2]), reference["batch_size"], reference["keep_last_batch"], reference["epochs"]) != (3000, 256, False, 50):
            raise ValueError("This comparison uses the v1.2 MCAR reference with 3,000 labels, batch 256 and 50 epochs.")
        protocol = Protocol(256, 392, 1500, 11, 100, 550, (140800, 200000, 281600))
    config = {"version": "mnist-ppi-budget-1.0", "smoke": args.smoke, "scenario": "mcar",
              "optimizer": "adam", "adam_lr": reference["adam_lr"], "ppi_parameters": PPI_CONFIG["adam"],
              "reference_fingerprint": reference["fingerprint"], "teacher_logits_sha256": cache_digest,
              "dataset_sha256": reference["dataset_sha256"], "visible_labels": len(inputs[2]),
              "pool_images": len(inputs[0]), "seeds": seeds, "device": str(device), "threads": args.threads,
              "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
              **asdict(protocol), "budgets": list(protocol.budgets)}
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".run.lock"), timeout=0):
        guard = out / "run_config.json"
        if guard.exists() and json.loads(guard.read_text(encoding="utf-8")) != config:
            raise ValueError("This directory has results for a different configuration. Use a new --out.")
        save_json(guard, config)
        records = []
        for seed in seeds:
            seed_file = out / f"metrics_seed{seed}.json"
            if seed_file.exists():
                rows = json.loads(seed_file.read_text(encoding="utf-8"))
            else:
                rows = run_seed(seed, inputs, protocol, reference, device, out)
                save_json(seed_file, rows)
            records.extend(rows)
            write_results(out, records, protocol.budgets)
    print(f"Completed {len(seeds) * len(METHODS)} fits. Results: {out}", flush=True)

