"""MNIST protocol reproduction of PPI-SVRG, Section 6.2 / Appendix C.2.

Usage: python run_mnist_ppi_svrg.py --data-dir PATH_TO_MNIST
See README_zh.md for Windows commands and acknowledged missing paper details.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg.mnist_data import load_mnist
from ppi_svrg.models import StudentMLP, Teacher2C2D
from ppi_svrg.ppi_core import (PPI_CONFIG, anchor_gradient, auxiliary_loss, corrected_gradients,
                      make_optimizer, ramp_strength)
from ppi_svrg.svrg_core import SNAPSHOT_INTERVALS, labeled_anchor_gradient, labeled_svrg_direction

CODE_VERSION = "mnist-ppi-svrg-1.1"
PAPER_ACCURACY = {("adam", "baseline"): 92.70, ("adam", "ppi_svrg"): 95.64,
                  ("momentum", "baseline"): 92.12, ("momentum", "ppi_svrg"): 94.81}


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def epoch_batches(n: int, batch_size: int, seed: int, epoch: int, keep_last: bool):
    # A local generator prevents anchor computation or evaluation from changing batches.
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 9182])).permutation(n)
    stop = n if keep_last else n - n % batch_size
    for start in range(0, stop, batch_size):
        yield torch.from_numpy(order[start:min(start + batch_size, n)].copy())


def to_x(images, indices, device):
    return images[indices].to(device=device, dtype=torch.float32) / 255.0


@torch.no_grad()
def evaluate(model, images, labels, device, batch_size):
    model.eval()
    loss_sum, correct = 0.0, 0
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device=device, dtype=torch.float32) / 255.0
        y = labels[start:start + batch_size].to(device)
        logits = model(x)
        loss_sum += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(-1) == y).sum())
    if not math.isfinite(loss_sum):
        raise FloatingPointError("Non-finite evaluation loss. Check the configured learning rate.")
    return {"loss": loss_sum / len(images), "accuracy_pct": 100 * correct / len(images)}


@torch.no_grad()
def predict_logits(model, images, device, batch_size):
    model.eval()
    chunks = []
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device=device, dtype=torch.float32) / 255.0
        chunks.append(model(x).detach().cpu())
    return torch.cat(chunks)


def make_splits(total, teacher_n, main_n, label_n, split_seed, seeds, labeling_seed=0):
    if teacher_n + main_n > total or not 0 < label_n < main_n:
        raise ValueError("Invalid split sizes.")
    order = np.random.default_rng(split_seed).permutation(total)
    a, b = order[:teacher_n], order[teacher_n:teacher_n + main_n]
    visible = np.random.default_rng(np.random.SeedSequence([labeling_seed, 773]))\
        .choice(main_n, label_n, replace=False)
    labeled = {seed: visible.copy() for seed in seeds}
    # Selection is uniform and does not inspect any label values.
    return a, b, labeled


def teacher_phase(args, images_a, labels_a, images_b, test_x, test_y, out, device):
    seed_everything(args.teacher_seed)
    model = Teacher2C2D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.teacher_lr, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0, foreach=False)
    checkpoint_path = out / "teacher_checkpoint.pt"
    curves, finished, elapsed = [], 0, 0.0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        finished, curves, elapsed = checkpoint["epoch"], checkpoint["curves"], checkpoint["seconds"]
        print(f"Teacher checkpoint: epoch {finished}/{args.teacher_epochs}", flush=True)
    for epoch in range(finished, args.teacher_epochs):
        model.train()
        sync(device)
        start = time.perf_counter()
        loss_sum, seen = 0.0, 0
        for idx in epoch_batches(len(images_a), args.batch_size, args.teacher_seed, epoch,
                                 args.keep_last_batch):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(to_x(images_a, idx, device)), labels_a[idx].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Teacher loss is not finite; check --teacher-lr.")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(idx)
            seen += len(idx)
        sync(device)
        epoch_seconds = time.perf_counter() - start
        elapsed += epoch_seconds
        curves.append({"epoch": epoch + 1, "train_loss": loss_sum / seen,
                       "training_seconds": epoch_seconds})
        # This checkpoint is saved by epoch count, without consulting test accuracy.
        save_checkpoint(checkpoint_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                          "epoch": epoch + 1, "curves": curves, "seconds": elapsed})
        write_csv(out / "teacher_learning_curve.csv", curves)
        print(f"Teacher {epoch + 1:02d}/{args.teacher_epochs}: train CE={loss_sum / seen:.4f}; "
              f"{epoch_seconds:.1f}s", flush=True)
    metrics = evaluate(model, test_x, test_y, device, args.eval_batch_size)
    metrics.update({"training_seconds": elapsed, "paper_teacher_test_accuracy_pct": 99.16,
                    "teacher_training_labels": len(labels_a), "checkpoint_rule": "fixed final epoch"})
    save_json(out / "teacher_metrics.json", metrics)
    context = "; smoke runs are intentionally much smaller" if args.smoke else ""
    print(f"Frozen teacher: test accuracy={metrics['accuracy_pct']:.2f}% "
          f"(paper reports 99.16%{context}).", flush=True)
    cache = out / "teacher_logits_B.pt"
    if cache.exists():
        logits = torch.load(cache, map_location="cpu", weights_only=True)
        if logits.shape != (len(images_b), 10):
            raise ValueError("Teacher cache shape mismatch. Use a new --out directory.")
    else:
        logits = predict_logits(model, images_b, device, args.eval_batch_size)
        save_checkpoint(cache, logits)
    return logits


def student_run(args, name, method, seed, images_b, visible_indices, visible_y,
                teacher_logits, test_x, test_y, out, device, evaluation_name="test"):
    """Only visible_y is passed in; hidden B labels cannot enter student training."""
    seed_everything(seed)
    model = StudentMLP().to(device)
    lr = args.adam_lr if name == "adam" else args.momentum_lr
    optimizer = make_optimizer(model, name, lr)
    config = PPI_CONFIG[name]
    rho = 1 - len(visible_indices) / len(images_b)
    steps_per_epoch = (math.ceil(len(visible_indices) / args.batch_size) if args.keep_last_batch
                       else len(visible_indices) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    ckpt_path = out / f"student_{name}_{method}_seed{seed}.pt"
    finished, elapsed, curves = 0, 0.0, []
    snapshot_interval = SNAPSHOT_INTERVALS.get(method)
    snapshot = None
    anchor = None
    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        finished, curves, elapsed = checkpoint["epoch"], checkpoint["curves"], checkpoint["seconds"]
        if snapshot_interval is not None and finished % snapshot_interval:
            snapshot = copy.deepcopy(model)
            snapshot.load_state_dict(checkpoint["snapshot"])
            snapshot.eval()
            anchor = checkpoint["anchor"]
        print(f"Resume {name}/{method}/seed{seed}: {finished}/{args.epochs}", flush=True)
    visible_indices = torch.from_numpy(visible_indices.copy())
    if method in ("svrg", "svrg_2epoch"):
        visible_images = images_b[visible_indices]
    for epoch in range(finished, args.epochs):
        model.train()
        sync(device)
        start = time.perf_counter()
        if snapshot_interval is not None and epoch % snapshot_interval == 0:
            if snapshot is None:
                snapshot = copy.deepcopy(model)
            else:
                snapshot.load_state_dict(model.state_dict())
            snapshot.eval()
            if method == "ppi_svrg":
                anchor = anchor_gradient(snapshot, images_b, teacher_logits, config["temperature"],
                                         args.anchor_batch_size, device)
            else:
                anchor = labeled_anchor_gradient(snapshot, visible_images, visible_y,
                                                 args.anchor_batch_size, device)
        loss_sum, seen = 0.0, 0
        if method in ("ppi_only", "soft_distill"):
            pool_rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 5127]))
            pool_batches = pool_rng.integers(len(images_b), size=(steps_per_epoch, args.batch_size))
        for step, local in enumerate(epoch_batches(len(visible_indices), args.batch_size,
                                                    seed, epoch, args.keep_last_batch)):
            actual = visible_indices[local]
            x, y = to_x(images_b, actual, device), visible_y[local].to(device)
            optimizer.zero_grad(set_to_none=True)
            if method in ("ppi_only", "soft_distill"):
                # The same rectified objective at current parameters, using an
                # independent uniform sample from the entire B pool each step.
                pool = torch.from_numpy(pool_batches[step, :len(local)])
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                strength = ramp_strength(epoch * steps_per_epoch + step, total_steps, config, rho)
                temperature = config["temperature"]
                labeled_aux = (auxiliary_loss(logits, teacher_logits[actual].to(device), temperature)
                               if method == "ppi_only" else None)
                pool_aux = auxiliary_loss(model(to_x(images_b, pool, device)),
                                          teacher_logits[pool].to(device), temperature)
                if labeled_aux is not None:
                    pool_aux = pool_aux - labeled_aux
                (loss + strength * pool_aux).backward()
                loss_value = float(loss.detach())
            elif snapshot is None:
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                loss_value = float(loss.detach())
            else:
                if method == "ppi_svrg":
                    strength = ramp_strength(epoch * steps_per_epoch + step, total_steps, config, rho)
                    directions, loss_value = corrected_gradients(
                        model, snapshot, x, y, teacher_logits[actual].to(device), anchor,
                        config["temperature"], strength)
                else:
                    directions, loss_value = labeled_svrg_direction(model, snapshot, x, y, anchor)
                for param, direction in zip(model.parameters(), directions):
                    param.grad = direction
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Student loss is not finite: {name}/{method}/seed{seed}")
            optimizer.step()
            loss_sum += loss_value * len(local)
            seen += len(local)
        sync(device)
        epoch_seconds = time.perf_counter() - start
        elapsed += epoch_seconds
        # Score the fixed-epoch trajectory; these scores never select checkpoints or hyperparameters.
        scores = evaluate(model, test_x, test_y, device, args.eval_batch_size)
        row = {"optimizer": name, "method": method, "seed": seed, "epoch": epoch + 1,
               "updates": (epoch + 1) * steps_per_epoch, "train_loss": loss_sum / seen,
               f"{evaluation_name}_loss": scores["loss"],
               f"{evaluation_name}_accuracy_pct": scores["accuracy_pct"],
               "epoch_training_seconds": epoch_seconds, "cumulative_training_seconds": elapsed}
        curves.append(row)
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "epoch": epoch + 1, "seconds": elapsed, "curves": curves}
        if snapshot_interval is not None and (epoch + 1) % snapshot_interval:
            checkpoint.update(snapshot=snapshot.state_dict(), anchor=anchor)
        save_checkpoint(ckpt_path, checkpoint)
        write_csv(out / f"curve_{name}_{method}_seed{seed}.csv", curves)
        if epoch == 0 or (epoch + 1) % args.log_every == 0 or epoch + 1 == args.epochs:
            print(f"{name:8s} {method:8s} seed={seed} epoch={epoch + 1:02d}/{args.epochs}: "
                  f"{evaluation_name} acc={scores['accuracy_pct']:.2f}%; CE={scores['loss']:.4f}; "
                  f"train {epoch_seconds:.1f}s", flush=True)
    last = curves[-1]
    return {"optimizer": name, "method": method, "seed": seed,
            f"{evaluation_name}_accuracy_pct": last[f"{evaluation_name}_accuracy_pct"],
            f"{evaluation_name}_loss": last[f"{evaluation_name}_loss"],
            "training_seconds": elapsed, "updates": last["updates"],
            "final_epoch": args.epochs}, curves


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, None, None, None
    sd = float(values.std(ddof=1))
    # Exact common 95% Student-t critical values; arbitrary larger n uses scipy
    # only if installed, otherwise reports SD without an approximate CI.
    critical = {1: 12.706204736, 2: 4.30265273, 3: 3.182446305,
                4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
                7: 2.364624252, 8: 2.306004135, 9: 2.262157163,
                10: 2.228138852, 19: 2.093024054, 29: 2.045229642}.get(n - 1)
    if critical is None:
        try:
            from scipy.stats import t
            critical = float(t.ppf(0.975, n - 1))
        except ImportError:
            return mean, sd, None, None
    margin = critical * sd / math.sqrt(n)
    return mean, sd, mean - margin, mean + margin


def summarize(rows, out, smoke):
    write_csv(out / "final_metrics.csv", rows)
    summary, paired = [], []
    for name, method in sorted({(r["optimizer"], r["method"]) for r in rows}):
        group = [r for r in rows if r["optimizer"] == name and r["method"] == method]
        mean, sd, low, high = mean_ci([r["test_accuracy_pct"] for r in group])
        paper = PAPER_ACCURACY[(name, method)]
        summary.append({"optimizer": name, "method": method, "successful_seeds": len(group),
                        "test_accuracy_mean_pct": mean, "test_accuracy_sd_pp": sd,
                        "ci95_low_pct": low, "ci95_high_pct": high,
                        "test_loss_mean": float(np.mean([r["test_loss"] for r in group])),
                        "training_seconds_mean": float(np.mean([r["training_seconds"] for r in group])),
                        "paper_accuracy_pct": paper,
                        "difference_from_paper_pp": None if smoke else mean - paper,
                        "run_type": "smoke_not_paper_result" if smoke else "full_protocol"})
    for name in sorted({r["optimizer"] for r in rows}):
        base = {r["seed"]: r for r in rows if r["optimizer"] == name and r["method"] == "baseline"}
        ppi = {r["seed"]: r for r in rows if r["optimizer"] == name and r["method"] == "ppi_svrg"}
        seeds = sorted(base.keys() & ppi.keys())
        if not seeds:
            continue
        differences = [ppi[s]["test_accuracy_pct"] - base[s]["test_accuracy_pct"] for s in seeds]
        mean, sd, low, high = mean_ci(differences)
        paired.append({"optimizer": name, "paired_seeds": len(seeds),
                       "ppi_minus_baseline_accuracy_pp": mean, "sd_pp": sd,
                       "ci95_low_pp": low, "ci95_high_pp": high,
                       "positive_gain_seeds": sum(d > 0 for d in differences),
                       "paper_gain_pp": PAPER_ACCURACY[(name, "ppi_svrg")] - PAPER_ACCURACY[(name, "baseline")],
                       "run_type": "smoke_not_paper_result" if smoke else "full_protocol"})
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_comparisons.csv", paired)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Local MNIST folder or mnist.npz; subfolders are searched.")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--check-data", action="store_true", help="Print data sizes/format and exit without training.")
    p.add_argument("--smoke", action="store_true", help="Small real-data wiring check; NOT the paper protocol.")
    p.add_argument("--stage", choices=["teacher", "all"], default="all")
    p.add_argument("--optimizers", nargs="+", choices=["adam", "momentum"], default=["adam", "momentum"])
    p.add_argument("--methods", nargs="+", choices=["baseline", "ppi_svrg"], default=["baseline", "ppi_svrg"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--teacher-epochs", type=int, default=20, help="Assumed default: not specified in paper.")
    p.add_argument("--adam-lr", type=float, default=3e-4, help="Training-only validation default; not specified in paper.")
    p.add_argument("--momentum-lr", type=float, default=1e-2, help="Training-only validation default; not specified in paper.")
    p.add_argument("--teacher-lr", type=float, default=1e-3, help="Assumed default: not specified in paper.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--anchor-batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--keep-last-batch", action="store_true", help="Default drops the shuffled training remainder, like DeepOBS.")
    p.add_argument("--split-seed", type=int, default=2026, help="Fixed A/B split, shared by every student seed.")
    p.add_argument("--labeling-seed", type=int, default=0, help="Fixed 3K visible-label pool, shared by all student seeds.")
    p.add_argument("--teacher-seed", type=int, default=31415)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--log-every", type=int, default=5)
    args = p.parse_args(argv)
    if args.smoke:
        args.epochs, args.teacher_epochs, args.seeds = 2, 2, [0]
    if args.out is None:
        args.out = Path("results") / ("mnist_smoke" if args.smoke else "mnist_paper")
    for key in ("epochs", "teacher_epochs", "batch_size", "anchor_batch_size", "eval_batch_size", "threads", "log_every"):
        if getattr(args, key) < 1:
            p.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("adam_lr", "momentum_lr", "teacher_lr"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            p.error(f"--{key.replace('_', '-')} must be finite and positive")
    if len(args.seeds) != len(set(args.seeds)) or any(s < 0 for s in args.seeds):
        p.error("Seeds must be distinct nonnegative integers.")
    if args.split_seed < 0 or args.teacher_seed < 0 or args.labeling_seed < 0:
        p.error("Split and teacher seeds must be nonnegative integers.")
    return args


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.device == "auto":
        selected = ("cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        selected = args.device
    device = torch.device(selected)
    if selected == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Install a matching CUDA PyTorch or use --device cpu.")
    print("Loading local MNIST ...", flush=True)
    x_train, y_train, x_test, y_test, data_info = load_mnist(args.data_dir)
    print(f"Format={data_info['format']}; train={len(x_train):,}; test={len(x_test):,}; device={device}", flush=True)
    if args.check_data:
        print(json.dumps(data_info, ensure_ascii=False, indent=2))
        return
    if not args.smoke and (len(x_train) != 60000 or len(x_test) != 10000):
        raise ValueError("Paper protocol requires the official 60,000 train / 10,000 test MNIST. "
                         "Kaggle Digit Recognizer 42,000 / 28,000 is a different split.")
    if args.smoke:
        teacher_n = min(3000, len(x_train) // 2)
        main_n = min(3000, len(x_train) - teacher_n)
        label_n = min(300, max(1, main_n // 10))
        x_test, y_test = x_test[:2000], y_test[:2000]
    else:
        teacher_n, main_n, label_n = 30000, 30000, 3000
    if (not args.keep_last_batch and label_n < args.batch_size) or teacher_n < args.batch_size:
        raise ValueError("The training subset is smaller than --batch-size. Use a smaller batch for smoke data.")
    a, b, labeled = make_splits(len(x_train), teacher_n, main_n, label_n, args.split_seed, args.seeds,
                               labeling_seed=args.labeling_seed)
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = {"code_version": CODE_VERSION, "dataset_sha256": data_info["array_sha256"],
              "smoke": args.smoke, "teacher_n": teacher_n, "main_n": main_n, "label_n": label_n,
              "epochs": args.epochs, "teacher_epochs": args.teacher_epochs,
              "adam_lr": args.adam_lr, "momentum_lr": args.momentum_lr, "teacher_lr": args.teacher_lr,
              "batch_size": args.batch_size, "keep_last_batch": args.keep_last_batch,
              "anchor_batch_size": args.anchor_batch_size, "eval_batch_size": args.eval_batch_size,
              "split_seed": args.split_seed, "labeling_seed": args.labeling_seed,
              "teacher_seed": args.teacher_seed,
              "ppi_config": PPI_CONFIG, "student_adam_betas": [0.9, 0.98],
              "student_momentum": 0.92, "teacher_optimizer": "Adam(0.9,0.999)", "adam_epsilon": 1e-8,
              "init": "PyTorch truncated normal at +/-2 SD; teacher SD .05 / bias .05; student SD .03 / bias 0",
              "preprocess": "byte / 255; no augmentation", "progress": "zero-based optimizer step / total steps",
              "checkpoint_selection": "fixed final epoch; test metrics do not select checkpoints",
              "missing_paper_details": ["learning rates", "teacher optimizer and epochs", "random seed values",
                                        "precise sample split construction", "validation split construction",
                                        "epsilon", "framework and RNG implementation"],
              "python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__),
              "device": str(device), "threads": args.threads}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    guard = out / "run_config.json"
    if guard.exists():
        previous = json.loads(guard.read_text(encoding="utf-8"))
        if previous["fingerprint"] != fingerprint:
            raise ValueError("This output folder contains a different configuration or software/device version. "
                             "Use a new --out folder; existing results were preserved.")
    save_json(guard, {**config, "fingerprint": fingerprint})
    save_json(out / "data_info.json", data_info)
    # Add new seeds/methods without rewriting old results or retraining the teacher.
    manifest = {"A_train_indices": a, "B_train_indices": b}
    manifest_path = out / "split_manifest.npz"
    if manifest_path.exists():
        with np.load(manifest_path, allow_pickle=False) as previous:
            manifest.update({k: previous[k] for k in previous.files})
    manifest.update({f"seed_{seed}_visible_positions_in_B": idx for seed, idx in labeled.items()})
    np.savez_compressed(manifest_path, **manifest)
    a_x, a_y = torch.from_numpy(x_train[a, None]), torch.from_numpy(y_train[a])
    b_x = torch.from_numpy(x_train[b, None])
    test_x, test_y = torch.from_numpy(x_test[:, None]), torch.from_numpy(y_test)
    teacher_logits = teacher_phase(args, a_x, a_y, b_x, test_x, test_y, out, device)
    del a_x, a_y
    if args.stage == "teacher":
        print(f"Teacher and predictions ready: {out}", flush=True)
        return
    save_json(out / "last_invocation.json", {"seeds": args.seeds, "optimizers": args.optimizers,
                                             "methods": args.methods, "arguments": sys.argv[1:]})
    records = []
    metrics_path = out / "final_metrics.csv"
    if metrics_path.exists():
        with metrics_path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                records.append({"optimizer": row["optimizer"], "method": row["method"], "seed": int(row["seed"]),
                                "test_accuracy_pct": float(row["test_accuracy_pct"]), "test_loss": float(row["test_loss"]),
                                "training_seconds": float(row["training_seconds"]), "updates": int(row["updates"]),
                                "final_epoch": int(row["final_epoch"])})
    for seed in args.seeds:
        visible_y = torch.from_numpy(y_train[b[labeled[seed]]].copy())
        for name in args.optimizers:
            for method in args.methods:
                row, curves = student_run(args, name, method, seed, b_x, labeled[seed], visible_y,
                                           teacher_logits, test_x, test_y, out, device)
                records = [r for r in records if (r["optimizer"], r["method"], r["seed"]) != (name, method, seed)]
                records.append(row)
                summarize(records, out, args.smoke)
    # Include curves from earlier invocations, including seeds not requested this time.
    curve_rows = []
    for path in sorted(out.glob("curve_*_seed*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            curve_rows.extend(csv.DictReader(stream))
    write_csv(out / "learning_curves.csv", curve_rows)
    summary = summarize(records, out, args.smoke)
    print("\nFinal-epoch results" + (" -- SMOKE CHECK ONLY" if args.smoke else ""), flush=True)
    for row in summary:
        print(f"{row['optimizer']:8s} {row['method']:8s}: {row['test_accuracy_mean_pct']:.2f}% "
              f"over {row['successful_seeds']} seed(s)", flush=True)
    print(f"Results saved to {out}", flush=True)

