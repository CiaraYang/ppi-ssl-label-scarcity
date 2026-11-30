"""Add-on experiment: MNAR correction + PPI-SVRG on the existing MNIST setup.

Place this file and mnar_core.py next to the previous run_mnist_ppi_svrg.py.
The completed teacher/cache is read from --reference-run; all students start
from the same fresh initialization within a seed. Existing results are read-only.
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
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

try:
    from ppi_svrg.mnist_data import load_mnist
    from ppi_svrg.models import StudentMLP, Teacher2C2D
    from ppi_svrg.ppi_core import PPI_CONFIG, anchor_gradient, make_optimizer, ramp_strength
    from ppi_svrg.run_mnist_ppi_svrg import (epoch_batches, mean_ci, save_checkpoint, save_json,
                                  seed_everything, sync, write_csv)
except ModuleNotFoundError as error:
    raise SystemExit("Copy the two new .py files into your original mnist_ppi_svrg code folder, "
                     "next to run_mnist_ppi_svrg.py, mnist_data.py, models.py, and ppi_core.py.") from error

from ppi_svrg.mnar_core import (METHODS, SCENARIOS, combined_direction, confusion_metrics,
                       last_layer_moments, reference_prior, selection_weights,
                       simulate_labels, weighted_supervised_loss)

VERSION = "mnist-mnar-ppi-1.0"


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, images, labels, device, batch_size):
    model.eval()
    cm = np.zeros((10, 10), dtype=np.int64)
    loss = 0.0
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device=device, dtype=torch.float32) / 255.0
        y = labels[start:start + batch_size].to(device)
        logits = model(x)
        loss += float(F.cross_entropy(logits, y, reduction="sum"))
        counts = torch.bincount(10 * y + logits.argmax(-1), minlength=100)
        cm += counts.cpu().numpy().reshape(10, 10)
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite test loss; this candidate is marked failed, never replaced by its peak score.")
    metrics, by_class = confusion_metrics(cm)
    metrics["loss"] = loss / len(images)
    return metrics, by_class, cm


def train_one(args, scenario, source, method, seed, images_b, visible_positions,
              visible_y, teacher_logits, weights, test_x, test_y, folder, device):
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, args.optimizer, args.lr)
    has_cv = method in ("ppi_svrg", "ipw_ppi", "ipw_ppi_tuned")
    snapshot = copy.deepcopy(model) if has_cv else None
    tuned = method == "ipw_ppi_tuned"
    ppi = PPI_CONFIG[args.optimizer]
    positions = torch.from_numpy(visible_positions.copy())
    labels = torch.from_numpy(visible_y.copy())
    weight_tensor = torch.from_numpy(weights.copy())
    visible_x, visible_teacher = images_b[positions], teacher_logits[positions]
    n = len(labels)
    steps = math.ceil(n / args.batch_size) if args.keep_last_batch else n // args.batch_size
    if steps == 0:
        raise ValueError("Revealed labels are fewer than the minibatch size. Use --keep-last-batch or a smaller --batch-size.")
    total_steps, rho = args.epochs * steps, 1 - n / len(images_b)
    finished, elapsed, diagnostic_seconds, curves, diagnostics = 0, 0.0, 0.0, [], []
    checkpoint_path = folder / "checkpoint.pt"
    if checkpoint_path.exists():
        ck = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        finished, elapsed = ck["epoch"], ck["training_seconds"]
        curves, diagnostics = ck["curves"], ck["diagnostics"]
        diagnostic_seconds = ck["diagnostic_seconds"]
        print(f"Resume {scenario}/{source}/{method}/seed{seed}: {finished}/{args.epochs}", flush=True)
    for epoch in range(finished, args.epochs):
        model.train()
        sync(device)
        start = time.perf_counter()
        anchor, moments = None, None
        if has_cv:
            snapshot.load_state_dict(model.state_dict())
            snapshot.eval()
            anchor = anchor_gradient(snapshot, images_b, teacher_logits, ppi["temperature"],
                                     args.anchor_batch_size, device)
        # A fitted coefficient is an algorithm cost. Optional fixed-method head
        # diagnostics are reported separately from optimization time.
        needs_probe = epoch == 0 or (epoch + 1) % args.diagnostics_every == 0 or epoch + 1 == args.epochs
        probe_seconds = 0.0
        if tuned or needs_probe:
            probe_model = snapshot if snapshot is not None else model
            sync(device)
            probe_start = time.perf_counter()
            moments = last_layer_moments(probe_model, visible_x, labels, visible_teacher, weight_tensor,
                                         ppi["temperature"], args.eval_batch_size, device,
                                         ridge=args.tuning_ridge)
            sync(device)
            probe_seconds = time.perf_counter() - probe_start
            if not tuned:
                diagnostic_seconds += probe_seconds
        model.train()
        loss_sum, seen, beta = 0.0, 0, 0.0
        for step, local in enumerate(epoch_batches(n, args.batch_size, seed, epoch, args.keep_last_batch)):
            actual = positions[local]
            x = images_b[actual].to(device=device, dtype=torch.float32) / 255.0
            y, w = labels[local].to(device), weight_tensor[local].to(device)
            optimizer.zero_grad(set_to_none=True)
            if not has_cv:
                loss = weighted_supervised_loss(model(x), y, w)
                loss.backward()
                loss_value = float(loss.detach())
            else:
                current_step = epoch * steps + step
                if tuned:
                    progress = current_step / max(1, total_steps)
                    beta = moments["tuned_total_beta"] * min(1, progress / ppi["ramp_u"])
                else:
                    beta = ramp_strength(current_step, total_steps, ppi, rho)
                gradients, loss_value = combined_direction(
                    model, snapshot, x, y, teacher_logits[actual].to(device), w,
                    anchor, ppi["temperature"], beta)
                for param, grad in zip(model.parameters(), gradients):
                    param.grad = grad
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite training loss: {scenario}/{source}/{method}")
            optimizer.step()
            loss_sum += loss_value * len(local)
            seen += len(local)
        sync(device)
        seconds = time.perf_counter() - start - (probe_seconds if not tuned else 0)
        elapsed += seconds
        scores, _, _ = evaluate(model, test_x, test_y, device, args.eval_batch_size)
        row = {"scenario": scenario, "weight_source": source, "method": method, "seed": seed,
               "epoch": epoch + 1, "updates": (epoch + 1) * steps,
               "labeled_count": n, "weighted_train_loss": loss_sum / seen,
               "test_accuracy_pct": scores["accuracy_pct"], "test_loss": scores["loss"],
               "test_macro_f1": scores["macro_f1"],
               "test_low_group_recall_pct": scores["low_group_recall_pct"],
               "effective_beta_end_epoch": beta, "epoch_training_seconds": seconds,
               "cumulative_training_seconds": elapsed}
        curves.append(row)
        if moments is not None:
            vg, vh, cov = (moments[k] for k in ("head_var_supervised", "head_var_control", "head_covariance"))
            ratio = (vg + beta**2 * vh - 2 * beta * cov) / max(1e-14, vg)
            diagnostics.append({"scenario": scenario, "weight_source": source, "method": method,
                                "seed": seed, "epoch": epoch + 1, **moments,
                                "effective_beta_end_epoch": beta,
                                "head_conditional_variance_ratio": ratio,
                                "used_for_coefficient_tuning": tuned})
        save_checkpoint(checkpoint_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                          "epoch": epoch + 1, "training_seconds": elapsed,
                                          "diagnostic_seconds": diagnostic_seconds,
                                          "curves": curves, "diagnostics": diagnostics})
        write_csv(folder / "curve.csv", curves)
        write_csv(folder / "gradient_diagnostics.csv", diagnostics)
        if epoch == 0 or (epoch + 1) % args.log_every == 0 or epoch + 1 == args.epochs:
            print(f"{scenario:12s} {source:9s} {method:13s} seed={seed} "
                  f"epoch={epoch + 1}/{args.epochs}: acc={scores['accuracy_pct']:.2f}% "
                  f"macroF1={scores['macro_f1']:.4f} low-recall={scores['low_group_recall_pct']:.2f}% "
                  f"beta={beta:.3f}", flush=True)
    scores, class_rows, cm = evaluate(model, test_x, test_y, device, args.eval_batch_size)
    record = {"scenario": scenario, "weight_source": source, "method": method, "seed": seed,
              "status": "completed", "labeled_count": n, "test_accuracy_pct": scores["accuracy_pct"],
              "test_loss": scores["loss"], "test_macro_f1": scores["macro_f1"],
              "test_balanced_accuracy_pct": scores["balanced_accuracy_pct"],
              "test_low_group_recall_pct": scores["low_group_recall_pct"],
              "test_high_group_recall_pct": scores["high_group_recall_pct"],
              "training_seconds": elapsed, "diagnostic_seconds": diagnostic_seconds,
              "final_epoch": args.epochs, "updates": steps * args.epochs, "failure": ""}
    save_json(folder / "final.json", record)
    write_csv(folder / "per_class.csv", class_rows)
    np.savetxt(folder / "confusion.csv", cm, fmt="%d", delimiter=",")
    return record


def summaries(records, out, smoke):
    completed = [r for r in records if r["status"] == "completed"]
    summary, pairs = [], []
    for case, source, method in sorted({(r["scenario"], r["weight_source"], r["method"]) for r in completed}):
        rows = [r for r in completed if (r["scenario"], r["weight_source"], r["method"]) == (case, source, method)]
        mean, sd, low, high = mean_ci([r["test_accuracy_pct"] for r in rows])
        summary.append({"scenario": case, "weight_source": source, "method": method,
                        "successful_seeds": len(rows), "accuracy_mean_pct": mean,
                        "accuracy_sd_pp": sd, "ci95_low_pct": low, "ci95_high_pct": high,
                        "macro_f1_mean": float(np.mean([r["test_macro_f1"] for r in rows])),
                        "low_group_recall_mean_pct": float(np.mean([r["test_low_group_recall_pct"] for r in rows])),
                        "test_loss_mean": float(np.mean([r["test_loss"] for r in rows])),
                        "training_seconds_mean": float(np.mean([r["training_seconds"] for r in rows])),
                        "run_type": "smoke_only" if smoke else "MNIST_extension_fixed_final_epoch"})
    lookup = {(r["scenario"], r["weight_source"], r["method"], r["seed"]): r for r in completed}
    for case in sorted({r["scenario"] for r in completed}):
        for source in sorted({r["weight_source"] for r in completed if r["weight_source"] != "none"}):
            for target, target_source in (("ppi_svrg", "none"), ("ipw", source),
                                           ("supervised", "none")):
                for combined in ("ipw_ppi", "ipw_ppi_tuned"):
                    differences, low_differences = [], []
                    for seed in sorted({r["seed"] for r in completed}):
                        a = lookup.get((case, source, combined, seed))
                        b = lookup.get((case, target_source, target, seed))
                        if a and b:
                            differences.append(a["test_accuracy_pct"] - b["test_accuracy_pct"])
                            low_differences.append(a["test_low_group_recall_pct"] - b["test_low_group_recall_pct"])
                    if differences:
                        mean, sd, low, high = mean_ci(differences)
                        pairs.append({"scenario": case, "weight_source": source, "combined_method": combined,
                                      "comparison_method": target, "paired_seeds": len(differences),
                                      "accuracy_gain_pp": mean, "gain_sd_pp": sd,
                                      "ci95_low_pp": low, "ci95_high_pp": high,
                                      "positive_gain_seeds": sum(v > 0 for v in differences),
                                      "low_group_recall_gain_pp": float(np.mean(low_differences))})
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_comparisons.csv", pairs)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--reference-run", type=Path, required=True, help="Completed original results/mnist_paper directory.")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=["mcar", "mnar_mild", "mnar_severe"])
    p.add_argument("--weight-sources", nargs="+", choices=["oracle", "reference", "oracle_shrunk", "reference_shrunk"], default=["oracle"])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:4]))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--mask-seed", type=int, default=0)
    p.add_argument("--label-budget", type=int, default=None, help="Expected under Bernoulli MNAR; exact under MCAR.")
    p.add_argument("--optimizer", choices=["adam", "momentum"], default="adam")
    p.add_argument("--lr", type=float, default=None, help="Default uses the original frozen optimizer learning rate.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--anchor-batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--keep-last-batch", action="store_true")
    p.add_argument("--diagnostics-every", type=int, default=10)
    p.add_argument("--tuning-ridge", type=float, default=0.05)
    p.add_argument("--ess-floor-fraction", type=float, default=0.8,
                   help="For *_shrunk weights only: label-pool ESS floor; deliberately biased stabilization.")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--smoke", action="store_true", help="Small data/2-epoch check, never a research result.")
    args = p.parse_args(argv)
    for key in ("seeds", "methods", "weight_sources", "scenarios"):
        values = getattr(args, key)
        if len(values) != len(set(values)):
            p.error(f"--{key.replace('_', '-')} contains duplicates")
    if args.mask_seed < 0 or any(s < 0 for s in args.seeds):
        p.error("Seeds must be nonnegative")
    if any(s.startswith("reference") for s in args.weight_sources) and "mar_confidence" in args.scenarios:
        p.error("Reference prior correction assumes class-only MNAR; run MAR(X) separately with --weight-sources oracle")
    if args.tuning_ridge < 0 or not math.isfinite(args.tuning_ridge):
        p.error("--tuning-ridge must be finite and nonnegative")
    if not 0 < args.ess_floor_fraction <= 1:
        p.error("--ess-floor-fraction must be in (0,1]")
    return args


def run(args):
    reference = args.reference_run.expanduser().resolve()
    expected = ["run_config.json", "split_manifest.npz", "teacher_checkpoint.pt", "teacher_logits_B.pt"]
    if not all((reference / name).exists() for name in expected):
        raise FileNotFoundError("--reference-run must contain: " + ", ".join(expected))
    ref = json.loads((reference / "run_config.json").read_text(encoding="utf-8-sig"))
    if ref.get("smoke") or not ref.get("code_version", "").startswith("mnist-ppi-svrg-"):
        raise ValueError("Use a completed full MNIST reproduction directory, not an aircraft or smoke run.")
    if ref["ppi_config"] != PPI_CONFIG:
        raise ValueError("The imported PPI settings do not match the reference run")
    args.epochs = args.epochs if args.epochs is not None else int(ref["epochs"])
    args.batch_size = args.batch_size if args.batch_size is not None else int(ref["batch_size"])
    args.lr = args.lr if args.lr is not None else float(ref[args.optimizer + "_lr"])
    args.label_budget = args.label_budget if args.label_budget is not None else int(ref["label_n"])
    if args.smoke:
        args.epochs, args.label_budget, args.seeds = 2, 600, [0]
    for key in ("epochs", "batch_size", "anchor_batch_size", "eval_batch_size", "threads", "log_every", "diagnostics_every"):
        if getattr(args, key) < 1:
            raise ValueError(f"{key} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    selected = args.device
    if selected == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected)
    x, y, xt, yt, data_info = load_mnist(args.data_dir)
    if data_info["array_sha256"] != ref["dataset_sha256"]:
        raise ValueError("Data array hash differs from the reference run. Use the exact same MNIST dataset.")
    with np.load(reference / "split_manifest.npz", allow_pickle=False) as split:
        a, b = split["A_train_indices"], split["B_train_indices"]
        labels_key = "seed_0_visible_positions_in_B"
        original_visible = split[labels_key].copy() if labels_key in split else None
    if len(a) != ref["teacher_n"] or len(b) != ref["main_n"] or len(np.intersect1d(a, b)):
        raise ValueError("Reference A/B split is invalid")
    teacher = torch.load(reference / "teacher_logits_B.pt", map_location="cpu", weights_only=True)
    checkpoint = torch.load(reference / "teacher_checkpoint.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != ref["teacher_epochs"] or teacher.shape != (len(b), 10):
        raise ValueError("Finish the original teacher and prediction cache before running the extension")
    # Verify that the cached predictions actually correspond to this teacher/split.
    teacher_model = Teacher2C2D().to(device)
    teacher_model.load_state_dict(checkpoint["model"])
    teacher_model.eval()
    probe = np.linspace(0, len(b) - 1, 32, dtype=int)
    with torch.no_grad():
        predicted = teacher_model(torch.from_numpy(x[b[probe], None]).to(device=device, dtype=torch.float32) / 255)
    torch.testing.assert_close(predicted.cpu(), teacher[probe], atol=1e-3, rtol=1e-4,
                               msg="Teacher prediction cache does not match the supplied checkpoint and images")
    del checkpoint, teacher_model
    prior_a = reference_prior(y[a])
    if args.smoke:
        b, teacher, original_visible = b[:6000], teacher[:6000], None
        xt, yt = xt[:2000], yt[:2000]
    images_b, test_x, test_y = torch.from_numpy(x[b, None]), torch.from_numpy(xt[:, None]), torch.from_numpy(yt)
    out = (args.out or Path("results/mnist_mnar_smoke" if args.smoke else "results/mnist_mnar_combine")).resolve()
    if out == reference or reference in out.parents:
        raise ValueError("Choose an extension output outside the reference results directory; original results stay read-only")
    out.mkdir(parents=True, exist_ok=True)
    config = {"version": VERSION, "dataset_sha256": data_info["array_sha256"],
              "reference_fingerprint": ref["fingerprint"],
              "reference_teacher_sha256": file_sha(reference / "teacher_checkpoint.pt"),
              "reference_logits_sha256": file_sha(reference / "teacher_logits_B.pt"),
              "reference_split_sha256": file_sha(reference / "split_manifest.npz"),
              "teacher_n": len(a), "main_n": len(b), "label_budget_expected": args.label_budget,
              "mask_seed": args.mask_seed, "optimizer": args.optimizer, "lr": args.lr,
              "epochs": args.epochs, "batch_size": args.batch_size,
              "keep_last_batch": args.keep_last_batch, "anchor_batch_size": args.anchor_batch_size,
              "eval_batch_size": args.eval_batch_size, "tuning_ridge": args.tuning_ridge,
              "ess_floor_fraction": args.ess_floor_fraction,
              "diagnostics_every": args.diagnostics_every, "ppi_config": PPI_CONFIG,
              "reference_prior_A": prior_a.tolist(), "underlabeled_digits": [0, 1, 2, 3, 4],
              "student_init": "fresh for every method; identical within each seed",
              "mask_policy": "fixed across optimization seeds; change mask-seed in a new output for sampling variation",
              "selection": "fixed final epoch; no test-based tuning or best-epoch selection",
              "smoke": args.smoke, "device": str(device), "threads": args.threads,
              "python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__)}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    guard = out / "run_config.json"
    if guard.exists() and json.loads(guard.read_text())["fingerprint"] != fingerprint:
        raise ValueError("This output folder has different settings or source data. Choose a new --out; old results preserved")
    save_json(guard, {**config, "fingerprint": fingerprint})
    save_json(out / "last_invocation.json", {"arguments": sys.argv[1:], "seeds": args.seeds,
                                             "scenarios": args.scenarios, "methods": args.methods,
                                             "weight_sources": args.weight_sources})
    print(f"Reusing frozen teacher; main pool={len(b):,}; optimizer={args.optimizer}; lr={args.lr}; "
          f"epochs={args.epochs}; device={device}", flush=True)
    for scenario in args.scenarios:
        visible, pi_l, mask_info = simulate_labels(y[b], teacher, args.label_budget, scenario,
                                                  args.mask_seed, original_visible)
        scenario_folder = out / scenario
        scenario_folder.mkdir(exist_ok=True)
        save_json(scenario_folder / "mask_diagnostics.json", mask_info)
        np.savez_compressed(scenario_folder / "mask.npz", visible_positions_B=visible,
                            oracle_pi_visible=pi_l, A_train_indices=a, B_train_indices=b)
        visible_y = y[b[visible]].copy()
        print(f"{scenario}: labels={len(visible)} (expected {mask_info['expected_labels']:.0f}); "
              f"visible digit counts={mask_info['visible_class_counts']}", flush=True)
        sources = {"none": (np.ones(len(visible), dtype=np.float32), {})}
        for source in args.weight_sources:
            sources[source] = selection_weights(visible_y, pi_l, len(b), source, prior_a, scenario,
                                                ess_floor_fraction=args.ess_floor_fraction)
        save_json(scenario_folder / "weight_diagnostics.json", {s: value[1] for s, value in sources.items()})
        for seed in args.seeds:
            for method in args.methods:
                relevant_sources = ["none"] if method in ("supervised", "ppi_svrg") else args.weight_sources
                for source in relevant_sources:
                    folder = scenario_folder / f"{method}_{source}_seed{seed}"
                    folder.mkdir(exist_ok=True)
                    try:
                        train_one(args, scenario, source, method, seed, images_b, visible, visible_y,
                                  teacher, sources[source][0], test_x, test_y, folder, device)
                    except FloatingPointError as error:
                        failure = {"scenario": scenario, "weight_source": source, "method": method,
                                   "seed": seed, "status": "diverged", "labeled_count": len(visible),
                                   "test_accuracy_pct": None, "test_loss": None, "test_macro_f1": None,
                                   "test_balanced_accuracy_pct": None, "test_low_group_recall_pct": None,
                                   "test_high_group_recall_pct": None, "training_seconds": None,
                                   "diagnostic_seconds": None, "final_epoch": None, "updates": None,
                                   "failure": str(error)}
                        save_json(folder / "final.json", failure)
                        print(f"DIVERGED, recorded without peak replacement: {scenario}/{source}/{method}", flush=True)
                    records = [json.loads(p.read_text()) for p in sorted(out.glob("*/*/final.json"))]
                    write_csv(out / "final_metrics.csv", records)
                    summaries(records, out, args.smoke)
    records = [json.loads(p.read_text()) for p in sorted(out.glob("*/*/final.json"))]
    summary = summaries(records, out, args.smoke)
    print("\nFixed-final-epoch results" + (" -- SMOKE ONLY" if args.smoke else ""), flush=True)
    for row in summary:
        print(f"{row['scenario']:12s} {row['weight_source']:9s} {row['method']:13s} "
              f"{row['accuracy_mean_pct']:.2f}% (n={row['successful_seeds']})", flush=True)
    print(f"Results: {out}", flush=True)

