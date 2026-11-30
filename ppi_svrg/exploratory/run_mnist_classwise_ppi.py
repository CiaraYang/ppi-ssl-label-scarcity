"""V2: bounded auxiliary loss, teacher-class controls, and label-ratio experiments.

Copy this file and classwise_core.py beside the prior MNIST + MNAR Python files.
All ten official test classes stay fixed; test evaluation uses the FINAL epoch.
This is exploratory work on a benchmark already inspected in previous pilots.
Coefficients and caps use training data only; no per-epoch test selection.
"""

from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, os, platform, sys, time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

try:
    from ppi_svrg.mnist_data import load_mnist
    from ppi_svrg.models import StudentMLP, Teacher2C2D
    from ppi_svrg.ppi_core import PPI_CONFIG, anchor_gradient, make_optimizer, ramp_strength
    from ppi_svrg.mnar_core import reference_prior, selection_weights, combined_direction
    from ppi_svrg.run_mnist_ppi_svrg import (
        epoch_batches,
        seed_everything,
        save_checkpoint,
        save_json,
        write_csv,
        sync,
        mean_ci,
    )
    from ppi_svrg.run_mnist_mnar_combination import evaluate, file_sha
except ModuleNotFoundError as error:
    raise SystemExit(
        "Put the two V2 .py files beside the original MNIST files AND the prior MNAR add-on files."
    ) from error
from ppi_svrg.exploratory.classwise_core import (
    METHODS,
    make_class_mask,
    class_anchor,
    bounded_direction,
    fit_class_controls,
    fit_class_caps,
    hard_auxiliary,
)

VERSION = "mnist-classwise-bounded-2.0"


def case_name(ratio):
    return "ratio_" + str(float(ratio)).replace(".", "p")


def focus_scores(metrics, class_rows, digits):
    selected = set(digits)
    metrics["focus_recall_pct"] = 100 * float(
        np.mean([r["recall"] for r in class_rows if r["digit"] in selected])
    )
    metrics["other_recall_pct"] = 100 * float(
        np.mean([r["recall"] for r in class_rows if r["digit"] not in selected])
    )
    return metrics


def train_method(
    a,
    case,
    method,
    seed,
    images,
    teacher,
    positions,
    visible_y,
    selected_weights,
    test_x,
    test_y,
    folder,
    device,
):
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, a.optimizer, a.lr)
    distill = method == "distill_only"
    soft = method in ("ppi_original", "stable_soft")
    unweighted = method in ("ppi_original", "bounded_unweighted", "distill_only")
    weighted = not unweighted
    weights = (
        torch.ones(len(positions))
        if unweighted
        else torch.from_numpy(selected_weights.copy())
    )
    ids = torch.from_numpy(positions.copy())
    labels = torch.from_numpy(visible_y.copy())
    snapshot = None if distill else copy.deepcopy(model)
    n = len(positions)
    steps = math.ceil(n / a.batch_size) if a.keep_last_batch else n // a.batch_size
    if steps < 1:
        raise ValueError(
            "Fewer labels than a batch; use a smaller --batch-size or --keep-last-batch"
        )
    total_steps, rho = steps * a.epochs, 1 - n / len(images)
    ckpt = folder / "checkpoint.pt"
    epoch0, seconds, curves, class_history, cap_history = 0, 0.0, [], [], []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch0, seconds, curves, class_history = (
            saved["epoch"],
            saved["training_seconds"],
            saved["curves"],
            saved["class_history"],
        )
        cap_history = saved.get("cap_history", [])
        print(f"Resume {case}/{method}/seed{seed}: {epoch0}/{a.epochs}", flush=True)
    pseudo = teacher.argmax(-1)
    cap = None if method == "hard_unbounded" else a.aux_cap
    for epoch in range(epoch0, a.epochs):
        model.train()
        sync(device)
        started = time.perf_counter()
        coefficients = torch.ones(10, device=device)
        anchor = None
        fitted = {}
        if snapshot is not None:
            snapshot.load_state_dict(model.state_dict())
            snapshot.eval()
            if method in ("quantile_bounded", "classwise_quantile"):
                cap, cap_rows = fit_class_caps(
                    snapshot,
                    images,
                    teacher,
                    a.cap_quantile,
                    a.aux_cap,
                    a.cap_upper,
                    a.eval_batch_size,
                    device,
                )
                cap_history.extend({"epoch": epoch + 1, **r} for r in cap_rows)
            if method in ("classwise_bounded", "classwise_quantile"):
                c, fitted, by_class = fit_class_controls(
                    snapshot,
                    images[ids],
                    labels,
                    teacher[ids],
                    weights,
                    cap,
                    a.eval_batch_size,
                    device,
                    a.class_ridge,
                    a.class_pseudocount,
                )
                coefficients = torch.from_numpy(c).to(device)
                class_history.extend(
                    {
                        "epoch": epoch + 1,
                        **r,
                        **{
                            "head_fitted_variance_ratio": fitted[
                                "head_fitted_variance_ratio"
                            ]
                        },
                    }
                    for r in by_class
                )
            if soft:
                anchor = anchor_gradient(
                    snapshot,
                    images,
                    teacher,
                    PPI_CONFIG[a.optimizer]["temperature"],
                    a.anchor_batch_size,
                    device,
                )
            else:
                anchor = class_anchor(
                    snapshot,
                    images,
                    teacher,
                    coefficients,
                    cap,
                    a.anchor_batch_size,
                    device,
                )
        model.train()
        loss_sum = 0.0
        seen = 0
        beta = 0.0
        kd_rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 9803]))
        for j, local in enumerate(
            epoch_batches(n, a.batch_size, seed, epoch, a.keep_last_batch)
        ):
            optimizer.zero_grad(set_to_none=True)
            if distill:
                pool = torch.from_numpy(
                    kd_rng.choice(len(images), len(local), replace=False)
                )
                x = images[pool].to(device=device, dtype=torch.float32) / 255
                loss = F.cross_entropy(model(x), pseudo[pool].to(device))
                loss.backward()
                value = float(loss.detach())
            else:
                pool = ids[local]
                x = images[pool].to(device=device, dtype=torch.float32) / 255
                y = labels[local].to(device)
                w = weights[local].to(device)
                if soft:
                    beta = ramp_strength(
                        epoch * steps + j, total_steps, PPI_CONFIG[a.optimizer], rho
                    )
                    direction, value = combined_direction(
                        model,
                        snapshot,
                        x,
                        y,
                        teacher[pool].to(device),
                        w,
                        anchor,
                        PPI_CONFIG[a.optimizer]["temperature"],
                        beta,
                    )
                else:
                    beta = min(
                        1.0,
                        ((epoch * steps + j) / max(1, total_steps)) / a.ramp_fraction,
                    )
                    direction, value = bounded_direction(
                        model,
                        snapshot,
                        x,
                        y,
                        teacher[pool].to(device),
                        w,
                        coefficients,
                        cap,
                        anchor,
                        beta,
                    )
                for param, g in zip(model.parameters(), direction):
                    param.grad = g
            if not math.isfinite(value):
                raise FloatingPointError(
                    f"Nonfinite training loss: {case}/{method}/seed{seed}"
                )
            optimizer.step()
            loss_sum += value * len(local)
            seen += len(local)
        sync(device)
        elapsed = time.perf_counter() - started
        seconds += elapsed
        row = {
            "case": case,
            "method": method,
            "seed": seed,
            "epoch": epoch + 1,
            "updates": (epoch + 1) * steps,
            "observed_labels": n,
            "train_loss": loss_sum / seen,
            "end_epoch_beta": beta,
            "coefficient_mean": float(coefficients.mean()),
            "coefficient_min": float(coefficients.min()),
            "coefficient_max": float(coefficients.max()),
            "training_seconds": seconds,
            "head_variance_ratio": fitted.get("head_fitted_variance_ratio"),
        }
        curves.append(row)
        save_checkpoint(
            ckpt,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "training_seconds": seconds,
                "curves": curves,
                "class_history": class_history,
                "cap_history": cap_history,
            },
        )
        write_csv(folder / "training_curve.csv", curves)
        write_csv(folder / "class_coefficients.csv", class_history)
        write_csv(folder / "class_caps.csv", cap_history)
        if epoch == 0 or (epoch + 1) % a.log_every == 0 or epoch + 1 == a.epochs:
            print(
                f"{case:12s} {method:20s} seed={seed} epoch={epoch+1}/{a.epochs}: "
                f"train CE={loss_sum/seen:.4f}; beta={beta:.3f}; c={float(coefficients.mean()):.3f}",
                flush=True,
            )
    # The only test evaluation for this method. It never selects the epoch/coefficient.
    metrics, by_class, cm = evaluate(model, test_x, test_y, device, a.eval_batch_size)
    metrics = focus_scores(metrics, by_class, a.focus_digits)
    record = {
        "case": case,
        "ratio": a.current_ratio,
        "method": method,
        "seed": seed,
        "status": "completed",
        "observed_labels": n,
        "true_labels_used_for_student": 0 if distill else n,
        "accuracy_pct": metrics["accuracy_pct"],
        "macro_f1": metrics["macro_f1"],
        "test_loss": metrics["loss"],
        "focus_recall_pct": metrics["focus_recall_pct"],
        "other_recall_pct": metrics["other_recall_pct"],
        "training_seconds": seconds,
        "updates": steps * a.epochs,
        "final_epoch": a.epochs,
        "failure": "",
    }
    save_json(folder / "final.json", record)
    write_csv(folder / "per_class.csv", by_class)
    np.savetxt(folder / "confusion.csv", cm, fmt="%d", delimiter=",")
    print(
        f"FINAL {case}/{method}/seed{seed}: acc={metrics['accuracy_pct']:.2f}% "
        f"focus recall={metrics['focus_recall_pct']:.2f}%",
        flush=True,
    )
    return record


def summarize(records, out, smoke):
    write_csv(out / "final_metrics.csv", records)
    good = [r for r in records if r["status"] == "completed"]
    rows = []
    paired = []
    for case, method in sorted({(r["case"], r["method"]) for r in good}):
        group = [r for r in good if r["case"] == case and r["method"] == method]
        mean, sd, lo, hi = mean_ci([r["accuracy_pct"] for r in group])
        rows.append(
            {
                "case": case,
                "method": method,
                "successful_seeds": len(group),
                "accuracy_mean_pct": mean,
                "accuracy_sd_pp": sd,
                "ci95_low_pct": lo,
                "ci95_high_pct": hi,
                "focus_recall_mean_pct": float(
                    np.mean([r["focus_recall_pct"] for r in group])
                ),
                "other_recall_mean_pct": float(
                    np.mean([r["other_recall_pct"] for r in group])
                ),
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in group])),
                "test_loss_mean": float(np.mean([r["test_loss"] for r in group])),
                "run_type": "smoke_only" if smoke else "exploratory_10class_final_only",
            }
        )
    lookup = {(r["case"], r["method"], r["seed"]): r for r in good}
    for case in sorted({r["case"] for r in good}):
        for method in sorted({r["method"] for r in good if r["case"] == case}):
            for comparator in [
                "ppi_original",
                "stable_soft",
                "bounded_unweighted",
                "distill_only",
            ]:
                if method == comparator:
                    continue
                diffs = []
                focus = []
                for seed in sorted({r["seed"] for r in good}):
                    x = lookup.get((case, method, seed))
                    y = lookup.get((case, comparator, seed))
                    if x and y:
                        diffs.append(x["accuracy_pct"] - y["accuracy_pct"])
                        focus.append(x["focus_recall_pct"] - y["focus_recall_pct"])
                if diffs:
                    mean, sd, lo, hi = mean_ci(diffs)
                    paired.append(
                        {
                            "case": case,
                            "method": method,
                            "comparator": comparator,
                            "paired_seeds": len(diffs),
                            "accuracy_gain_pp": mean,
                            "gain_sd_pp": sd,
                            "ci95_low_pp": lo,
                            "ci95_high_pp": hi,
                            "positive_gain_seeds": sum(v > 0 for v in diffs),
                            "focus_recall_gain_pp": float(np.mean(focus)),
                        }
                    )
    write_csv(out / "summary.csv", rows)
    write_csv(out / "paired_comparisons.csv", paired)
    return rows


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--data-dir", required=True)
    p.add_argument("--reference-run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--ratios", type=float, nargs="+", default=[0.2, 0.05])
    p.add_argument("--focus-digits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=[
            "ppi_original",
            "stable_soft",
            "bounded_unweighted",
            "bounded_weighted",
            "quantile_bounded",
            "classwise_quantile",
            "distill_only",
        ],
    )
    p.add_argument(
        "--weight-source",
        choices=["oracle", "reference", "oracle_shrunk", "reference_shrunk"],
        default="reference_shrunk",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--mask-seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--label-budget", type=int, default=None)
    p.add_argument("--optimizer", choices=["adam", "momentum"], default="adam")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--keep-last-batch", action="store_true")
    p.add_argument("--anchor-batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--aux-cap", type=float, default=math.log(20))
    p.add_argument("--ramp-fraction", type=float, default=0.1)
    p.add_argument("--cap-quantile", type=float, default=0.99)
    p.add_argument("--cap-upper", type=float, default=math.log(1000))
    p.add_argument("--class-ridge", type=float, default=0.25)
    p.add_argument("--class-pseudocount", type=float, default=32)
    p.add_argument("--ess-floor-fraction", type=float, default=0.8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    for field in ["ratios", "seeds", "methods", "focus_digits"]:
        if len(getattr(a, field)) != len(set(getattr(a, field))):
            p.error(f"Duplicate {field}")
    if any(not math.isfinite(r) or not 0 < r <= 1 for r in a.ratios):
        p.error("Ratios must be in (0,1]")
    if not 0 < len(a.focus_digits) < 10 or any(
        d not in range(10) for d in a.focus_digits
    ):
        p.error("Use a proper nonempty subset of digits 0..9")
    if a.mask_seed < 0 or any(s < 0 for s in a.seeds):
        p.error("Seeds must be nonnegative")
    for name in [
        "batch_size",
        "anchor_batch_size",
        "eval_batch_size",
        "threads",
        "log_every",
        "aux_cap",
        "ramp_fraction",
        "class_ridge",
        "class_pseudocount",
    ]:
        if not math.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
            p.error(f"{name} must be positive and finite")
    if not 0 < a.ess_floor_fraction <= 1:
        p.error("ESS fraction must be in (0,1]")
    if (
        not 0 < a.cap_quantile < 1
        or not math.isfinite(a.cap_upper)
        or a.cap_upper < a.aux_cap
    ):
        p.error("Invalid cap quantile or cap upper bound")
    return a


def main():
    a = arguments()
    refpath = a.reference_run.expanduser().resolve()
    ref = json.loads((refpath / "run_config.json").read_text(encoding="utf-8-sig"))
    if ref.get("smoke") or not ref.get("code_version", "").startswith(
        "mnist-ppi-svrg-"
    ):
        raise ValueError("Use the original full MNIST reproduction as reference")
    if ref["ppi_config"] != PPI_CONFIG:
        raise ValueError("Base PPI settings changed from reference")
    a.epochs = a.epochs if a.epochs is not None else ref["epochs"]
    a.label_budget = a.label_budget if a.label_budget is not None else ref["label_n"]
    a.lr = a.lr if a.lr is not None else ref[a.optimizer + "_lr"]
    if a.smoke:
        a.epochs, a.label_budget, a.seeds = 2, 600, [0]
    if a.epochs < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        raise ValueError("Invalid epochs or learning rate")
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(
        "cuda"
        if a.device == "auto" and torch.cuda.is_available()
        else "cpu" if a.device == "auto" else a.device
    )
    x, y, xt, yt, info = load_mnist(a.data_dir)
    if info["array_sha256"] != ref["dataset_sha256"]:
        raise ValueError("MNIST dataset differs from original reference")
    with np.load(refpath / "split_manifest.npz", allow_pickle=False) as z:
        ia, ib = z["A_train_indices"], z["B_train_indices"]
        original = (
            z["seed_0_visible_positions_in_B"].copy()
            if "seed_0_visible_positions_in_B" in z
            else None
        )
    if (
        len(np.intersect1d(ia, ib))
        or len(ia) != ref["teacher_n"]
        or len(ib) != ref["main_n"]
    ):
        raise ValueError("Invalid reference split")
    teacher = torch.load(
        refpath / "teacher_logits_B.pt", map_location="cpu", weights_only=True
    )
    ck = torch.load(
        refpath / "teacher_checkpoint.pt", map_location="cpu", weights_only=True
    )
    if ck["epoch"] != ref["teacher_epochs"] or teacher.shape != (len(ib), 10):
        raise ValueError("Teacher/cache incomplete")
    model = Teacher2C2D().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    check = np.linspace(0, len(ib) - 1, 32, dtype=int)
    with torch.no_grad():
        pred = model(
            torch.from_numpy(x[ib[check], None]).to(device=device, dtype=torch.float32)
            / 255
        )
    torch.testing.assert_close(pred.cpu(), teacher[check], atol=1e-3, rtol=1e-4)
    del model, ck
    prior = reference_prior(y[ia])
    if a.smoke:
        ib, teacher, original = ib[:6000], teacher[:6000], None
        xt, yt = xt[:2000], yt[:2000]
    images, test_x, test_y = (
        torch.from_numpy(x[ib, None]),
        torch.from_numpy(xt[:, None]),
        torch.from_numpy(yt),
    )
    out = (
        a.out
        or Path(
            "results/mnist_classwise_v2_smoke"
            if a.smoke
            else "results/mnist_classwise_v2"
        )
    ).resolve()
    if out == refpath or refpath in out.parents:
        raise ValueError("Use an output outside the original reference directory")
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "version": VERSION,
        "dataset_sha256": info["array_sha256"],
        "reference_fingerprint": ref["fingerprint"],
        "teacher_sha256": file_sha(refpath / "teacher_checkpoint.pt"),
        "logits_sha256": file_sha(refpath / "teacher_logits_B.pt"),
        "split_sha256": file_sha(refpath / "split_manifest.npz"),
        "source_sha256": {
            n: file_sha(Path(__file__).parent / n)
            for n in ["classwise_core.py", "run_mnist_classwise_ppi.py"]
        },
        "focus_digits": sorted(a.focus_digits),
        "mask_seed": a.mask_seed,
        "label_budget_expected": a.label_budget,
        "main_n": len(ib),
        "teacher_n": len(ia),
        "optimizer": a.optimizer,
        "lr": a.lr,
        "epochs": a.epochs,
        "batch_size": a.batch_size,
        "keep_last_batch": a.keep_last_batch,
        "anchor_batch_size": a.anchor_batch_size,
        "eval_batch_size": a.eval_batch_size,
        "weight_source": a.weight_source,
        "ess_floor_fraction": a.ess_floor_fraction,
        "aux_cap": a.aux_cap,
        "cap_quantile": a.cap_quantile,
        "cap_upper": a.cap_upper,
        "ramp_fraction": a.ramp_fraction,
        "class_ridge": a.class_ridge,
        "class_pseudocount": a.class_pseudocount,
        "ppi_config": PPI_CONFIG,
        "test_policy": "all ten classes, final epoch only",
        "selection_policy": "fixed methods/parameters, coefficients use visible training labels only",
        "mask_policy": "fixed across optimization seeds; ratios and focus group are predeclared experiments",
        "smoke": a.smoke,
        "device": str(device),
        "threads": a.threads,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
    }
    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    guard = out / "run_config.json"
    if guard.exists() and json.loads(guard.read_text())["fingerprint"] != fingerprint:
        raise ValueError(
            "Output has different settings/code; use a new --out. Old results preserved"
        )
    save_json(guard, {**config, "fingerprint": fingerprint})
    save_json(
        out / "last_invocation.json",
        {
            "arguments": sys.argv[1:],
            "ratios": a.ratios,
            "seeds": a.seeds,
            "methods": a.methods,
        },
    )
    for ratio in a.ratios:
        a.current_ratio = ratio
        case = case_name(ratio)
        casepath = out / case
        casepath.mkdir(exist_ok=True)
        ids, pi, mask = make_class_mask(
            y[ib], a.label_budget, ratio, a.focus_digits, a.mask_seed, original
        )
        labels = y[ib[ids]].copy()
        weight, diag = selection_weights(
            labels,
            pi,
            len(ib),
            a.weight_source,
            prior,
            "mnar_class",
            a.ess_floor_fraction,
        )
        save_json(casepath / "mask_diagnostics.json", mask)
        save_json(casepath / "weight_diagnostics.json", diag)
        np.savez_compressed(
            casepath / "mask.npz", visible_positions_B=ids, oracle_pi_visible=pi
        )
        print(
            f"{case}: labels={len(ids)}; focus={a.focus_digits}; visible counts={mask['visible_class_counts']}",
            flush=True,
        )
        for seed in a.seeds:
            for method in a.methods:
                folder = casepath / f"{method}_seed{seed}"
                folder.mkdir(exist_ok=True)
                try:
                    train_method(
                        a,
                        case,
                        method,
                        seed,
                        images,
                        teacher,
                        ids,
                        labels,
                        weight,
                        test_x,
                        test_y,
                        folder,
                        device,
                    )
                except FloatingPointError as error:
                    failure = {
                        "case": case,
                        "ratio": ratio,
                        "method": method,
                        "seed": seed,
                        "status": "diverged",
                        "observed_labels": len(ids),
                        "true_labels_used_for_student": (
                            0 if method == "distill_only" else len(ids)
                        ),
                        "accuracy_pct": None,
                        "macro_f1": None,
                        "test_loss": None,
                        "focus_recall_pct": None,
                        "other_recall_pct": None,
                        "training_seconds": None,
                        "updates": None,
                        "final_epoch": None,
                        "failure": str(error),
                    }
                    save_json(folder / "final.json", failure)
                    print(f"DIVERGED {case}/{method}; failure kept", flush=True)
                records = [
                    json.loads(p.read_text())
                    for p in sorted(out.glob("*/*/final.json"))
                ]
                summarize(records, out, a.smoke)
    records = [json.loads(p.read_text()) for p in sorted(out.glob("*/*/final.json"))]
    print("\nFinal test results" + (" -- SMOKE ONLY" if a.smoke else ""), flush=True)
    for r in summarize(records, out, a.smoke):
        print(r["case"], r["method"], round(r["accuracy_mean_pct"], 2), flush=True)
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "Interrupted; saved epochs can be resumed by repeating this command.",
            file=sys.stderr,
        )
        sys.exit(130)
