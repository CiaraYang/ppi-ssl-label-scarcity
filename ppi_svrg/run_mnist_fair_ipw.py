"""Compare selection weighting, prediction correction, and snapshots at matched work."""

from __future__ import annotations

from bisect import bisect_right
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time

from filelock import FileLock, Timeout
import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg.mnist_data import load_mnist
from ppi_svrg.mnar_core import (
    combined_direction, reference_prior, selection_weights, simulate_labels,
    weighted_auxiliary_loss, weighted_supervised_loss,
)
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, anchor_gradient, auxiliary_loss, capped_auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_missingness import (
    METRICS, SCENARIOS, Protocol, budget_schedule, interval_row, probe_variance,
)
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import predict_logits, save_json, seed_everything, sync, to_x, write_csv
from ppi_svrg.run_mnist_svrg import read_reference


ARMS = {
    "adam": ("ipw", False),
    "ipw": ("ipw", True),
    "ppi_only": ("ipw_ppi", False),
    "ipw_ppi": ("ipw_ppi", True),
    "ppi_svrg": ("ipw_ppi_svrg", False),
    "ipw_ppi_svrg": ("ipw_ppi_svrg", True),
}
CONTRASTS = {
    "ipw_added_to_adam": (("ipw",), ("adam",)),
    "ppi_gain_without_ipw": (("ppi_only",), ("adam",)),
    "ppi_gain_with_ipw": (("ipw_ppi",), ("ipw",)),
    "ipw_added_to_ppi": (("ipw_ppi",), ("ppi_only",)),
    "ppi_by_ipw_interaction": (("ipw_ppi", "adam"), ("ipw", "ppi_only")),
    "svrg_gain_without_ipw": (("ppi_svrg",), ("ppi_only",)),
    "svrg_gain_with_ipw": (("ipw_ppi_svrg",), ("ipw_ppi",)),
}
SOFT_CAP_ARMS = {"ppi_only": False, "soft_capped_ppi": True}
SOFT_CAP_METRICS = (*METRICS, "high_group_recall_pct")
SOFT_CAP_DIAGNOSTICS = ("labeled_aux_above_cap_pct", "pool_aux_above_cap_pct")
FAIR_PROTOCOL = Protocol(256, 281600, 400, 550, 1500, 11, 335, 5, 16)
SPLIT_SEED = 9417


def soft_auxiliary_with_cap(logits, teacher, temperature, cap, apply_cap):
    """Cap the per-image soft cross-entropy before applying temperature scaling."""
    targets = F.softmax(teacher.detach() / temperature, dim=-1)
    per_image = -(targets * F.log_softmax(logits / temperature, dim=-1)).sum(-1)
    above_cap = (per_image.detach() > cap).sum()
    if apply_cap:
        per_image = per_image.clamp_max(cap)
    return per_image.mean() * temperature**2, above_cap


def id_digest(ids):
    return hashlib.sha256(np.sort(np.asarray(ids)).astype("<i8").tobytes()).hexdigest()


def student_partition(size):
    train_ids = np.sort(np.random.default_rng(SPLIT_SEED).permutation(size)[:24000])
    train_map = np.full(size, -1, dtype=np.int64)
    train_map[train_ids] = np.arange(len(train_ids))
    return train_ids, train_map


def shuffled_batches(count, size, seed, stream):
    """Visit every image once per sweep; both auxiliary methods share the order."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
    tail = np.empty(0, dtype=np.int64)
    while True:
        order = np.concatenate((tail, rng.permutation(count)))
        stop = len(order) - len(order) % size
        for start in range(0, stop, size):
            yield torch.from_numpy(order[start:start + size])
        tail = order[stop:]


def make_case(scenario, seed, images, teacher, y, original_visible, train_ids, train_map,
              label_budget, weight_source, prior, *, revealed_labels=None):
    if revealed_labels is None:
        revealed_labels = simulate_labels(y, teacher, label_budget, scenario, seed, original_visible)
    visible, pi, mask = revealed_labels
    in_train = train_map[visible] >= 0
    train_visible, val_visible = visible[in_train], visible[~in_train]
    if not len(train_visible) or not len(val_visible):
        raise ValueError(f"{scenario} mask {seed} leaves no observed labels in one of the fixed splits.")
    train_y, val_y = y[train_visible], y[val_visible]
    val_count = len(y) - len(train_ids)
    train_pi, val_pi = pi[in_train], pi[~in_train]
    if scenario == "mcar":
        # Conditional on the realized counts, each partition is a uniform-size draw.
        train_pi = np.full(len(train_visible), len(train_visible) / len(train_ids))
        val_pi = np.full(len(val_visible), len(val_visible) / val_count)
    train_w, train_info = selection_weights(
        train_y, train_pi, len(train_ids), weight_source, prior, scenario,
    )
    val_w, val_info = selection_weights(
        val_y, val_pi, val_count, "oracle", None, scenario,
    )
    data = (images[train_ids], teacher[train_ids], torch.from_numpy(train_map[train_visible]),
            torch.from_numpy(train_y))
    validation = (images[val_visible], torch.from_numpy(val_y), torch.from_numpy(val_w))
    counts = {
        "scenario": scenario, "mask_seed": seed, "student_seed": seed,
        "expected_labels_total": mask["expected_labels"], "train_pool": len(train_ids),
        "validation_pool": val_count, "train_labels": len(train_y),
        "validation_labels": len(val_y), "train_labels_0_4": int((train_y < 5).sum()),
        "validation_labels_0_4": int((val_y < 5).sum()),
        "validation_observed_classes": len(np.unique(val_y)),
        "train_ipw_ess": train_info["effective_sample_size"],
        "validation_ipw_ess": val_info["effective_sample_size"],
        "train_ipw_max_weight": train_info["weight_max"],
        "train_labels_id_sha256": id_digest(train_visible),
        "validation_labels_id_sha256": id_digest(val_visible),
    }
    return data, torch.from_numpy(train_w), validation, counts


def exposure(mode, updates, protocol):
    refreshes = ((updates - 1) // protocol.refresh_interval + 1
                 if mode == "ipw_ppi_svrg" and updates else 0)
    pool_draws = {"ipw": 0, "ipw_ppi": updates * protocol.batch_size,
                  "ipw_ppi_svrg": refreshes * protocol.anchor_size}[mode]
    return refreshes, pool_draws


def scoring_plan(mode, protocol, caps, pool_size, labeled_count):
    work = budget_schedule(protocol, mode)
    validation_steps = {bisect_right(work, cap) - 1: cap for cap in caps}
    scored_steps = set(validation_steps) | {protocol.equal_updates}
    for step in scored_steps:
        if not 0 < step < len(work) or step * protocol.batch_size < labeled_count:
            raise ValueError("A scoring checkpoint precedes a full sweep of the visible labels.")
        if mode != "ipw" and exposure(mode, step, protocol)[1] < pool_size:
            raise ValueError("A scoring checkpoint precedes a full sweep of the auxiliary pool.")
    return work, validation_steps


def validation_loss(model, validation, device, batch_size):
    images, targets, weights = validation
    logits = predict_logits(model, images, device, batch_size)
    values = F.cross_entropy(logits, targets, reduction="none").double()
    result = float(torch.dot(values, weights.double()) / weights.sum(dtype=torch.float64))
    if not np.isfinite(result):
        raise FloatingPointError("Validation loss is not finite.")
    return result


def labeled_aux_mean(snapshot, data, weights, temperature, batch_size, device):
    images, teacher, positions, _ = data
    parameters = tuple(snapshot.parameters())
    total = [torch.zeros_like(p) for p in parameters]
    for start in range(0, len(positions), batch_size):
        idx = positions[start:start + batch_size]
        loss = weighted_auxiliary_loss(
            snapshot(to_x(images, idx, device)), teacher[idx].to(device), temperature,
            weights[start:start + batch_size].to(device),
        )
        gradients = torch.autograd.grad(loss, parameters)
        for summed, gradient in zip(total, gradients):
            summed.add_(gradient.detach(), alpha=len(idx) / len(positions))
    return total


def diagnose(model, snapshot, data, ipw, protocol, reference, seed, device, strength):
    images, teacher, _, _ = data
    temperature = PPI_CONFIG["adam"]["temperature"]
    exact = anchor_gradient(snapshot, images, teacher, temperature, reference["anchor_batch_size"], device)
    rows = []
    for treatment, weights in (("unweighted", torch.ones_like(ipw)), ("ipw", ipw)):
        labeled = labeled_aux_mean(snapshot, data, weights, temperature, reference["anchor_batch_size"], device)
        distance = sum(float((left - right).square().sum()) for left, right in zip(labeled, exact)) ** 0.5
        matched = probe_variance(model, snapshot, (*data, weights), protocol, reference, seed, device,
                                 strength, match_auxiliary=True)
        rows.append({
            "weights": treatment, "centering_l2": distance,
            **probe_variance(model, snapshot, (*data, weights), protocol, reference, seed, device, strength),
            "svrg_to_ppi_variance_ratio_same_aux_ids": matched["svrg_to_ppi_variance_ratio"],
        })
    return rows


def fit(mode, data, weights, validation, test, protocol, reference, seed, device, caps, inspect,
        *, fixed_checkpoints=None, snapshot_batch_size=None, class_reweighting=None,
        include_class_recall=False, soft_cap=None, apply_cap=False, beta_rule=None, pool_batch_size=None,
        labelled_kl_cap=None, gradient_control=None):
    images, teacher, positions, labels = data
    budget_mode = "ipw_ppi" if mode == "soft_distill" else mode
    if snapshot_batch_size is not None and (mode != "ipw_ppi_svrg" or fixed_checkpoints is None
                                            or not 0 < snapshot_batch_size <= protocol.batch_size):
        raise ValueError("A subsampled snapshot requires a valid size and fixed checkpoints.")
    if class_reweighting is not None and (mode != "ipw_ppi" or inspect):
        raise ValueError("Adaptive class weights require PPI-only training.")
    if soft_cap is not None and (mode != "ipw_ppi" or inspect or class_reweighting is not None
                                 or not bool(torch.all(weights == 1))):
        raise ValueError("The soft-cap ablation requires unweighted PPI-only.")
    if fixed_checkpoints is None:
        work, validation_steps = scoring_plan(budget_mode, protocol, caps, len(images), len(labels))
        last_step = len(work) - 1
        retained_steps = {protocol.equal_updates, last_step}
    else:
        work = budget_schedule(protocol, budget_mode, snapshot_batch_size=snapshot_batch_size)
        validation_steps = {}
        retained_steps = set(fixed_checkpoints.values())
        last_step = max(retained_steps)
        if min(retained_steps) < 1 or last_step >= len(work):
            raise ValueError("Requested checkpoints exceed the training budget.")
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    unlabeled_fraction = 1 - len(labels) / len(images)
    labeled_batches = shuffled_batches(len(labels), protocol.batch_size, seed, 741)
    pool_size = protocol.anchor_size if mode == "ipw_ppi_svrg" else protocol.batch_size
    if pool_batch_size is not None:
        # Optional larger pool batch for the auxiliary term (variance-reduction upper bound).
        if mode != "ipw_ppi":
            raise ValueError("A custom pool batch is only defined for PPI-only training.")
        pool_size = pool_batch_size
    pool_batches = shuffled_batches(len(images), pool_size, seed, 5921)
    snapshot = anchor = diagnostic_snapshot = None
    diagnostics, val_rows = [], []
    states, numbers = {}, {}
    if soft_cap is not None:
        labeled_above_cap = torch.zeros((), dtype=torch.int64, device=device)
        pool_above_cap = torch.zeros_like(labeled_above_cap)
    best_loss, best_step = float("inf"), None
    scored_steps = set(validation_steps) | retained_steps
    elapsed = 0.0
    model.train()
    sync(device)
    start = time.perf_counter()

    for step in range(1, last_step + 1):
        batch = next(labeled_batches)
        keys = positions[batch]
        x = to_x(images, keys, device)
        y_batch, w_batch = labels[batch].to(device), weights[batch].to(device)
        beta = ramp_strength(step - 1, protocol.ramp_updates, settings, unlabeled_fraction)
        if beta_rule is not None:
            # Optional data-driven strength (PPI++-style); default path is unchanged.
            beta = beta_rule(step, beta, model)
        optimizer.zero_grad(set_to_none=True)
        if mode == "ipw_ppi_svrg":
            if (step - 1) % protocol.refresh_interval == 0:
                if snapshot is None:
                    snapshot = copy.deepcopy(model)
                else:
                    snapshot.load_state_dict(model.state_dict())
                pool = next(pool_batches)
                anchor = anchor_gradient(snapshot, images[pool], teacher[pool], temperature,
                                         reference["anchor_batch_size"], device)
            direction, loss_value = combined_direction(
                model, snapshot, x, y_batch, teacher[keys].to(device), w_batch, anchor, temperature, beta,
                snapshot_batch_size=snapshot_batch_size, labelled_kl_cap=labelled_kl_cap,
            )
            for parameter, gradient in zip(model.parameters(), direction):
                parameter.grad = gradient
        else:
            logits = model(x)
            if class_reweighting is not None:
                w_batch = class_reweighting.weights(y_batch, beta)
            loss = weighted_supervised_loss(logits, y_batch, w_batch)
            if mode in ("ipw_ppi", "soft_distill"):
                pool = next(pool_batches)
                pool_teacher = teacher[pool].to(device)
                labeled_teacher = teacher[keys].to(device) if mode == "ipw_ppi" else None
                if soft_cap is None:
                    if mode == "ipw_ppi" and labelled_kl_cap is not None:
                        if not bool((w_batch == 1).all()):
                            raise ValueError("The labelled KL cap is implemented for unit weights only.")
                        labeled_aux = capped_auxiliary_loss(logits, labeled_teacher, temperature, labelled_kl_cap)
                    else:
                        labeled_aux = (weighted_auxiliary_loss(logits, labeled_teacher, temperature, w_batch)
                                       if mode == "ipw_ppi" else 0.0)
                    pool_aux = auxiliary_loss(model(to_x(images, pool, device)), pool_teacher, temperature)
                else:
                    labeled_aux, labeled_count = soft_auxiliary_with_cap(
                        logits, labeled_teacher, temperature, soft_cap, apply_cap,
                    )
                    pool_aux, pool_count = soft_auxiliary_with_cap(
                        model(to_x(images, pool, device)), pool_teacher, temperature, soft_cap, apply_cap,
                    )
                    labeled_above_cap.add_(labeled_count)
                    pool_above_cap.add_(pool_count)
                loss = loss + beta * (pool_aux - labeled_aux)
                if class_reweighting is not None:
                    class_reweighting.observe(logits, y_batch, labeled_teacher, temperature)
            loss.backward()
            loss_value = float(loss.detach())
        if not np.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite training loss in {mode}, seed {seed}, update {step}.")
        if gradient_control is not None:
            gradient_control(model, batch, step, beta)
        optimizer.step()
        probe_snapshot_step = inspect and step == protocol.diagnostic_step - protocol.diagnostic_age
        probe_step = inspect and step == protocol.diagnostic_step
        if step not in scored_steps and not probe_snapshot_step and not probe_step:
            continue
        sync(device)
        elapsed += time.perf_counter() - start
        if probe_snapshot_step:
            diagnostic_snapshot = copy.deepcopy(model).eval()
        if probe_step:
            diagnostics = diagnose(model, diagnostic_snapshot, data, weights, protocol, reference, seed, device, beta)
        if step in scored_steps:
            loss_val = validation_loss(model, validation, device, reference["eval_batch_size"])
            refreshes, draws = exposure(budget_mode, step, protocol)
            row = {"updates": step, "gradient_examples": work[step], "training_seconds": elapsed,
                   "snapshot_refreshes": refreshes, "validation_ipw_loss": loss_val,
                   "unique_gradient_labeled_images": min(step * protocol.batch_size, len(labels)),
                   "unique_aux_pool_images": min(draws, len(images)), "aux_pool_draws": draws}
            if soft_cap is not None:
                row["labeled_aux_above_cap_pct"] = 100 * int(labeled_above_cap) / (step * protocol.batch_size)
                row["pool_aux_above_cap_pct"] = 100 * int(pool_above_cap) / draws
            numbers[step] = row
            improved = step in validation_steps and loss_val < best_loss
            if improved:
                if best_step is not None and best_step not in retained_steps:
                    states.pop(best_step, None)
                best_step, best_loss = step, loss_val
            if step in validation_steps:
                val_rows.append({"gradient_cap": validation_steps[step], **row})
            if test is not None and (improved or step in retained_steps):
                states[step] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model.train()
        sync(device)
        start = time.perf_counter()

    # Checkpoint selection finishes before the official test set is scored.
    test_scores = {}
    for step, state in states.items():
        model.load_state_dict(state)
        metrics, by_class, _ = evaluate(model, *test, device, reference["eval_batch_size"])
        test_scores[step] = {key: metrics[key] for key in (METRICS if soft_cap is None else SOFT_CAP_METRICS)}
        if include_class_recall:
            test_scores[step]["class_recall"] = [row["recall"] for row in by_class]
    endpoints = fixed_checkpoints or {"same_budget": last_step, "same_updates": protocol.equal_updates,
                                      "validation_selected": best_step}
    rows = [{"checkpoint": name, **numbers[step], **test_scores.get(step, {})} for name, step in endpoints.items()]
    return rows, val_rows, diagnostics


def write_results(out, cases, *, soft_cap=False):
    scores = [row for case in cases for row in case["scores"]]
    write_csv(out / "final_metrics.csv", [r for r in scores if r["checkpoint"] == "same_budget"])
    write_csv(out / "checkpoints.csv", scores)
    write_csv(out / "validation_curve.csv", [r for case in cases for r in case["validation"]])
    write_csv(out / "split_counts.csv", [case["split"] for case in cases])
    write_csv(out / "gradient_diagnostics.csv", [r for case in cases for r in case["diagnostics"]])
    summaries, comparisons = [], []
    methods = SOFT_CAP_ARMS if soft_cap else ARMS
    metrics = SOFT_CAP_METRICS if soft_cap else METRICS
    contrasts = {"soft_cap_effect": (("soft_capped_ppi",), ("ppi_only",))} if soft_cap else CONTRASTS
    extra_keys = SOFT_CAP_DIAGNOSTICS if soft_cap else ()
    keys = (*metrics, "gradient_examples", "training_seconds", "updates", "validation_ipw_loss", *extra_keys)
    by_group = {}
    for row in scores:
        by_group.setdefault((row["scenario"], row["checkpoint"]), {})[row["mask_seed"], row["method"]] = row
    for (scenario, checkpoint), lookup in by_group.items():
        seeds = sorted({seed for seed, _ in lookup})
        group = {"scenario": scenario, "checkpoint": checkpoint}
        for method in methods:
            fits = [lookup[seed, method] for seed in seeds]
            summaries.append({**group, "method": method, "masks": len(seeds),
                              **{key + "_mean": float(np.mean([r[key] for r in fits])) for key in keys}})
        for contrast, (positive, negative) in contrasts.items():
            for metric in metrics:
                differences = [sum(lookup[seed, name][metric] for name in positive)
                               - sum(lookup[seed, name][metric] for name in negative) for seed in seeds]
                comparisons.append({**group, "contrast": contrast, **interval_row(differences, metric)})
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "paired_comparisons.csv", comparisons)


def run_case(args, scenario, seed, case, test, protocol, reference, device, caps):
    data, ipw, validation, counts = case
    print(f"{scenario} mask {seed}: {counts['train_labels']} training labels, "
          f"{counts['validation_labels']} validation labels", flush=True)
    if len(data[-1]) < protocol.batch_size:
        raise ValueError("The fixed split produced fewer visible training labels than one batch.")
    modes = ("ipw_ppi",) if args.soft_cap is not None else ("ipw", "ipw_ppi", "ipw_ppi_svrg")
    for mode in modes:
        scoring_plan(mode, protocol, caps, len(data[0]), len(data[-1]))
    if args.check_only:
        return None
    scores, validation_rows, diagnostics = [], [], []
    ids = {"scenario": scenario, "mask_seed": seed, "student_seed": seed}
    if args.soft_cap is not None:
        weights = torch.ones_like(ipw)
        for name, apply_cap in SOFT_CAP_ARMS.items():
            rows, val_rows, _ = fit("ipw_ppi", data, weights, validation, test, protocol, reference,
                                    seed, device, caps, False, soft_cap=args.soft_cap, apply_cap=apply_cap)
            scores.extend({**ids, "method": name, **row} for row in rows)
            validation_rows.extend({**ids, "method": name, **row} for row in val_rows)
            print(f"  completed {name}", flush=True)
        return {"scores": scores, "validation": validation_rows, "split": counts, "diagnostics": diagnostics}
    identical = bool(torch.all(ipw == 1))
    cached = {}
    for name, (mode, use_ipw) in ARMS.items():
        key = (mode, use_ipw and not identical)
        if key not in cached:
            weights = ipw if use_ipw else torch.ones_like(ipw)
            inspect = name == ("ppi_only" if identical else "ipw_ppi")
            cached[key] = fit(mode, data, weights, validation, test, protocol, reference,
                              seed, device, caps, inspect)
            diagnostics.extend({**ids, **row} for row in cached[key][2])
        rows, val_rows, _ = cached[key]
        scores.extend({**ids, "method": name, **row} for row in rows)
        validation_rows.extend({**ids, "method": name, **row} for row in val_rows)
        print(f"  completed {name}", flush=True)
    return {"scores": scores, "validation": validation_rows, "split": counts, "diagnostics": diagnostics}


def run(args):
    use_prior = args.weight_source != "oracle"
    soft_cap = args.soft_cap is not None
    if soft_cap and (use_prior or not np.isfinite(args.soft_cap) or args.soft_cap <= 0):
        raise ValueError("The soft-cap ablation requires a positive cap and the original selection scenario.")
    scenarios = args.scenarios or (["mnar_mild", "mnar_severe"] if use_prior or soft_cap else list(SCENARIOS))
    seeds = args.mask_seeds
    if use_prior and any(not s.startswith("mnar") for s in scenarios):
        raise ValueError("Reference-prior weights require class-only MNAR.")
    if len(set(scenarios)) != len(scenarios) or min(seeds) < 0 or len(set(seeds)) != len(seeds) or args.threads < 1:
        raise ValueError("Use distinct scenarios, distinct nonnegative seeds, and a positive thread count.")
    out, ref = args.out.resolve(), args.reference_run.resolve()
    if out == ref or ref in out.parents:
        raise ValueError("Use an output directory outside the teacher reference.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")

    reference, cache_digest, x, y, teacher, test_x, test_y, visible = read_reference(args.data_dir, ref)
    if (len(x), reference["label_n"], reference["batch_size"]) != (30000, 3000, 256):
        raise ValueError("Use the v1.2 reference with a 30,000-image B pool and 3,000-label budget.")
    train_ids, train_map = student_partition(len(x))
    val_ids = np.flatnonzero(train_map < 0)
    prior = None
    if use_prior:
        _, all_y, _, _, _ = load_mnist(args.data_dir)
        with np.load(ref / "split_manifest.npz", allow_pickle=False) as manifest:
            prior = reference_prior(all_y[manifest["A_train_indices"]])
    protocol = FAIR_PROTOCOL
    caps = [140800, 211200, protocol.gradient_budget]
    images = torch.from_numpy(x[:, None])
    test = torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y)
    config = {
        "version": "mnist-fair-ipw-1.0", "scenarios": scenarios, "mask_seeds": seeds,
        "split_seed": SPLIT_SEED, "b_train_pool": len(train_ids), "b_validation_pool": len(val_ids),
        "train_pool_id_sha256": id_digest(train_ids), "validation_pool_id_sha256": id_digest(val_ids),
        "expected_visible_labels_total": reference["label_n"], "train_weight_source": args.weight_source,
        "validation_metric": "oracle-IPW mean cross-entropy on held-out visible labels",
        "validation_gradient_caps": caps, "primary_endpoint": "same_budget",
        "reference_fingerprint": reference["fingerprint"], "dataset_sha256": reference["dataset_sha256"],
        "teacher_logits_sha256": cache_digest, "optimizer": "adam", "lr": reference["adam_lr"],
        "ppi_config": PPI_CONFIG["adam"], "device": str(device), "threads": args.threads,
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        **asdict(protocol),
    }
    if soft_cap:
        config.update(version="mnist-soft-cap-1.0", soft_cap_nats=args.soft_cap,
                      train_weight_source="unweighted", contrast="soft_capped_ppi minus ppi_only")
    if args.check_only:
        for scenario in scenarios:
            for seed in seeds:
                case = make_case(scenario, seed, images, teacher, y, visible, train_ids, train_map,
                                 reference["label_n"], args.weight_source, prior)
                run_case(args, scenario, seed, case, test, protocol, reference, device, caps)
        print("Split, input digests, and matched-work scoring points verified. No fitted metrics.", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(out / ".run.lock"), timeout=0):
            guard = out / "run_config.json"
            if guard.exists() and json.loads(guard.read_text(encoding="utf-8")) != config:
                raise ValueError("The output folder contains a different configuration. Use a new --out directory.")
            save_json(guard, config)
            cases = []
            for scenario in scenarios:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.exists():
                        result = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        case = make_case(scenario, seed, images, teacher, y, visible, train_ids, train_map,
                                         reference["label_n"], args.weight_source, prior)
                        result = run_case(args, scenario, seed, case, test, protocol, reference, device, caps)
                        save_json(path, result)
                    cases.append(result)
                    write_results(out, cases, soft_cap=soft_cap)
    except Timeout as error:
        raise SystemExit(f"Another experiment is writing to {out}.") from error
    print(f"Completed {len(cases)} scenario/mask pairs. Results: {out}", flush=True)
