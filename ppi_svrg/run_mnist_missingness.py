"""Test the effects of IPW, PPI and snapshots across label-missingness mechanisms."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import itertools
import json
import math
import platform
import time

from filelock import FileLock, Timeout
import numpy as np
import torch

from ppi_svrg.mnar_core import (combined_direction, selection_weights, simulate_labels,
                               weighted_auxiliary_loss, weighted_supervised_loss)
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, anchor_gradient, auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import epoch_batches, mean_ci, save_json, seed_everything, sync, to_x, write_csv
from ppi_svrg.run_mnist_svrg import read_reference


SCENARIOS = ("mcar", "mar_confidence", "mnar_mild", "mnar_severe")
METHODS = ("adam", "ipw", "ipw_ppi", "ipw_ppi_svrg")
COMPARISONS = (("ipw", "adam"), ("ipw_ppi", "ipw"), ("ipw_ppi_svrg", "ipw_ppi"))
METRICS = ("accuracy_pct", "macro_f1", "low_group_recall_pct", "loss")


@dataclass(frozen=True)
class Protocol:
    batch_size: int
    gradient_budget: int
    equal_updates: int
    ramp_updates: int
    anchor_size: int
    refresh_interval: int
    diagnostic_step: int
    diagnostic_age: int
    diagnostic_draws: int


def budget_schedule(protocol, method, *, snapshot_batch_size=None):
    """Cumulative sample gradients after each whole update, including anchor work."""
    snapshot = method == "ipw_ppi_svrg"
    step_cost = protocol.batch_size * (2 if method in METHODS[2:] else 1)
    if snapshot and snapshot_batch_size is not None:
        step_cost = protocol.batch_size + snapshot_batch_size
    work = [0]
    for step in itertools.count():
        anchor_cost = protocol.anchor_size if snapshot and step % protocol.refresh_interval == 0 else 0
        next_work = work[-1] + step_cost + anchor_cost
        if next_work > protocol.gradient_budget:
            return work
        work.append(next_work)


def training_batches(labeled_count, pool_count, protocol, seed):
    steps_per_epoch = labeled_count // protocol.batch_size
    for epoch in itertools.count():
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 5127]))
        pools = rng.integers(pool_count, size=(steps_per_epoch, protocol.batch_size))
        for step, local in enumerate(epoch_batches(labeled_count, protocol.batch_size, seed, epoch, False)):
            yield local, torch.from_numpy(pools[step])


class GradientVariance:
    """Estimate the trace of covariance without retaining every sampled gradient."""

    def __init__(self, parameters):
        size = sum(p.numel() for p in parameters)
        self.total = torch.zeros(size, dtype=torch.float64, device=parameters[0].device)
        self.squared_norm = 0.0
        self.n = 0

    def add(self, gradients):
        flat = torch.cat([g.flatten() for g in gradients]).double()
        self.total.add_(flat)
        self.squared_norm += float(flat.dot(flat))
        self.n += 1

    def estimate(self):
        return max(0.0, (self.squared_norm - float(self.total.dot(self.total)) / self.n) / (self.n - 1))


def probe_variance(model, snapshot, inputs, protocol, reference, seed, device, strength, *, match_auxiliary=False):
    """Compare full-network gradient noise at the same PPI-only training states."""
    images, teacher, positions, labels, weights = inputs
    temperature = PPI_CONFIG["adam"]["temperature"]
    parameters = tuple(model.parameters())
    snapshot_parameters = tuple(snapshot.parameters())
    sup, ppi, within, anchors = (GradientVariance(parameters) for _ in range(4))
    matched = GradientVariance(parameters) if match_auxiliary else None
    rng = np.random.default_rng(np.random.SeedSequence([seed, 87961]))
    for _ in range(protocol.diagnostic_draws):
        local = torch.from_numpy(rng.choice(len(labels), protocol.batch_size, replace=False))
        visible = positions[local]
        if match_auxiliary:
            pool = torch.from_numpy(rng.choice(len(images), protocol.batch_size, replace=False))
            sample = pool
        else:
            pool = torch.from_numpy(rng.integers(len(images), size=protocol.batch_size))
            sample = torch.from_numpy(rng.choice(len(images), protocol.anchor_size, replace=False))
        x = to_x(images, visible, device)
        t = teacher[visible].to(device)
        w, y = weights[local].to(device), labels[local].to(device)
        logits = model(x)
        supervised = weighted_supervised_loss(logits, y, w)
        current = torch.autograd.grad(supervised, parameters, retain_graph=True)
        sup.add(current)
        labeled_aux = weighted_auxiliary_loss(logits, t, temperature, w)
        pool_aux = auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature)
        ppi.add(torch.autograd.grad(supervised + strength * (pool_aux - labeled_aux), parameters))
        stale_aux = weighted_auxiliary_loss(snapshot(x), t, temperature, w)
        stale = torch.autograd.grad(stale_aux, snapshot_parameters)
        controlled = tuple(g - strength * h for g, h in zip(current, stale))
        within.add(controlled)
        anchor = anchor_gradient(snapshot, images[sample], teacher[sample], temperature,
                                 reference["anchor_batch_size"], device)
        anchors.add(anchor)
        if matched is not None:
            matched.add(tuple(g + strength * a for g, a in zip(controlled, anchor)))

    within_variance = within.estimate()
    anchor_variance = strength ** 2 * anchors.estimate()
    ppi_variance = ppi.estimate()
    total_variance = matched.estimate() if matched is not None else within_variance + anchor_variance
    return {"probe_step": protocol.diagnostic_step, "snapshot_age_steps": protocol.diagnostic_age,
            "probe_draws": protocol.diagnostic_draws, "correction_strength": strength,
            "ipw_trace_variance": sup.estimate(), "ppi_trace_variance": ppi_variance,
            "svrg_within_trace_variance": within_variance, "svrg_anchor_trace_variance": anchor_variance,
            "svrg_total_trace_variance": total_variance,
            "svrg_to_ppi_variance_ratio": total_variance / ppi_variance if ppi_variance > 0 else None}


def train_method(method, train, test, protocol, reference, seed, device):
    images, teacher, positions, labels, weights = train
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    ppi = PPI_CONFIG["adam"]
    temperature = ppi["temperature"]
    rho = 1 - len(labels) / len(images)
    work = budget_schedule(protocol, method)
    last_update = len(work) - 1
    batches = training_batches(len(labels), len(images), protocol, seed)
    snapshot = anchor = probe_snapshot = diagnostics = None
    refreshes = 0
    scores, class_scores = [], []
    elapsed = 0.0
    model.train()
    sync(device)
    start = time.perf_counter()
    for step, (local, pool) in enumerate(itertools.islice(batches, last_update)):
        visible = positions[local]
        x, y, w = to_x(images, visible, device), labels[local].to(device), weights[local].to(device)
        strength = ramp_strength(step, protocol.ramp_updates, ppi, rho)
        optimizer.zero_grad(set_to_none=True)
        if method == "ipw_ppi_svrg":
            if step % protocol.refresh_interval == 0:
                if snapshot is None:
                    snapshot = copy.deepcopy(model)
                else:
                    snapshot.load_state_dict(model.state_dict())
                rng = np.random.default_rng(np.random.SeedSequence([seed, step, 46807]))
                sample = torch.from_numpy(rng.choice(len(images), protocol.anchor_size, replace=False))
                anchor = anchor_gradient(snapshot, images[sample], teacher[sample], temperature,
                                         reference["anchor_batch_size"], device)
                refreshes += 1
            direction, loss_value = combined_direction(model, snapshot, x, y, teacher[visible].to(device),
                                                       w, anchor, temperature, strength)
            for parameter, gradient in zip(model.parameters(), direction):
                parameter.grad = gradient
        else:
            logits = model(x)
            loss = weighted_supervised_loss(logits, y, w)
            if method == "ipw_ppi":
                labeled_aux = weighted_auxiliary_loss(logits, teacher[visible].to(device), temperature, w)
                pool_aux = auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature)
                loss = loss + strength * (pool_aux - labeled_aux)
            loss.backward()
            loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite training loss for {method}, seed {seed}, update {step + 1}.")
        optimizer.step()

        updates = step + 1
        if method == "ipw_ppi" and updates == protocol.diagnostic_step - protocol.diagnostic_age:
            sync(device)
            elapsed += time.perf_counter() - start
            probe_snapshot = copy.deepcopy(model).eval()
            sync(device)
            start = time.perf_counter()
        if method == "ipw_ppi" and updates == protocol.diagnostic_step:
            sync(device)
            elapsed += time.perf_counter() - start
            probe_strength = ramp_strength(updates, protocol.ramp_updates, ppi, rho)
            diagnostics = probe_variance(model, probe_snapshot, train, protocol, reference, seed, device,
                                         probe_strength)
            sync(device)
            start = time.perf_counter()
        if updates in (protocol.equal_updates, last_update):
            sync(device)
            elapsed += time.perf_counter() - start
            metrics, by_class, _ = evaluate(model, *test, device, reference["eval_batch_size"])
            row = {"method": method, "updates": updates, "gradient_examples": work[updates],
                   "snapshot_refreshes": refreshes, "training_seconds": elapsed,
                   **{key: metrics[key] for key in METRICS}}
            if updates == protocol.equal_updates:
                scores.append({**row, "checkpoint": "same_updates"})
            if updates == last_update:
                scores.append({**row, "checkpoint": "same_budget"})
                class_scores = [{"method": method, **digit} for digit in by_class]
            model.train()
            sync(device)
            start = time.perf_counter()
    return scores, class_scores, diagnostics


def run_case(scenario, seed, reference, data, protocol, device, smoke):
    images, true_labels, teacher, test, original_visible = data
    budget = 400 if smoke else reference["label_n"]
    visible, probabilities, mask = simulate_labels(true_labels, teacher, budget, scenario, seed, original_visible)
    if len(visible) < protocol.batch_size:
        raise ValueError(f"{scenario} mask {seed} produced fewer labels than one minibatch.")
    labels = true_labels[visible]
    weights, weights_info = selection_weights(labels, probabilities, len(images), "oracle", None, scenario)
    identifiers = {"scenario": scenario, "mask_seed": seed, "student_seed": seed}
    scores, by_class, diagnostic = [], [], None
    for method in METHODS:
        if method == "ipw" and scenario == "mcar":
            if not np.all(weights == 1):
                raise ValueError("MCAR must yield unit inverse-probability weights.")
            # The two optimizers receive identical updates under uniform labeling.
            rows = [{**row, "method": method} for row in scores if row["method"] == "adam"]
            digit_rows = [{**row, "method": method} for row in by_class if row["method"] == "adam"]
        else:
            method_weights = np.ones_like(weights) if method == "adam" else weights
            train = (images, teacher, torch.from_numpy(visible), torch.from_numpy(labels),
                     torch.from_numpy(method_weights))
            rows, digit_rows, probe = train_method(method, train, test, protocol, reference, seed, device)
            if probe is not None:
                diagnostic = {**identifiers, **probe}
        scores.extend({**identifiers, **row} for row in rows)
        by_class.extend({**identifiers, **row} for row in digit_rows)
        final = rows[-1]
        print(f"{scenario} mask {seed} {method}: macro-F1 {final['macro_f1']:.4f}, "
              f"accuracy {final['accuracy_pct']:.2f}%, {final['gradient_examples']:,} gradients, "
              f"{final['training_seconds']:.1f}s", flush=True)
    mask_row = {**identifiers, "expected_labels": mask["expected_labels"],
                "visible_labels": len(labels), "visible_digits_0_4": int((labels < 5).sum()),
                "effective_sample_size": weights_info["effective_sample_size"],
                "min_propensity": mask["pi_min"], "max_propensity": mask["pi_max"],
                **{f"visible_digit_{i}": int(n) for i, n in enumerate(mask["visible_class_counts"])}}
    return {"scores": scores, "by_class": by_class, "diagnostic": diagnostic, "mask": mask_row}


def interval_row(differences, metric):
    avg, sd, low, high = mean_ci(differences)
    signs = -1 if metric == "loss" else 1
    return {"metric": metric, "paired_masks": len(differences), "mean_delta": avg, "sd": sd,
            "ci95_low": low, "ci95_high": high, "improved_masks": sum(signs * d > 0 for d in differences)}


def write_results(out, cases):
    metrics = [row for case in cases for row in case["scores"]]
    final = [r for r in metrics if r["checkpoint"] == "same_budget"]
    summaries, comparisons, interactions = [], [], []
    for checkpoint in ("same_updates", "same_budget"):
        by_case = {(r["scenario"], r["method"], r["mask_seed"]): r
                   for r in metrics if r["checkpoint"] == checkpoint}
        deltas = {}
        for scenario in SCENARIOS:
            seeds = sorted({seed for case, _, seed in by_case if case == scenario})
            if not seeds:
                continue
            for method in METHODS:
                rows = [by_case[scenario, method, seed] for seed in seeds]
                measurements = (*METRICS, "gradient_examples", "training_seconds", "updates", "snapshot_refreshes")
                summaries.append({"scenario": scenario, "checkpoint": checkpoint, "method": method, "masks": len(seeds),
                                  **{key + "_mean": float(np.mean([r[key] for r in rows])) for key in measurements}})
            for method, baseline in COMPARISONS:
                for metric in METRICS:
                    paired = {seed: by_case[scenario, method, seed][metric] - by_case[scenario, baseline, seed][metric]
                              for seed in seeds}
                    deltas[scenario, method, baseline, metric] = paired
                    comparisons.append({"scenario": scenario, "checkpoint": checkpoint, "method": method,
                                        "comparator": baseline, **interval_row(list(paired.values()), metric)})
        for (scenario, method, baseline, metric), observed in deltas.items():
            mcar = deltas.get(("mcar", method, baseline, metric), {})
            paired_seeds = sorted(observed.keys() & mcar.keys())
            if scenario != "mcar" and paired_seeds:
                interaction = [observed[seed] - mcar[seed] for seed in paired_seeds]
                interactions.append({"scenario": scenario, "reference_scenario": "mcar", "checkpoint": checkpoint,
                                     "method": method, "comparator": baseline, **interval_row(interaction, metric)})

    write_csv(out / "final_metrics.csv", final)
    write_csv(out / "checkpoints.csv", metrics)
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "paired_comparisons.csv", comparisons)
    write_csv(out / "mechanism_interactions.csv", interactions)
    write_csv(out / "mask_diagnostics.csv", [case["mask"] for case in cases])
    write_csv(out / "gradient_diagnostics.csv", [case["diagnostic"] for case in cases])
    write_csv(out / "class_metrics.csv", [r for case in cases for r in case["by_class"]])


def run(args):
    seeds = args.mask_seeds or ([0] if args.smoke else [0, 1, 2, 3, 4])
    if min(seeds) < 0 or len(set(seeds)) != len(seeds) or args.threads < 1:
        raise ValueError("Mask seeds must be distinct and nonnegative, with positive thread count.")
    if len(set(args.scenarios)) != len(args.scenarios):
        raise ValueError("Scenarios must be distinct.")
    out, reference_path = args.out.resolve(), args.reference_run.resolve()
    if out == reference_path or reference_path in out.parents:
        raise ValueError("Choose an output directory outside the teacher reference.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    reference, cache_digest, images, labels, teacher, test_x, test_y, original_visible = read_reference(
        args.data_dir, reference_path,
    )
    if (reference["batch_size"], reference["keep_last_batch"], reference["label_n"], len(images)) != (256, False, 3000, 30000):
        raise ValueError("Use the v1.2 reference with 30,000 images, label budget 3,000 and batch size 256.")
    if args.smoke:
        protocol = Protocol(64, 1536, 8, 12, 128, 4, 6, 2, 3)
        images, labels, teacher = images[:2000], labels[:2000], teacher[:2000]
        test_x, test_y = test_x[:2000], test_y[:2000]
        original_visible = None
    else:
        protocol = Protocol(256, 281600, 400, 550, 1500, 11, 335, 5, 16)
    config = {"version": "mnist-missingness-1.0", "smoke": args.smoke,
              "primary_metric": "macro_f1_at_same_budget", "scenarios": args.scenarios, "mask_seeds": seeds,
              "optimizer": "adam", "adam_lr": reference["adam_lr"], "ppi_config": PPI_CONFIG["adam"],
              "weights": "oracle_inverse_propensity_scaled_by_realized_label_fraction",
              "reference_fingerprint": reference["fingerprint"], "dataset_sha256": reference["dataset_sha256"],
              "teacher_logits_sha256": cache_digest, "device": str(device), "threads": args.threads,
              "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
              **asdict(protocol)}
    data = (torch.from_numpy(images[:, None]), labels, teacher,
            (torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y)), original_visible)
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(out / ".run.lock"), timeout=0):
            guard = out / "run_config.json"
            if guard.exists() and json.loads(guard.read_text(encoding="utf-8")) != config:
                raise ValueError("The output has a different configuration. Use a new --out directory.")
            save_json(guard, config)
            cases = []
            for scenario in args.scenarios:
                for seed in seeds:
                    checkpoint = out / f"case_{scenario}_{seed}.json"
                    if checkpoint.exists():
                        case = json.loads(checkpoint.read_text(encoding="utf-8"))
                    else:
                        case = run_case(scenario, seed, reference, data, protocol, device, args.smoke)
                        save_json(checkpoint, case)
                    cases.append(case)
                    write_results(out, cases)
    except Timeout as error:
        raise SystemExit(f"Another experiment is writing to {out}.") from error
    print(f"Completed {len(cases)} scenario/mask pairs. Results: {out}", flush=True)

