"""Pilot a population-class sensitivity set for PPI under class-only MNAR."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from multiprocessing import get_context
import platform
import time

from filelock import FileLock
import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import snapshots as reference_run
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_step_budget import FAIR_PROTOCOL, SPLIT_SEED


SEEDS = tuple(range(200, 212))
SCENARIO = "mnar_severe"
METHODS = ("ppi_only", "point_prior_ppi", "sensitivity_ppi")
UPDATES = 400
CHECKPOINT = f"step_{UPDATES}"
PROTOCOL = replace(FAIR_PROTOCOL, gradient_budget=2 * FAIR_PROTOCOL.batch_size * UPDATES)
N_CLASSES = 10
BOOTSTRAPS = 256
CENTRAL_FRACTION = .90
EMA_DECAY = .90
PILOT_METRICS = (*METRICS, "worst_mix_accuracy_pct")


def soft_mixture_fit(matrix, pool_mean, lower, initial):
    """Fit full-pool class shares using teacher moments and known label counts."""
    def objective(prior):
        error = matrix @ prior - pool_mean
        return float(error @ error), 2 * (matrix.T @ error)

    result = minimize(
        objective, initial, jac=True, method="SLSQP",
        bounds=[(value, 1.0) for value in lower],
        constraints=[{"type": "eq", "fun": lambda p: p.sum() - 1.0,
                      "jac": lambda p: np.ones_like(p)}],
        options={"ftol": 1e-12, "maxiter": 100},
    )
    prior = result.x
    if not result.success or np.any(prior < lower - 1e-8) or abs(prior.sum() - 1) > 1e-8:
        raise RuntimeError(f"Class-mixture fit failed: {result.message}")
    return prior


def fit_prior_scenarios(teacher, positions, labels, seed):
    """Resample observed labels within class, with the known teacher pool mean fixed."""
    scores = F.softmax(teacher.to(dtype=torch.float64), dim=1).numpy()
    observed = scores[positions.numpy()]
    groups = [observed[labels.numpy() == digit] for digit in range(N_CLASSES)]
    counts = np.array([len(group) for group in groups])
    if np.any(counts == 0):
        raise ValueError("Class-only correction requires at least one visible label in every class.")
    if not np.isfinite(scores).all() or len(positions) >= len(teacher):
        raise ValueError("The pilot requires finite frozen teacher scores and a partly labeled pool.")
    lower = counts / len(scores)
    visible_prior = counts / counts.sum()
    pool_mean = scores.mean(axis=0)
    matrix = np.column_stack([group.mean(axis=0) for group in groups])
    point = soft_mixture_fit(matrix, pool_mean, lower, visible_prior)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 6824]))
    sample_means = [
        group[rng.integers(len(group), size=(BOOTSTRAPS, len(group)))].mean(axis=1)
        for group in groups
    ]
    bootstrap = np.array([
        soft_mixture_fit(np.column_stack([means[b] for means in sample_means]), pool_mean, lower, point)
        for b in range(BOOTSTRAPS)
    ])
    closest = np.argsort(np.square(bootstrap - point).sum(axis=1), kind="stable")
    keep = int(np.ceil(CENTRAL_FRACTION * BOOTSTRAPS))
    priors = np.vstack((point, bootstrap[closest[:keep]]))
    return point, visible_prior, priors, float(np.linalg.norm(matrix @ point - pool_mean))


class SensitivityWeights:
    """Choose a plausible worst prior using preceding batches' class-mean losses."""

    def __init__(self, priors, visible_prior):
        self.priors = torch.as_tensor(priors, dtype=torch.float64)
        self.visible_prior = torch.as_tensor(visible_prior, dtype=torch.float64)
        self.true_ce = torch.zeros(N_CLASSES, dtype=torch.float64)
        self.teacher_kl = torch.zeros_like(self.true_ce)
        self.seen = torch.zeros(N_CLASSES, dtype=torch.bool)
        self.prior_sum = torch.zeros_like(self.true_ce)
        self.updates = 0

    def weights(self, labels, beta):
        residuals = self.true_ce - beta * self.teacher_kl
        index = int((self.priors @ residuals).argmax()) if self.seen.all() else 0
        prior = self.priors[index]
        self.prior_sum += prior
        self.updates += 1
        return (prior / self.visible_prior)[labels].float()

    @torch.no_grad()
    def observe(self, student_logits, labels, teacher_logits, temperature):
        true_ce = F.cross_entropy(student_logits, labels, reduction="none")
        # Subtract teacher entropy in the prior-selection objective. It has no
        # student gradient, but otherwise shifts which class mixture is worst.
        teacher_kl = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.log_softmax(teacher_logits / temperature, dim=1),
            reduction="none", log_target=True,
        ).sum(dim=1) * temperature**2
        counts = torch.bincount(labels, minlength=N_CLASSES)
        present = counts > 0
        for running, values in ((self.true_ce, true_ce), (self.teacher_kl, teacher_kl)):
            means = torch.bincount(labels, weights=values.double(), minlength=N_CLASSES) / counts.clamp_min(1)
            keep = torch.where(self.seen, EMA_DECAY * running + (1 - EMA_DECAY) * means, means)
            running[present] = keep[present]
        self.seen |= present

    def mean_prior(self):
        return (self.prior_sum / self.updates).numpy()


def revealed_data(seed):
    images, teacher, full_labels, original_visible, train_ids, train_map, budget, _, _ = reference_run.inputs["case"]
    # Only the simulator sees the hidden labels and annotation propensities.
    revealed, _, _ = simulate_labels(full_labels, teacher, budget, SCENARIO, seed, original_visible)
    revealed_train = train_map[revealed] >= 0
    train_revealed, val_revealed = revealed[revealed_train], revealed[~revealed_train]
    if len(train_revealed) < PROTOCOL.batch_size or not len(val_revealed):
        raise ValueError(f"Mask {seed} has too few visible labels for the fixed split.")
    data = (images[train_ids], teacher[train_ids], torch.from_numpy(train_map[train_revealed]),
            torch.from_numpy(full_labels[train_revealed]))
    validation = (images[val_revealed], torch.from_numpy(full_labels[val_revealed]), torch.ones(len(val_revealed)))
    return data, validation, train_revealed, val_revealed


def run_mask(seed, _):
    data, validation, train_revealed, val_revealed = revealed_data(seed)
    start = time.perf_counter()
    point, visible, priors, moment_error = fit_prior_scenarios(data[1], data[2], data[3], seed)
    estimation_seconds = time.perf_counter() - start
    policy = SensitivityWeights(priors, visible)
    scores, recalls = [], []
    for method in METHODS:
        weights = torch.as_tensor((point / visible)[data[3].numpy()], dtype=torch.float32)
        if method != "point_prior_ppi":
            weights = torch.ones_like(weights)
        results, _, _ = fair.fit(
            "ipw_ppi", data, weights, validation, reference_run.inputs["test"], PROTOCOL,
            reference_run.inputs["reference"], seed, torch.device("cpu"), (), False,
            fixed_checkpoints={CHECKPOINT: UPDATES},
            class_reweighting=policy if method == "sensitivity_ppi" else None,
            include_class_recall=True,
        )
        row, = results
        recall = np.array(row.pop("class_recall"))
        row["validation_visible_ce"] = row.pop("validation_ipw_loss")
        scores.append({"mask_seed": seed, "method": method, **row,
                       "worst_mix_accuracy_pct": float(100 * np.min(priors @ recall)),
                       "prior_estimation_seconds": estimation_seconds if method != "ppi_only" else 0.0})
        recalls.extend({"mask_seed": seed, "method": method, "digit": digit, "recall_pct": float(100 * value)}
                       for digit, value in enumerate(recall))

    # Hidden pool labels are read again only after training and scoring, to audit the prior.
    _, _, full_labels, _, train_ids, *_ = reference_run.inputs["case"]
    true_prior = np.bincount(full_labels[train_ids], minlength=N_CLASSES) / len(train_ids)
    mean_selected = policy.mean_prior()
    priors_by_class = [
        {"mask_seed": seed, "digit": digit, "labeled_count": int((data[3] == digit).sum()),
         "visible_prior": float(visible[digit]), "point_prior": float(point[digit]),
         "min_scenario_prior": float(priors[:, digit].min()), "max_scenario_prior": float(priors[:, digit].max()),
         "mean_selected_prior": float(mean_selected[digit]), "true_prior_audit_only": float(true_prior[digit])}
        for digit in range(N_CLASSES)
    ]
    low_scenarios = priors[:, :5].sum(1)
    audit = {
        "mask_seed": seed, "train_labels": len(train_revealed), "validation_labels": len(val_revealed),
        "train_labels_0_4": int((data[3] < 5).sum()), "train_labels_id_sha256": fair.id_digest(train_revealed),
        "validation_labels_id_sha256": fair.id_digest(val_revealed),
        "visible_prior_0_4": float(visible[:5].sum()), "point_prior_0_4": float(point[:5].sum()),
        "scenario_min_prior_0_4": float(low_scenarios.min()), "scenario_max_prior_0_4": float(low_scenarios.max()),
        "mean_selected_prior_0_4": float(mean_selected[:5].sum()), "true_prior_0_4_audit_only": float(true_prior[:5].sum()),
        "point_prior_l1_error_audit_only": float(np.abs(point - true_prior).sum()),
        "visible_prior_l1_error_audit_only": float(np.abs(visible - true_prior).sum()),
        "moment_match_error_l2": moment_error, "candidate_priors": len(priors),
    }
    return {"scores": scores, "class_recall": recalls, "audit": audit, "priors": priors_by_class,
            "candidate_priors": priors.tolist()}


def write_results(out, cases):
    scores = [row for case in cases for row in case["scores"]]
    measurements = (*PILOT_METRICS, "updates", "gradient_examples", "training_seconds", "prior_estimation_seconds")
    summary = []
    for method in METHODS:
        rows = [row for row in scores if row["method"] == method]
        summary.append({"method": method, "masks": len(rows),
                        **{f"{key}_mean": float(np.mean([row[key] for row in rows])) for key in measurements}})
    lookup = {(row["mask_seed"], row["method"]): row for row in scores}
    paired = []
    for method, baseline in (("point_prior_ppi", "ppi_only"), ("sensitivity_ppi", "ppi_only"),
                             ("sensitivity_ppi", "point_prior_ppi")):
        for metric in PILOT_METRICS:
            deltas = [lookup[seed, method][metric] - lookup[seed, baseline][metric]
                      for seed in (case["audit"]["mask_seed"] for case in cases)]
            paired.append({"method": method, "baseline": baseline, **interval_row(deltas, metric)})
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "checkpoints.csv", scores)
    fair.write_csv(out / "recall_by_class.csv", [row for case in cases for row in case["class_recall"]])
    fair.write_csv(out / "prior_audit.csv", [case["audit"] for case in cases])
    fair.write_csv(out / "prior_by_class.csv", [row for case in cases for row in case["priors"]])


def run(args):
    seeds = sorted(set(args.seeds))
    if min(args.jobs, args.threads) < 1 or seeds[0] < 0:
        raise ValueError("Use positive thread counts and nonnegative mask seeds.")
    out, ref = args.out.resolve(), args.reference_run.resolve()
    if out == ref or ref in out.parents:
        raise ValueError("Use an output directory outside the teacher reference.")
    worker_args = (args.data_dir.resolve(), ref, args.threads)
    reference_run.initialize(*worker_args)
    if args.check_only:
        data, _, _, _ = revealed_data(seeds[0])
        point, _, priors, _ = fit_prior_scenarios(data[1], data[2], data[3], seeds[0])
        print(f"Reference, visible labels and {len(priors)} prior scenarios verified. "
              f"Estimated share of 0–4: {point[:5].sum():.4f}")
        return
    study = {
        "version": "mnist-mnar-sensitivity-1.0", "scenario": SCENARIO, "mask_seeds": seeds,
        "updates": UPDATES, "sample_gradients_per_arm": PROTOCOL.gradient_budget,
        "batch_size": PROTOCOL.batch_size, "ramp_updates": PROTOCOL.ramp_updates, "split_seed": SPLIT_SEED,
        "methods": list(METHODS), "class_mixture": "least squares matching frozen teacher soft probabilities",
        "bootstrap_draws": BOOTSTRAPS, "bootstrap_central_fraction_by_l2_distance": CENTRAL_FRACTION,
        "prior_set_scope": "empirical sensitivity scenarios, not a calibrated confidence region",
        "prior_choice": "maximize preceding EMA of class (cross-entropy minus ramped teacher KL)",
        "residual_ema_decay": EMA_DECAY, "metrics": list(PILOT_METRICS),
        "primary_contrast": ["sensitivity_ppi", "point_prior_ppi"],
        "primary_endpoints": ["accuracy_pct", "low_group_recall_pct"],
        "test_scoring": "fixed 400 steps; paired nominal 95% t intervals across masks; shared official test set",
        "simulation_truth": "hidden labels generate masks and audit class shares after training; propensities are unused",
        "reference_fingerprint": reference_run.inputs["reference"]["fingerprint"],
        "teacher_logits_sha256": reference_run.inputs["teacher_logits_sha256"],
        "train_pool_id_sha256": reference_run.inputs["train_pool_id_sha256"],
        "validation_pool_id_sha256": reference_run.inputs["validation_pool_id_sha256"],
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "jobs": args.jobs, "threads": args.threads,
    }
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".run.lock"), timeout=0):
        manifest = out / "study_design.json"
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != study:
            raise ValueError("Use a different output directory for a different study design.")
        if not manifest.is_file():
            fair.save_json(manifest, study)
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"),
                                 initializer=reference_run.initialize, initargs=worker_args) as pool:
            cases = reference_run.collect(pool, out, "sensitivity", seeds, run_case=run_mask)
        write_results(out, cases)
    print(f"Finished the class-prior sensitivity pilot. Results: {out}", flush=True)

