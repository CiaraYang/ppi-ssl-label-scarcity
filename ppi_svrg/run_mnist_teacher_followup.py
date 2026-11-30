"""Follow-up to the teacher-quality study: can the PPI correction be rescued?

The teacher-quality study found that the PPI correction (ppi_only minus soft_distill) was
negative in 11 of 12 teacher x scenario cells. Two explanations are tested here on exactly the
same masks, splits, teachers, seeds and schedule:

1. Selection bias. Under severe MNAR the labelled rectifier is averaged over a set that is ~95%
   digits 5-9, so the unweighted correction is itself biased. Fix: inverse-probability weights
   (oracle Horvitz-Thompson propensities, an upper bound on what an estimated propensity can do)
   on every labelled term: ipw_supervised, ipw_soft_distill, ipw_ppi.
2. Over-trusting a weak teacher. The archived strength beta = 0.42 rho is the same for every
   teacher. Fix: a PPI++-style data-driven strength (Angelopoulos et al. 2023b),
       lambda = tr Cov(g_y, g_t) / ((1 + b/B) tr Var(g_t)),  clipped to [0, 1],
   where g_y and g_t are per-example gradients of the true-label and teacher losses, b is the
   labelled batch and B the pool batch. We use the gradients with respect to the student logits
   (softmax(z) - onehot(y) and T(softmax(z/T) - softmax(t/T))), which avoids per-example parameter
   gradients but ignores the network Jacobian. lambda is re-estimated on all visible training
   held-out labels every LAMBDA_EVERY updates and multiplies the archived 10% ramp. lambda uses
   the fixed validation labels (never the test set): on the training labels the student
   memorises y, which drives the in-sample covariance, and hence lambda, towards zero. These forward passes
   are not counted as gradient work, so tuned arms are compared at equal updates only.
   Arms: ppi_tuned, ipw_ppi_tuned.

Under MCAR the oracle weights are all one, so the IPW arms are skipped there.
Snapshot arms are not rerun; the snapshot question is answered in teacher_quality.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
import platform
import time

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import run_mnist_teacher_quality as tq
from ppi_svrg import snapshots
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.mnist_data import load_mnist
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_ppi_svrg import to_x

LAMBDA_EVERY = 25
# name: (fit mode, use IPW weights, tuned strength)
ARMS = {
    "supervised": ("ipw", False, False),
    "soft_distill": ("soft_distill", False, False),
    "ppi_only": ("ipw_ppi", False, False),
    "ppi_tuned": ("ipw_ppi", False, True),
    "ipw_supervised": ("ipw", True, False),
    "ipw_soft_distill": ("soft_distill", True, False),
    "ipw_ppi": ("ipw_ppi", True, False),
    "ipw_ppi_tuned": ("ipw_ppi", True, True),
}
CONTRASTS = (
    # (name, treatment, control)
    ("ppi_correction", "ppi_only", "soft_distill"),
    ("ipw_ppi_correction", "ipw_ppi", "ipw_soft_distill"),
    ("ipw_ppi_vs_ppi", "ipw_ppi", "ppi_only"),
    ("ipw_ppi_vs_soft_distill", "ipw_ppi", "soft_distill"),
    ("ipw_soft_vs_soft", "ipw_soft_distill", "soft_distill"),
    ("ipw_supervised_vs_supervised", "ipw_supervised", "supervised"),
    ("tuned_vs_fixed_ppi", "ppi_tuned", "ppi_only"),
    ("tuned_ppi_vs_soft_distill", "ppi_tuned", "soft_distill"),
    ("tuned_ppi_vs_supervised", "ppi_tuned", "supervised"),
    ("ipw_tuned_vs_ipw_fixed", "ipw_ppi_tuned", "ipw_ppi"),
    ("ipw_tuned_ppi_vs_soft_distill", "ipw_ppi_tuned", "soft_distill"),
    ("ipw_tuned_ppi_vs_ipw_supervised", "ipw_ppi_tuned", "ipw_supervised"),
)


class TunedStrength:
    """PPI++-style lambda from per-example logit gradients on the held-out validation labels."""

    def __init__(self, x, labels, teacher, weights, temperature, batch_size, pool_size, ramp_updates):
        self.x = x
        self.y = labels
        self.q = F.softmax(teacher / temperature, -1)
        self.w = weights.double() / weights.double().sum()
        self.temperature = temperature
        self.ratio = batch_size / pool_size
        self.ramp_updates = ramp_updates
        self.lam = None
        self.trace = []

    def estimate(self, model):
        was_training = model.training
        model.eval()
        with torch.no_grad():
            z = model(self.x)
        model.train(was_training)
        g_y = (F.softmax(z, -1) - F.one_hot(self.y, 10)).double()
        g_t = (self.temperature * (F.softmax(z / self.temperature, -1) - self.q)).double()
        w = self.w[:, None]
        c_y, c_t = g_y - (w * g_y).sum(0), g_t - (w * g_t).sum(0)
        cov = float((w * c_y * c_t).sum())
        var = float((w * c_t * c_t).sum())
        return float(np.clip(cov / ((1 + self.ratio) * var), 0.0, 1.0)) if var > 0 else 0.0

    def __call__(self, step, base_beta, model):
        if self.lam is None or (step - 1) % LAMBDA_EVERY == 0:
            self.lam = self.estimate(model)
            self.trace.append((step, self.lam))
        return self.lam * min(1.0, (step - 1) / max(1, self.ramp_updates))


def crossfit_cached(out, scenario, seed, images, y, train_visible, teacher_steps):
    path = out / "crossfit" / f"{scenario}_{seed}.pt"
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    logits, _, _ = tq.crossfit_logits(images, y, train_visible, seed, teacher_steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(logits, path)
    return logits


def run_mask(out, scenario, seed, teacher_names, steps, teacher_steps):
    inputs = tq.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, inputs["teachers"]["external_30000"], reference["label_n"], scenario, seed,
                               inputs["visible"])
    protocol = snapshots.sweep_plan(steps)[0]["ppi_only"].protocol
    points = {f"step_{s}": s for s in steps}
    temperature = fair.PPI_CONFIG["adam"]["temperature"]
    scores, lambdas, cache = [], [], {}
    for name in teacher_names:
        if name == tq.CROSSFIT:
            visible = revealed[0]
            logits = crossfit_cached(out, scenario, seed, images, y, visible[train_map[visible] >= 0], teacher_steps)
        else:
            logits = inputs["teachers"][name]
        data, ipw, validation, counts = fair.make_case(
            scenario, seed, images, logits, y, inputs["visible"], train_ids, train_map,
            reference["label_n"], "oracle", None, revealed_labels=revealed,
        )
        trivial = bool(torch.all(ipw == 1))
        val_ids = revealed[0][train_map[revealed[0]] < 0]
        val_x, val_y, val_w = validation
        assert torch.equal(val_y, torch.from_numpy(y[val_ids]))
        for arm_name, (mode, use_ipw, tuned) in ARMS.items():
            if use_ipw and trivial:
                continue  # MCAR: oracle weights are all one
            weights = ipw if use_ipw else torch.ones_like(ipw)
            ramp = protocol.ramp_updates * fair.PPI_CONFIG["adam"]["ramp_u"]  # same ramp as the fixed rule
            rule = (TunedStrength(val_x.float() / 255.0, val_y, logits[val_ids], val_w if use_ipw else torch.ones_like(val_w),
                                  temperature, protocol.batch_size, protocol.batch_size, ramp)
                    if tuned else None)
            if mode == "ipw" and (arm_name, use_ipw) in cache:
                rows = cache[arm_name, use_ipw]  # supervised arms never read the teacher
            else:
                rows, _, _ = fair.fit(mode, data, weights, validation, test, protocol, reference, seed,
                                      torch.device("cpu"), (), False, fixed_checkpoints=points, beta_rule=rule)
                if mode == "ipw":
                    cache[arm_name, use_ipw] = rows
            scores.extend({"scenario": scenario, "mask_seed": seed, "teacher": name, "method": arm_name, **row}
                          for row in rows)
            if rule is not None:
                lambdas.append({"scenario": scenario, "mask_seed": seed, "teacher": name, "method": arm_name,
                                "lambda_first": rule.trace[0][1], "lambda_mean": float(np.mean([v for _, v in rule.trace])),
                                "lambda_last": rule.trace[-1][1], "trace": rule.trace})
    return {"split": counts, "scores": scores, "lambdas": lambdas}


def write_results(out, cases, steps):
    scores = [row for case in cases for row in case["scores"]]
    lookup = {(r["scenario"], r["teacher"], r["method"], r["checkpoint"], r["mask_seed"]): r for r in scores}
    groups = sorted({(r["scenario"], r["teacher"]) for r in scores})
    summary, paired = [], []
    keys_out = (*METRICS, "updates", "training_seconds")
    for scenario, teacher in groups:
        mine = [r for r in scores if (r["scenario"], r["teacher"]) == (scenario, teacher)]
        seeds = sorted({r["mask_seed"] for r in mine})
        methods = sorted({r["method"] for r in mine})
        for method in methods:
            for step in steps:
                rows = [lookup[scenario, teacher, method, f"step_{step}", s] for s in seeds]
                summary.append({"scenario": scenario, "teacher": teacher, "method": method, "checkpoint": f"step_{step}",
                                "masks": len(seeds), **{k: float(np.mean([r[k] for r in rows])) for k in keys_out}})
        for name, treat, control in CONTRASTS:
            if treat not in methods or control not in methods:
                continue
            for step in steps:
                point = f"step_{step}"
                for metric in METRICS:
                    diffs = [lookup[scenario, teacher, treat, point, s][metric]
                             - lookup[scenario, teacher, control, point, s][metric] for s in seeds]
                    paired.append({"scenario": scenario, "teacher": teacher, "contrast": name, "horizon": step,
                                   **interval_row(diffs, metric)})
    lambdas = [{k: v for k, v in row.items() if k != "trace"} for case in cases for row in case["lambdas"]]
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "tuned_lambda.csv", lambdas)
    fair.write_csv(out / "split_counts.csv", [case["split"] for case in cases])


def run(args):
    quick = getattr(args, "quick", False)
    steps = (200,) if quick else tq.STEPS
    seeds = tq.MASK_SEEDS[:1] if quick else tq.MASK_SEEDS[:args.teacher_masks]
    teacher_steps = 60 if quick else tq.TEACHER["steps"]
    names = ("external_30000", "external_300", tq.CROSSFIT) if quick else (*tq.EXTERNAL, tq.CROSSFIT)
    teacher_dir = args.out / "teacher_quality"
    missing = [n for n in names if n not in (tq.CROSSFIT, "external_30000")
               and not (teacher_dir / "teachers" / f"{n}_logits_B.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"Run --study teacher first; missing teacher logits for {missing}.")
    out = args.out / "teacher_followup"
    out.mkdir(parents=True, exist_ok=True)
    design = {
        "version": "mnist-teacher-followup-2", "lambda_data": "validation labels", "quick": quick, "scenarios": list(tq.SCENARIOS),
        "mask_seeds": list(seeds), "teachers": list(names), "steps": list(steps),
        "arms": {k: list(v) for k, v in ARMS.items()}, "lambda_every": LAMBDA_EVERY,
        "ipw_source": "oracle", "teacher_training": {**tq.TEACHER, "steps": teacher_steps}, "folds": tq.FOLDS,
        "protocol": asdict(fair.FAIR_PROTOCOL), "python": platform.python_version(), "torch": str(torch.__version__),
    }
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        worker = (args.data_dir, args.reference_run, teacher_dir, args.threads, names)
        cases, pending = {}, {}
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"),
                                 initializer=tq.initialize, initargs=worker) as pool:
            for scenario in tq.SCENARIOS:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        future = pool.submit(run_mask, out, scenario, seed, names, steps, teacher_steps)
                        pending[future] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"teacher_followup {scenario} mask {seed} complete "
                      f"({len(cases)}/{len(tq.SCENARIOS) * len(seeds)})", flush=True)
        write_results(out, [cases[s, m] for s in tq.SCENARIOS for m in seeds], steps)
    print(f"Saved teacher follow-up results under {out}", flush=True)
