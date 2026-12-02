"""Bounded PPI: cap the labelled-side KL in the rectifier so the PPI objective has a minimum.

Why: per labelled image the PPI loss is CE(p, y) - beta * T^2 * KL(q || p_T) + const. With soft
teacher targets q, the logit gradient on every class k != y tends to beta * T * q_k > 0 as the student
fits y, so the objective has no finite minimiser: the student keeps pushing the logits of the
teacher's classes down on labelled images, most of all where the teacher is wrong (q_k large). On
mask 100 the student's probability for the teacher's class on teacher-wrong labelled images fell to
0.002 and the mean logit norm grew to 110 (soft distillation: 30), and test accuracy fell with it.

Fix: replace KL(q || p_T) on the labelled side by min(KL, KL_CAP), so -beta*KD stops pushing once the
student already disagrees with the teacher by KL_CAP nats; the pool term is unchanged. KL_CAP = 1 was
chosen on development masks 200-203 (sweep in {0.5, 1, 2} labelled-only and {1, 2, 4} on both sides);
the study masks 100-119 are not used for the choice.
Cost per update equals PPI-only (256 labelled + 256 pool sample gradients).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import run_mnist_rectifier_diagnostic as diag
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, auxiliary_loss, capped_auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_fair_ipw import shuffled_batches
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER

KL_CAP = 1.0
CHECKPOINTS = (100, 200, 350, 500, 700, 884)
ARMS = ("soft_distill", "ppi_only", "ppi_bounded")
CONTRASTS = (("ppi_bounded", "ppi_only"), ("ppi_bounded", "soft_distill"), ("ppi_only", "soft_distill"))
initialize = base.initialize


@torch.no_grad()
def labelled_logit_norm(model, data, device):
    images, _, positions, _ = data
    return float(torch.cat([model(to_x(images, positions[s:s + diag.CHUNK], device)).norm(dim=-1)
                            for s in range(0, len(positions), diag.CHUNK)]).mean())


def train(arm, data, test, reference, seed, device, signal_ids):
    images, teacher, positions, labels = data
    protocol = fair.FAIR_PROTOCOL
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    unlabeled_fraction = 1 - len(labels) / len(images)
    weights = torch.ones(len(labels))
    labeled_batches = shuffled_batches(len(labels), protocol.batch_size, seed, 741)
    pool_batches = shuffled_batches(len(images), protocol.batch_size, seed, 5921)
    scores, signals = [], []
    model.train()
    for step in range(1, max(CHECKPOINTS) + 1):
        batch = next(labeled_batches)
        beta = ramp_strength(step - 1, protocol.ramp_updates, settings, unlabeled_fraction)
        optimizer.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        keys = positions[batch]
        logits = model(to_x(images, keys, device))
        y_batch, w_batch = labels[batch].to(device), weights[batch].to(device)
        loss = fair.weighted_supervised_loss(logits, y_batch, w_batch)
        if arm == "ppi_only":  # identical to fair.fit("ipw_ppi", ...) with unit weights
            labeled_aux = fair.weighted_auxiliary_loss(logits, teacher[keys].to(device), temperature, w_batch)
        elif arm == "ppi_bounded":
            labeled_aux = capped_auxiliary_loss(logits, teacher[keys].to(device), temperature, KL_CAP)
        else:  # identical to fair.fit("soft_distill", ...)
            labeled_aux = 0.0
        pool_aux = auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature)
        loss = loss + beta * (pool_aux - labeled_aux)
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(f"Non-finite loss in {arm}, seed {seed}, update {step}.")
        loss.backward()
        optimizer.step()
        if step % diag.SIGNAL_EVERY == 0:
            signals.append({"method": arm, "updates": step, "labelled_logit_norm": labelled_logit_norm(model, data, device),
                            **diag.signal(model, data, signal_ids, temperature, device)})
        if step in CHECKPOINTS:
            metrics, _, _ = evaluate(model, *test, device, reference["eval_batch_size"])
            scores.append({"method": arm, "checkpoint": f"step_{step}", "updates": step,
                           "gradient_examples": 2 * protocol.batch_size * step, **{k: metrics[k] for k in METRICS}})
            model.train()
    return scores, signals


def run_mask(root, scenario, seed):
    inputs = base.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, reference["label_n"], scenario, seed)
    visible = revealed[0]
    train_visible = visible[train_map[visible] >= 0]
    logits, _ = cf.cached_crossfit(root, scenario, seed, images, y, train_ids, train_visible, TEACHER["steps"], test)
    data, _, _, _ = fair.make_case(scenario, seed, images, logits, y, None, train_ids, train_map,
                                   reference["label_n"], "oracle", None, revealed_labels=revealed)
    unlabelled = np.setdiff1d(np.arange(len(data[0])), data[2].numpy())
    signal_ids = torch.from_numpy(np.sort(np.random.default_rng([seed, 4242]).choice(
        unlabelled, diag.SIGNAL_UNLABELED, replace=False)))
    tag = {"scenario": scenario, "mask_seed": seed}
    case = {"scores": [], "signals": []}
    for arm in ARMS:
        scores, signals = train(arm, data, test, reference, seed, torch.device("cpu"), signal_ids)
        case["scores"] += [{**tag, **r} for r in scores]
        case["signals"] += [{**tag, **r} for r in signals]
    return case


def write_results(out, cases, scenarios, seeds):
    scores = [r for c in cases for r in c["scores"]]
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "overfit_signal.csv", [r for c in cases for r in c["signals"]])
    lookup = {(r["scenario"], r["method"], r["updates"], r["mask_seed"]): r for r in scores}
    paired = []
    for scenario in scenarios:
        for step in CHECKPOINTS:
            for treated, control in CONTRASTS:
                for metric in METRICS:
                    diffs = [lookup[scenario, treated, step, s][metric] - lookup[scenario, control, step, s][metric]
                             for s in seeds]
                    paired.append({"scenario": scenario, "contrast": f"{treated}_vs_{control}", "updates": step,
                                   **interval_row(diffs, metric)})
    fair.write_csv(out / "paired_comparisons.csv", paired)


def run(args):
    quick = getattr(args, "quick", False)
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    scenarios = ("mnar_severe", "mcar")
    out = args.out / "bounded_ppi"
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-bounded-ppi-1", "crossfit": cf.CROSSFIT_VERSION, "quick": quick,
              "scenarios": list(scenarios), "mask_seeds": list(seeds), "checkpoints": list(CHECKPOINTS),
              "arms": list(ARMS), "kl_cap": KL_CAP, "kl_cap_chosen_on_masks": [200, 201, 202, 203],
              "python": platform.python_version(), "torch": str(torch.__version__)}
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        cases, pending = {}, {}
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"), initializer=initialize,
                                 initargs=(args.data_dir, args.reference_run, args.threads)) as pool:
            for scenario in scenarios:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pending[pool.submit(run_mask, args.out, scenario, seed)] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"bounded_ppi {scenario} mask {seed} complete ({len(cases)}/{2 * len(seeds)})", flush=True)
        write_results(out, [cases[s, m] for s in scenarios for m in seeds], scenarios, list(seeds))
    print(f"Saved bounded PPI results under {out}", flush=True)
