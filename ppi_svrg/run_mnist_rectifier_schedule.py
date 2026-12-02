"""Does the PPI rectifier's late-training overfitting cause PPI-only to fall behind soft distillation?

Follow-up to run_mnist_rectifier_diagnostic.py (same masks, same OOF cross-fit teacher logits).
Every arm uses the update
    CE(labelled batch) + beta * (KD(pool batch) - kappa_t * KD(rectifier batch))
with PPI-only's beta ramp, init, optimiser and minibatch streams:
    soft_distill   kappa = 0                                   (control)
    ppi_only       kappa = 1                                   (control)
    kappa_linear   kappa_t = max(0, 1 - (t - 1) / KAPPA_HORIZON), fixed a priori
    kappa_monitor  kappa = 1 until the KD gap (labelled minus unlabelled pool images with the same
                   teacher-predicted class; training data only, no test labels) is > 0 at a check
                   every SIGNAL_EVERY updates, then kappa = 0
(A sample-split arm -- CE on half A, -beta*KD on half B -- is still implemented as "split" but is not
run: on mask 100 it fell to 61% at 884 updates, because -beta*KD with no CE on the same points pushes
the student away from the teacher without bound.)
All arms are compared at equal updates (200/350/500/884) against PPI-only and soft distillation.
kappa_linear and kappa_monitor cost the same sample gradients as PPI-only (the monitor adds
forward passes only).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import run_mnist_rectifier_diagnostic as diag
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_fair_ipw import shuffled_batches
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER

CHECKPOINTS = diag.CHECKPOINTS
SIGNAL_EVERY = diag.SIGNAL_EVERY
KAPPA_HORIZON = 500
ARMS = ("soft_distill", "ppi_only", "kappa_linear", "kappa_monitor")
TREATED = ("kappa_linear", "kappa_monitor")
CONTROLS = {"ppi": "ppi_only", "distill": "soft_distill"}
SPLIT_STREAM = 31337
initialize = base.initialize


def train(arm, data, test, reference, seed, device, signal_ids):
    images, teacher, positions, labels = data
    protocol = fair.FAIR_PROTOCOL
    batch_size = protocol.batch_size
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    unlabeled_fraction = 1 - len(labels) / len(images)
    weights = torch.ones(len(labels))
    if arm == "split":
        order = np.random.default_rng([seed, SPLIT_STREAM]).permutation(len(labels))
        half_a, half_b = torch.from_numpy(order[: len(order) // 2]), torch.from_numpy(order[len(order) // 2:])
        ce_batches = shuffled_batches(len(half_a), batch_size, seed, 741)
        kd_batches = shuffled_batches(len(half_b), batch_size, seed, 742)
    else:
        labeled_batches = shuffled_batches(len(labels), batch_size, seed, 741)
    pool_batches = shuffled_batches(len(images), batch_size, seed, 5921)
    kappa, switched_at, signals, scores, gradients = 1.0, None, [], [], 0

    def check(step):
        nonlocal kappa, switched_at
        if step % SIGNAL_EVERY == 0 or step in CHECKPOINTS:
            s = diag.signal(model, data, signal_ids, temperature, device)
            signals.append({"method": arm, "updates": step, "kappa": kappa, **s})
            if arm == "kappa_monitor" and switched_at is None and step > 0 and s["kd_gap_same_teacher_class"] > 0:
                kappa, switched_at = 0.0, step

    check(0)
    model.train()
    for step in range(1, max(CHECKPOINTS) + 1):
        beta = ramp_strength(step - 1, protocol.ramp_updates, settings, unlabeled_fraction)
        if arm == "soft_distill":
            kappa = 0.0
        elif arm == "kappa_linear":
            kappa = max(0.0, 1 - (step - 1) / KAPPA_HORIZON)
        optimizer.zero_grad(set_to_none=True)
        if arm == "split":
            ce_idx, kd_idx = half_a[next(ce_batches)], half_b[next(kd_batches)]
        else:
            ce_idx = kd_idx = next(labeled_batches)
        pool = next(pool_batches)
        keys = positions[ce_idx]
        logits = model(to_x(images, keys, device))
        y_batch, w_batch = labels[ce_idx].to(device), weights[ce_idx].to(device)
        loss = fair.weighted_supervised_loss(logits, y_batch, w_batch)
        if arm == "split":
            kd_keys = positions[kd_idx]
            kd_logits = model(to_x(images, kd_keys, device))
            labeled_aux = fair.weighted_auxiliary_loss(kd_logits, teacher[kd_keys].to(device), temperature,
                                                       weights[kd_idx].to(device))
            gradients += 3 * batch_size
        elif kappa > 0:
            labeled_aux = fair.weighted_auxiliary_loss(logits, teacher[keys].to(device), temperature, w_batch)
            gradients += 2 * batch_size
        else:  # soft distillation: identical to fair.fit("soft_distill", ...)
            labeled_aux = 0.0
            gradients += 2 * batch_size
        pool_aux = auxiliary_loss(model(to_x(images, pool, device)), teacher[pool].to(device), temperature)
        loss = loss + beta * (pool_aux - kappa * labeled_aux) if kappa != 1.0 else loss + beta * (pool_aux - labeled_aux)
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(f"Non-finite loss in {arm}, seed {seed}, update {step}.")
        loss.backward()
        optimizer.step()
        check(step)
        if step in CHECKPOINTS:
            metrics, _, _ = evaluate(model, *test, device, reference["eval_batch_size"])
            scores.append({"method": arm, "checkpoint": f"step_{step}", "updates": step, "gradient_examples": gradients,
                           "kappa_now": kappa, "monitor_switch_step": switched_at if switched_at is not None else "",
                           **{k: metrics[k] for k in METRICS}})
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
    signals = [r for c in cases for r in c["signals"]]
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "overfit_signal.csv", signals)
    lookup = {(r["scenario"], r["method"], r["updates"], r["mask_seed"]): r for r in scores}
    paired = []
    for scenario in scenarios:
        for step in CHECKPOINTS:
            pairs = [(f"{a}_vs_{short}", a, c) for a in TREATED for short, c in CONTROLS.items()]
            pairs.append(("ppi_vs_distill", "ppi_only", "soft_distill"))
            for name, treated, control in pairs:
                for metric in METRICS:
                    diffs = [lookup[scenario, treated, step, s][metric] - lookup[scenario, control, step, s][metric]
                             for s in seeds]
                    paired.append({"scenario": scenario, "contrast": name, "updates": step, **interval_row(diffs, metric)})
    fair.write_csv(out / "paired_comparisons.csv", paired)


def run(args):
    quick = getattr(args, "quick", False)
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    scenarios = ("mnar_severe", "mcar")
    out = args.out / "rectifier_schedule"
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-rectifier-schedule-1", "crossfit": cf.CROSSFIT_VERSION, "quick": quick,
              "scenarios": list(scenarios), "mask_seeds": list(seeds), "checkpoints": list(CHECKPOINTS),
              "arms": list(ARMS), "kappa_horizon": KAPPA_HORIZON, "signal_every": SIGNAL_EVERY,
              "monitor_rule": "kappa=0 after first check with kd_gap_same_teacher_class > 0",
              "split_stream": SPLIT_STREAM, "python": platform.python_version(), "torch": str(torch.__version__)}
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
                print(f"rectifier_schedule {scenario} mask {seed} complete ({len(cases)}/{2 * len(seeds)})", flush=True)
        write_results(out, [cases[s, m] for s in scenarios for m in seeds], scenarios, list(seeds))
    print(f"Saved rectifier schedule results under {out}", flush=True)
