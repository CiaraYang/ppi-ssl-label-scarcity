"""Does the snapshot reduce gradient noise? Direct measurement on the bounded-PPI trajectory.

At theta_t (t in PROBE_STEPS, bounded PPI, unit weights) with a snapshot theta_{t-a} taken a updates
earlier (a in AGES), draw PROBE_DRAWS independent labelled and pool minibatches (256 each, the training
sampling scheme) and record, for each estimator of the full update direction, the mean over draws and
tr Cov of the minibatch estimate:
    ppi            beta P_b(theta) + r_b(theta)                         (bounded PPI)
    pool_svrg      ppi - beta (P_b(snap) - A(snap))                     (SVRG on the pool term, alpha = 1;
                                                                         A = exact pool mean, 24,000 images)
    labelled_svrg  ppi - (r_b(snap) - Rbar(snap))                       (SVRG on the rectifier;
                                                                         Rbar = exact over all visible labels)
    both           both corrections
All estimators have the same mean (checked: |mean - ppi mean|^2 is reported). Exact means use every image,
so this measures the estimator, not anchor subsampling. Probes use their own RNG and autograd.grad only.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_fair_ipw import shuffled_batches
from ppi_svrg.run_mnist_labelled_svrg import full_rectifier_grad, per_image
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER

PROBE_STEPS = (100, 200, 350, 500)
AGES = (1, 5, 11, 25, 50)
PROBE_DRAWS = 20
BATCH = 256
CHUNK = 2000
ESTIMATORS = ("ppi", "pool_svrg", "labelled_svrg", "both")
initialize = base.initialize


def flat(grads):
    return torch.cat([g.reshape(-1) for g in grads]).double()


def pool_mean_grad(model, images, teacher, temperature):
    params, total = tuple(model.parameters()), None
    n = len(images)
    for start in range(0, n, CHUNK):
        idx = torch.arange(start, min(n, start + CHUNK))
        g = flat(torch.autograd.grad(auxiliary_loss(model(to_x(images, idx, "cpu")), teacher[idx], temperature)
                                     * len(idx) / n, params))
        total = g if total is None else total + g
    return total


def components(model, data, lab, pool, beta, temperature, weights):
    images, teacher, positions, labels = data
    params = tuple(model.parameters())
    keys = positions[lab]
    ce, kd = per_image(model(to_x(images, keys, "cpu")), teacher[keys], labels[lab], temperature)
    rect = flat(torch.autograd.grad((weights[lab] * (ce - beta * kd)).mean(), params))
    pool_g = flat(torch.autograd.grad(auxiliary_loss(model(to_x(images, pool, "cpu")), teacher[pool], temperature), params))
    return rect, pool_g


def probe(model, snapshot, data, beta, temperature, weights, rng):
    images, teacher, positions, labels = data
    pool_bar = pool_mean_grad(snapshot, images, teacher, temperature)
    rect_bar = flat(full_rectifier_grad(snapshot, data, weights, temperature, beta))
    draws = {e: [] for e in ESTIMATORS}
    for _ in range(PROBE_DRAWS):
        lab = torch.from_numpy(rng.choice(len(labels), BATCH, replace=False))
        pool = torch.from_numpy(rng.choice(len(images), BATCH, replace=False))
        rect, pool_g = components(model, data, lab, pool, beta, temperature, weights)
        s_rect, s_pool = components(snapshot, data, lab, pool, beta, temperature, weights)
        ppi = beta * pool_g + rect
        pool_fix = beta * (s_pool - pool_bar)
        lab_fix = s_rect - rect_bar
        draws["ppi"].append(ppi)
        draws["pool_svrg"].append(ppi - pool_fix)
        draws["labelled_svrg"].append(ppi - lab_fix)
        draws["both"].append(ppi - pool_fix - lab_fix)
    out, ref_mean = {}, torch.stack(draws["ppi"]).mean(0)
    for e, vectors in draws.items():
        stack = torch.stack(vectors)
        mean = stack.mean(0)
        out[e] = {"tr_cov": float((stack - mean).square().sum(1).sum() / (len(vectors) - 1)),
                  "mean_sq_norm": float(mean.square().sum()),
                  "mean_gap_sq_to_ppi": float((mean - ref_mean).square().sum())}
    return out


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
    im, te, pos, lab = data
    n = len(lab)
    weights = torch.ones(n)
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    rho = 1 - n / len(im)
    seed_everything(seed)
    model = StudentMLP()
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    labeled_batches = shuffled_batches(n, BATCH, seed, 741)
    pool_batches = shuffled_batches(len(im), BATCH, seed, 5921)
    rng = np.random.default_rng([seed, 31415])
    history, rows = {}, []
    keep = {t - a for t in PROBE_STEPS for a in AGES}
    model.train()
    for step in range(1, max(PROBE_STEPS) + 1):
        if step - 1 in keep:
            history[step - 1] = copy.deepcopy(model)
        beta = ramp_strength(step - 1, fair.FAIR_PROTOCOL.ramp_updates, settings, rho)
        optimizer.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        batch = next(labeled_batches)
        (beta * auxiliary_loss(model(to_x(im, pool, "cpu")), te[pool], temperature)).backward()
        keys = pos[batch]
        ce, kd = per_image(model(to_x(im, keys, "cpu")), te[keys], lab[batch], temperature)
        (ce - beta * kd).mean().backward()
        optimizer.step()
        if step in PROBE_STEPS:
            beta_now = ramp_strength(step, fair.FAIR_PROTOCOL.ramp_updates, settings, rho)
            for age in AGES:
                for estimator, row in probe(model, history[step - age], data, beta_now, temperature, weights, rng).items():
                    rows.append({"scenario": scenario, "mask_seed": seed, "updates": step, "snapshot_age": age,
                                 "estimator": estimator, **row})
            model.train()
    return rows


def run(args):
    quick = getattr(args, "quick", False)
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    scenarios = ("mnar_severe", "mcar")
    out = args.out / "snapshot_variance"
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-snapshot-variance-1", "crossfit": cf.CROSSFIT_VERSION, "quick": quick,
              "scenarios": list(scenarios), "mask_seeds": list(seeds), "probe_steps": list(PROBE_STEPS),
              "ages": list(AGES), "draws": PROBE_DRAWS, "estimators": list(ESTIMATORS),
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
                print(f"snapshot_variance {scenario} mask {seed} complete ({len(cases)}/{2 * len(seeds)})", flush=True)
        rows = [r for s in scenarios for m in seeds for r in cases[s, m]]
        fair.write_csv(out / "probes.csv", rows)
    print(f"Saved snapshot variance probes under {out}", flush=True)
