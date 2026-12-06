"""Does a snapshot reduce gradient noise on the MLP? Direct measurement along the bounded-PPI trajectory.

At theta_t (t in PROBE_STEPS, bounded PPI at the tuned learning rate) with a snapshot taken AGE updates earlier,
draw DRAWS independent labelled and pool minibatches (256 each) and compare tr Cov of the minibatch update
direction for:
    ppi            beta P_b(theta) + r_b(theta)
    pool_svrg      ppi - beta (P_b(snap) - P(snap))          exact pool mean P over all 60,000 images
    labelled_svrg  ppi - (r_b(snap) - R(snap))               exact rectifier R over all training labels
    both           both corrections
All four have the same mean; the reported number is tr Cov relative to ppi.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import torch

from ppi_mnar import core as C
from ppi_mnar import mlp

PROBE_STEPS = (100, 200, 350, 500)
AGE = mlp.REFRESH
DRAWS = 20
ESTIMATORS = ("ppi", "pool_svrg", "labelled_svrg", "both")


def flat(gs):
    return torch.cat([g.reshape(-1) for g in gs]).double()


def pool_mean(model, images, teacher, chunk=4000):
    params, total, n = tuple(model.parameters()), None, len(images)
    for s in range(0, n, chunk):
        idx = torch.arange(s, min(n, s + chunk))
        g = flat(torch.autograd.grad(C.kd(model(C.to_x(images, idx)), teacher[idx]) * len(idx) / n, params))
        total = g if total is None else total + g
    return total


def parts(model, images, teacher, positions, labels, lab, pool, beta):
    params = tuple(model.parameters())
    keys = positions[lab]
    ce, kdc = C.per_image(model(C.to_x(images, keys)), teacher[keys], labels[lab])
    rect = flat(torch.autograd.grad((ce - beta * kdc).mean(), params))
    pool_g = flat(torch.autograd.grad(C.kd(model(C.to_x(images, pool)), teacher[pool]), params))
    return rect, pool_g


def probe_mask(scenario, seed, lr):
    C.configure_threads(1)
    case = C.mask_case(scenario, seed)
    images, teacher = case["images"], case["teacher"]
    positions, labels = torch.from_numpy(case["train"]), torch.from_numpy(case["labels"][case["train"]])
    n, n_pool = len(labels), len(images)
    model = C.new_student(seed)
    opt = C.adam(model, C.BASE_LR * lr)
    lab_batches = C.shuffled_batches(n, C.BATCH, seed, 741)
    pool_batches = C.shuffled_batches(n_pool, C.BATCH, seed, 5921)
    rng = np.random.default_rng([seed, 31415])
    history, rows = {}, []
    for step in range(1, max(PROBE_STEPS) + 1):
        if step - 1 in {t - AGE for t in PROBE_STEPS}:
            history[step - 1] = copy.deepcopy(model)
        beta = C.beta_at(step - 1, n, n_pool)
        opt.zero_grad(set_to_none=True)
        pool, batch = next(pool_batches), next(lab_batches)
        keys = positions[batch]
        ce, kdc = C.per_image(model(C.to_x(images, keys)), teacher[keys], labels[batch])
        ((ce - beta * kdc).mean() + beta * C.kd(model(C.to_x(images, pool)), teacher[pool])).backward()
        opt.step()
        if step in PROBE_STEPS:
            b = C.beta_at(step, n, n_pool)
            snap = history[step - AGE]
            p_bar = pool_mean(snap, images, teacher)
            r_bar = flat(mlp.full_rectifier(snap, images, teacher, positions, labels, b))
            draws = {e: [] for e in ESTIMATORS}
            for _ in range(DRAWS):
                lab = torch.from_numpy(rng.choice(n, C.BATCH, replace=False))
                pl = torch.from_numpy(rng.choice(n_pool, C.BATCH, replace=False))
                r, pg = parts(model, images, teacher, positions, labels, lab, pl, b)
                rs, ps = parts(snap, images, teacher, positions, labels, lab, pl, b)
                base = b * pg + r
                draws["ppi"].append(base)
                draws["pool_svrg"].append(base - b * (ps - p_bar))
                draws["labelled_svrg"].append(base - (rs - r_bar))
                draws["both"].append(base - b * (ps - p_bar) - (rs - r_bar))
            tr = {e: float((torch.stack(v) - torch.stack(v).mean(0)).square().sum() / (DRAWS - 1)) for e, v in draws.items()}
            rows += [{"scenario": scenario, "seed": seed, "updates": step, "estimator": e,
                      "tr_cov": tr[e], "ratio_to_ppi": tr[e] / tr["ppi"]} for e in ESTIMATORS]
            model.train()
    return rows


def run(jobs_n=8):
    chosen = json.loads((C.RESULTS_DIR / "mlp_tune" / "chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    rows = [r for chunk in mlp.run_parallel(probe_mask, [(s, m) for s in C.SCENARIOS for m in C.STUDY_MASKS],
                                            C.CACHE_DIR / "noise", jobs_n,
                                            lambda s, m, cached: None if cached else (chosen["ppi"],),
                                            {"probe_steps": PROBE_STEPS, "age": AGE, "draws": DRAWS, "ppi_lr": chosen["ppi"]})
            for r in chunk]
    out = C.RESULTS_DIR / "noise"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "probes.csv", index=False)
