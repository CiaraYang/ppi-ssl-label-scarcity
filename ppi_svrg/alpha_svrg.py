"""alpha-SVRG on the PPI pool term (Yin et al., "A Coefficient Makes SVRG Effective", ICLR 2025).

PPI-only direction:   g_sup(theta) + beta * (P_b(theta) - L_b(theta))
alpha-SVRG direction: g_sup(theta) + beta * (P_b(theta) - L_b(theta) - alpha_t * (P_b(snap) - A(snap)))

P_b: auxiliary (soft-distillation) gradient on the pool minibatch; L_b: the same on the labelled
minibatch; A(snap): auxiliary gradient at the snapshot on an anchor sample of the pool, refreshed
every ``refresh_interval`` updates. The control variate P_b(snap) - A(snap) uses the SAME pool
minibatch as P_b(theta).

alpha_t = 0 reproduces PPI-only exactly (same RNG streams, same batches). alpha_t = 1 is textbook
SVRG on the pool term. Note that the archived PPI-SVRG (``ipw_ppi_svrg`` in run_mnist_fair_ipw)
is a different estimator, g_sup + beta * (A(snap) - L_b(snap)), with no current-theta teacher term.

Schedules:
    constant c    alpha_t = c
    linear a0     alpha_t = a0 * (1 - (t - 1) / T), T = last update (Yin et al.'s linear decay)
    optimal       alpha_t = clip(Cov / Var, 0, 1), the variance-minimising coefficient
                  <P_b(theta), C> / |C|^2 with C = P_b(snap) - A(snap), tracked as exponential
                  moving averages over previous updates only (lagged, so the current batch never
                  sets its own coefficient); alpha_1 = 0.

Cost per update: labelled batch (shared by g_sup and L_b) + pool batch at theta + pool batch at the
snapshot = 3 x batch_size sample gradients, plus anchor_size at every refresh. The cost is counted
even when alpha_t = 0.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from ppi_svrg.mnar_core import weighted_auxiliary_loss, weighted_supervised_loss
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import (PPI_CONFIG, anchor_gradient, auxiliary_loss, capped_auxiliary_loss, make_optimizer,
                               ramp_strength)
from ppi_svrg.run_mnist_fair_ipw import shuffled_batches
from ppi_svrg.run_mnist_missingness import METRICS
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x

ANCHOR_STREAM = 5922  # PPI-only's pool stream (5921) is kept untouched
EMA_DECAY = 0.9


def work_schedule(protocol, last_step):
    work = [0]
    for step in range(1, last_step + 1):
        refresh = protocol.anchor_size if (step - 1) % protocol.refresh_interval == 0 else 0
        work.append(work[-1] + 3 * protocol.batch_size + refresh)
    return work


def schedule_value(schedule, step, last_step, ema):
    kind, value = schedule
    if kind == "constant":
        return float(value)
    if kind == "linear":
        return float(value) * (1 - (step - 1) / last_step)
    if kind == "optimal":
        num, den = ema
        return 0.0 if den <= 0 else float(np.clip(num / den, 0.0, 1.0))
    raise ValueError(f"Unknown alpha schedule {schedule}")


def fit_alpha(schedule, data, weights, test, protocol, reference, seed, device, checkpoints, labelled_kl_cap=None):
    """Train one student; return rows shaped like run_mnist_fair_ipw.fit rows."""
    images, teacher, positions, labels = data
    last_step = max(checkpoints.values())
    work = work_schedule(protocol, last_step)
    seed_everything(seed)
    model = StudentMLP().to(device)
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    unlabeled_fraction = 1 - len(labels) / len(images)
    labeled_batches = shuffled_batches(len(labels), protocol.batch_size, seed, 741)
    pool_batches = shuffled_batches(len(images), protocol.batch_size, seed, 5921)
    anchor_batches = shuffled_batches(len(images), protocol.anchor_size, seed, ANCHOR_STREAM)
    snapshot = anchor = None
    ema = [0.0, 0.0]
    alpha_sum = 0.0
    numbers, states = {}, {}
    wanted = set(checkpoints.values())
    elapsed, start = 0.0, time.perf_counter()
    model.train()
    for step in range(1, last_step + 1):
        if (step - 1) % protocol.refresh_interval == 0:
            if snapshot is None:
                snapshot = copy.deepcopy(model)
            else:
                snapshot.load_state_dict(model.state_dict())
            idx = next(anchor_batches)
            anchor = anchor_gradient(snapshot, images[idx], teacher[idx], temperature,
                                     reference["anchor_batch_size"], device)
        batch = next(labeled_batches)
        keys = positions[batch]
        x = to_x(images, keys, device)
        y_batch, w_batch = labels[batch].to(device), weights[batch].to(device)
        beta = ramp_strength(step - 1, protocol.ramp_updates, settings, unlabeled_fraction)
        alpha = schedule_value(schedule, step, last_step, ema)
        alpha_sum += alpha
        optimizer.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        pool_x, pool_teacher = to_x(images, pool, device), teacher[pool].to(device)
        params = tuple(model.parameters())
        # Same loss and same backward as PPI-only, so alpha = 0 is bit-identical to PPI-only.
        logits = model(x)
        loss = weighted_supervised_loss(logits, y_batch, w_batch)
        if labelled_kl_cap is None:
            labeled_aux = weighted_auxiliary_loss(logits, teacher[keys].to(device), temperature, w_batch)
        else:
            if not bool((w_batch == 1).all()):
                raise ValueError("The labelled KL cap is implemented for unit weights only.")
            labeled_aux = capped_auxiliary_loss(logits, teacher[keys].to(device), temperature, labelled_kl_cap)
        pool_aux = auxiliary_loss(model(pool_x), pool_teacher, temperature)
        if schedule[0] != "optimal":
            loss = loss + beta * (pool_aux - labeled_aux)
            loss.backward()
        else:
            # Same quantities split in two backward passes (no extra forward), so that P_b(theta)
            # is available for the coefficient estimate of LATER updates.
            rest = torch.autograd.grad(loss - beta * labeled_aux, params)
            pool_grad = torch.autograd.grad(pool_aux, params)
            for p, r, g in zip(params, rest, pool_grad):
                p.grad = r + beta * g
            loss = loss + beta * (pool_aux - labeled_aux)
        snap_aux = auxiliary_loss(snapshot(pool_x), pool_teacher, temperature)
        control = [h.detach() - a for h, a in
                   zip(torch.autograd.grad(snap_aux, tuple(snapshot.parameters())), anchor)]
        if schedule[0] == "optimal":
            num = sum(float((p * c).sum()) for p, c in zip(pool_grad, control))
            den = sum(float(c.square().sum()) for c in control)
            ema = [EMA_DECAY * ema[0] + (1 - EMA_DECAY) * num, EMA_DECAY * ema[1] + (1 - EMA_DECAY) * den]
        if alpha:
            for p, c in zip(params, control):
                p.grad.add_(c, alpha=-beta * alpha)
        if not np.isfinite(float(loss.detach())):
            raise FloatingPointError(f"Non-finite loss in alpha-SVRG {schedule}, seed {seed}, update {step}.")
        optimizer.step()
        if step in wanted:
            elapsed += time.perf_counter() - start
            numbers[step] = {"updates": step, "gradient_examples": work[step], "training_seconds": elapsed,
                             "snapshot_refreshes": (step - 1) // protocol.refresh_interval + 1,
                             "mean_alpha": alpha_sum / step, "alpha_now": alpha}
            states[step] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            start = time.perf_counter()
    rows = []
    for name, step in checkpoints.items():
        model.load_state_dict(states[step])
        metrics, _, _ = evaluate(model, *test, device, reference["eval_batch_size"])
        rows.append({"checkpoint": name, **numbers[step], **{k: metrics[k] for k in METRICS}})
    return rows
