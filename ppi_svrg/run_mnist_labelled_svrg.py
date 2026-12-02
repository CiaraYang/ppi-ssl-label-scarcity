"""GYX's snapshot question, with the snapshot on the term that carries the variance.

Base: bounded PPI (run_mnist_bounded_ppi.py), with optional class weights on the labelled term:
    g = beta * P_b(theta) + r_b(theta),   r_b = mean_b w_i [grad CE_i - beta * grad KDcap_i]
Labelled-side SVRG: every REFRESH updates take a snapshot and compute the FULL weighted rectifier
over all visible labels (about 2,400 images, so the anchor is cheap); each update then uses
    g = beta * P_b(theta) + r_b(theta) - (r_b(snap) - Rbar(snap))
on the SAME labelled minibatch. Both snapshot terms use beta at the last refresh (beta_r), so the
control r_b(snap; beta_r) - Rbar(snap; beta_r) has mean zero exactly; beta is constant after the ramp
(update 55), so afterwards beta_r = beta. Each snapshot term is ONE backward pass, so the sample-gradient
count below (3 x batch per update + n_labels per refresh) is also the number of per-image backward passes.

Why here: with the rectifier bounded, averaging it over ALL labels each update (no labelled sampling
noise) beats the 256-image minibatch on development masks 200-203 (+0.2 to +0.7 pp), more so with
class weights (0-4 labels carry weights ~18x those of 5-9). The pool term showed no such room.
REFRESH = 11 (vs 40) and alpha = 1 were chosen on development masks 200-203 by IPW-weighted accuracy on the
visible VALIDATION labels (mean over updates 200/350/500, MNAR and MCAR); test images were not used.

Regimes (all severe MNAR unless named):
    unit       unit weights (as in the other cross-fit studies)
    bbse       estimated label-shift weights w(y) = p_pool(y) / p_lab(y): p_pool by black-box shift
               estimation from the OOF teacher (confusion matrix on visible labels, prediction
               frequencies on the pool); normalised to mean 1. No simulator information.
    mcar_unit  MCAR masks, unit weights
Arms: soft_distill (same weights on CE), ppi (bounded PPI), lsvrg, full_rectifier (upper bound for
any labelled-side variance reduction; same-updates only). Controls are evaluated every 25 updates
up to the largest matched budget; the same-budget control is the last checkpoint whose cumulative
sample gradients do not exceed the snapshot arm's (anchor refreshes counted).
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
from torch.nn import functional as F

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_bounded_ppi import KL_CAP
from ppi_svrg.run_mnist_fair_ipw import shuffled_batches
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER

STEPS = (200, 350, 500)
REFRESH = 11
EVERY = 25
CHUNK = 800
BATCH = 256
REGIMES = {"unit": ("mnar_severe", "unit"), "bbse": ("mnar_severe", "bbse"), "mcar_unit": ("mcar", "unit")}
TREATED = ("lsvrg", "full_rectifier")
BUDGETED = ("lsvrg",)
CONTROLS = {"ppi": "ppi", "distill": "soft_distill"}
initialize = base.initialize


def bbse_weights(teacher, positions, labels):
    """Label-shift weights from black-box shift estimation with the OOF teacher (mean one)."""
    predicted = teacher[positions].argmax(-1).numpy()
    y = labels.numpy()
    confusion = np.zeros((10, 10))
    for j in range(10):
        confusion[:, j] = np.bincount(predicted[y == j], minlength=10) / max(1, int((y == j).sum()))
    pool_predictions = np.bincount(teacher.argmax(-1).numpy(), minlength=10) / len(teacher)
    prior = np.clip(np.linalg.lstsq(confusion, pool_predictions, rcond=None)[0], 1e-6, None)
    prior /= prior.sum()
    weights = (prior / (np.bincount(y, minlength=10) / len(y)))[y]
    return torch.tensor(weights / weights.mean(), dtype=torch.float32), prior


def per_image(logits, teacher, labels, temperature):
    """Per-image CE and capped KD (same arithmetic as ppi_core.capped_auxiliary_loss)."""
    q = F.softmax(teacher.detach() / temperature, -1)
    log_p = F.log_softmax(logits / temperature, -1)
    entropy = -(q * torch.log(q.clamp_min(1e-12))).sum(-1)
    kl = -(q * log_p).sum(-1) - entropy
    return F.cross_entropy(logits, labels, reduction="none"), (kl.clamp_max(KL_CAP) + entropy) * temperature**2


def full_rectifier_grad(model, data, weights, temperature, beta):
    """Full weighted rectifier gradient over all visible labels, one backward pass per image."""
    images, teacher, positions, labels = data
    n, params = len(labels), tuple(model.parameters())
    total = [torch.zeros_like(p) for p in params]
    for start in range(0, n, CHUNK):
        keys = positions[start:start + CHUNK]
        ce, kd = per_image(model(to_x(images, keys, "cpu")), teacher[keys], labels[start:start + CHUNK], temperature)
        part = (weights[start:start + CHUNK] * (ce - beta * kd)).sum() / n
        for acc, g in zip(total, torch.autograd.grad(part, params)):
            acc += g
    return total


@torch.no_grad()
def validation_accuracy(model, validation):
    """IPW-weighted accuracy on the visible validation labels (model selection; never the test set)."""
    images, labels, weights = validation
    model.eval()
    correct = torch.cat([(model(to_x(images, torch.arange(s, min(len(labels), s + 2000)), "cpu")).argmax(-1)
                          == labels[s:s + 2000]).float() for s in range(0, len(labels), 2000)])
    model.train()
    return float(100 * (correct * weights).sum() / weights.sum())


def work_after(arm, step, n, refresh=REFRESH):
    if arm == "lsvrg":
        return 3 * BATCH * step + n * ((step - 1) // refresh + 1)
    if arm == "full_rectifier":
        return (BATCH + n) * step
    return 2 * BATCH * step


def train(arm, data, weights, test, reference, seed, checkpoints, refresh=REFRESH, validation=None):
    images, teacher, positions, labels = data
    n = len(labels)
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    unlabeled_fraction = 1 - n / len(images)
    seed_everything(seed)
    model = StudentMLP()
    optimizer = make_optimizer(model, "adam", reference["adam_lr"])
    labeled_batches = shuffled_batches(n, BATCH, seed, 741)
    pool_batches = shuffled_batches(len(images), BATCH, seed, 5921)
    snapshot, rows = None, []
    model.train()
    for step in range(1, max(checkpoints) + 1):
        beta = ramp_strength(step - 1, fair.FAIR_PROTOCOL.ramp_updates, settings, unlabeled_fraction)
        if arm == "lsvrg" and (step - 1) % refresh == 0:
            snapshot = copy.deepcopy(model)
            beta_r = beta
            anchor = full_rectifier_grad(snapshot, data, weights, temperature, beta_r)
        optimizer.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        batch = next(labeled_batches)
        (beta * auxiliary_loss(model(to_x(images, pool, "cpu")), teacher[pool], temperature)).backward()
        if arm == "full_rectifier":
            for start in range(0, n, CHUNK):
                keys = positions[start:start + CHUNK]
                ce, kd = per_image(model(to_x(images, keys, "cpu")), teacher[keys], labels[start:start + CHUNK],
                                   temperature)
                ((weights[start:start + CHUNK] * (ce - beta * kd)).sum() / n).backward()
        else:
            keys = positions[batch]
            ce, kd = per_image(model(to_x(images, keys, "cpu")), teacher[keys], labels[batch], temperature)
            kd_strength = 0.0 if arm == "soft_distill" else beta
            (weights[batch] * (ce - kd_strength * kd)).mean().backward()
        if arm == "lsvrg":
            s_ce, s_kd = per_image(snapshot(to_x(images, keys, "cpu")), teacher[keys], labels[batch], temperature)
            g_snap = torch.autograd.grad((weights[batch] * (s_ce - beta_r * s_kd)).mean(), tuple(snapshot.parameters()))
            for p, g, a in zip(model.parameters(), g_snap, anchor):
                p.grad.add_(g - a, alpha=-1.0)
        optimizer.step()
        if step in checkpoints:
            metrics, _, _ = evaluate(model, *test, "cpu", reference["eval_batch_size"])
            row = {"method": arm, "updates": step, "gradient_examples": work_after(arm, step, n, refresh),
                   **{k: metrics[k] for k in METRICS}}
            if validation is not None:
                row["validation_ipw_accuracy_pct"] = validation_accuracy(model, validation)
            rows.append(row)
            model.train()
    return rows


def run_mask(root, regime, seed, lr_mult=1.0):
    scenario, weighting = REGIMES[regime]
    inputs = base.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    reference = {**reference, "adam_lr": reference["adam_lr"] * lr_mult}
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, reference["label_n"], scenario, seed)
    visible = revealed[0]
    train_visible = visible[train_map[visible] >= 0]
    logits, _ = cf.cached_crossfit(root, scenario, seed, images, y, train_ids, train_visible, TEACHER["steps"], test)
    data, _, _, _ = fair.make_case(scenario, seed, images, logits, y, None, train_ids, train_map,
                                   reference["label_n"], "oracle", None, revealed_labels=revealed)
    n = len(data[3])
    if weighting == "bbse":
        weights, prior = bbse_weights(data[1], data[2], data[3])
        info = {"estimated_pool_prior_0_4": float(prior[:5].sum())}
    else:
        weights, info = torch.ones(n), {}
    info["ess"] = float(weights.sum() ** 2 / (weights ** 2).sum())
    matched = {work_after(a, s, n) // (2 * BATCH) for a in BUDGETED for s in STEPS}
    control_points = sorted(set(STEPS) | set(range(EVERY, max(matched) + 1, EVERY)) | matched)
    tag = {"regime": regime, "scenario": scenario, "mask_seed": seed}
    scores = []
    for arm in ("soft_distill", "ppi"):
        scores += [{**tag, **r} for r in train(arm, data, weights, test, reference, seed, control_points)]
    for arm in TREATED:
        scores += [{**tag, **r} for r in train(arm, data, weights, test, reference, seed, STEPS)]
    return {"scores": scores, "info": {**tag, "labels": n, **info}}


def write_results(out, cases, regimes, seeds):
    scores = [r for c in cases for r in c["scores"]]
    fair.write_csv(out / "scores.csv", scores)
    infos = [c["info"] for c in cases]
    keys = list(dict.fromkeys(k for r in infos for k in r))
    fair.write_csv(out / "weights.csv", [{k: r.get(k, "") for k in keys} for r in infos])
    lookup = {(r["regime"], r["method"], r["updates"], r["mask_seed"]): r for r in scores}
    paired = []
    for regime in regimes:
        for step in STEPS:
            for treated in TREATED:
                if (regime, treated, step, seeds[0]) not in lookup:
                    continue
                for short, control in CONTROLS.items():
                    conditions = ["same_updates"] + (["same_work"] if treated in BUDGETED else [])
                    for condition in conditions:
                        diffs, matched = {m: [] for m in METRICS}, []
                        for s in seeds:
                            t = lookup[regime, treated, step, s]
                            if condition == "same_updates":
                                c = lookup[regime, control, step, s]
                            else:
                                points = [r for (g, meth, u, sd), r in lookup.items()
                                          if g == regime and meth == control and sd == s
                                          and r["gradient_examples"] <= t["gradient_examples"]]
                                c = max(points, key=lambda r: r["updates"])
                            matched.append(c["updates"])
                            for metric in METRICS:
                                diffs[metric].append(t[metric] - c[metric])
                        for metric in METRICS:
                            paired.append({"regime": regime, "contrast": f"{treated}_vs_{short}", "condition": condition,
                                           "horizon": step, "control_updates_mean": float(np.mean(matched)),
                                           **interval_row(diffs[metric], metric)})
        for step in STEPS:
            for metric in METRICS:
                diffs = [lookup[regime, "ppi", step, s][metric] - lookup[regime, "soft_distill", step, s][metric]
                         for s in seeds]
                paired.append({"regime": regime, "contrast": "ppi_vs_distill", "condition": "same_updates",
                               "horizon": step, "control_updates_mean": step, **interval_row(diffs, metric)})
    fair.write_csv(out / "paired_comparisons.csv", paired)


def run(args):
    quick = getattr(args, "quick", False)
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    regimes = tuple(REGIMES)
    lr_mult = float(getattr(args, "lr_mult", 1.0))
    if lr_mult != 1:
        regimes = ("unit", "mcar_unit")
    out = args.out / ("labelled_svrg_v2" if lr_mult == 1 else f"labelled_svrg_lr{lr_mult:g}")
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-labelled-svrg-2", **({"adam_lr_multiplier": lr_mult} if lr_mult != 1 else {}), "crossfit": cf.CROSSFIT_VERSION, "quick": quick,
              "regimes": {k: list(REGIMES[k]) for k in regimes}, "mask_seeds": list(seeds), "steps": list(STEPS),
              "refresh": REFRESH, "alpha": 1.0, "batch": BATCH, "kl_cap": KL_CAP, "control_every": EVERY,
              "chosen_on_masks": [200, 201, 202, 203],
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
            for regime in regimes:
                for seed in seeds:
                    path = out / f"case_{regime}_{seed}.json"
                    if path.is_file():
                        cases[regime, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pending[pool.submit(run_mask, args.out, regime, seed, lr_mult)] = (regime, seed, path)
            for future in as_completed(pending):
                regime, seed, path = pending[future]
                cases[regime, seed] = future.result()
                fair.save_json(path, cases[regime, seed])
                print(f"labelled_svrg {regime} mask {seed} complete ({len(cases)}/{len(regimes) * len(seeds)})", flush=True)
        write_results(out, [cases[g, m] for g in regimes for m in seeds], regimes, list(seeds))
    print(f"Saved labelled-side SVRG results under {out}", flush=True)
