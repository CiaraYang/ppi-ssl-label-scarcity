"""MLP student (784-1000-500-100-10, Adam): PPI, its fixes, and SVRG snapshots.

Every arm uses the same minibatch streams (256 labelled + 256 pool images per update) and is evaluated every
EVAL_EVERY updates up to LAST_UPDATE (test metrics, weighted validation accuracy, two diagnostics).

Base arms
    soft_distill    CE(lab) + beta KD(pool)
    ppi_unbounded   CE(lab) - beta KD(lab) + beta KD(pool)                     original PPI (no lower bound)
    ppi             CE(lab) - beta KDcap(lab) + beta KD(pool)                  bounded PPI (labelled KL <= 1 nat)
Attempts to make PPI correct the MNAR bias (all bounded)
    ppi_w05         rectifier weighted by (pi_hat_k / labelled share_k)^0.5, pi_hat from BBSE
    ppi_strat       labelled batch drawn class-stratified with quotas from pi_hat
    brier_ppi       CE(lab) - 2 beta Brier(lab) + 2 beta Brier(pool)           bounded by construction
SVRG snapshots (base = bounded PPI; snapshot refreshed every REFRESH updates)
    gyx_standard    grad CE(lab; theta) + beta [A(snap) - grad KDcap(lab[:256]; snap)], anchor A on 1,500 pool images
    gyx_light       same with a 160-image labelled correction and a 1,050-image anchor
    svrg_pool       bounded PPI - beta (grad KD(pool; snap) - A(snap))         textbook SVRG on the pool term
    alpha_svrg      as svrg_pool with coefficient alpha_t decaying linearly 1 -> 0
    labelled_svrg   bounded PPI - (grad r(lab; snap) - Rbar(snap)), Rbar = rectifier over all training labels
Cost (per-image gradients): base arms 512 per update; gyx_standard 512 (+1,500 per refresh); gyx_light 416
(+1,050); svrg_pool / alpha_svrg 768 (+1,500); labelled_svrg 768 (+n labels). Same-budget comparisons use the
control evaluated at exactly floor(arm's cumulative gradients / 512) updates.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from ppi_mnar import core as C

EVAL_EVERY = 25
LAST_UPDATE = 1000
HORIZONS = (200, 350, 500)
REFRESH = 11
LR_GRID = (1, 2, 4, 8, 16)
TUNE_ARMS = ("soft_distill", "ppi", "ppi_unbounded")
SNAPSHOT_ARMS = ("gyx_standard", "gyx_light", "svrg_pool", "alpha_svrg", "labelled_svrg")
ARMS = ("soft_distill", "ppi_unbounded", "ppi", "ppi_w05", "ppi_strat", "brier_ppi", *SNAPSHOT_ARMS)
CONTROLS = ("ppi", "soft_distill")
GYX = {"gyx_standard": (256, 1500), "gyx_light": (160, 1050)}
POOL_ANCHOR = 1500
BRIER_SCALE = 2.0


def work_after(arm, step, n):
    refreshes = (step - 1) // REFRESH + 1
    if arm in GYX:
        lab, anchor = GYX[arm]
        return (C.BATCH + lab) * step + anchor * refreshes
    if arm in ("svrg_pool", "alpha_svrg"):
        return 3 * C.BATCH * step + POOL_ANCHOR * refreshes
    if arm == "labelled_svrg":
        return 3 * C.BATCH * step + n * refreshes
    return 2 * C.BATCH * step


def quotas(prior, batch):
    raw = prior * batch
    q = np.floor(raw).astype(int)
    q[np.argsort(raw - q)[::-1][:batch - q.sum()]] += 1
    return q


def grads(model, loss, retain=False):
    return [g.detach() for g in torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=retain)]


def pool_anchor(model, images, teacher, idx):
    return grads(model, C.kd(model(C.to_x(images, idx)), teacher[idx]))


def full_rectifier(model, images, teacher, positions, labels, beta, chunk=1000):
    params = tuple(model.parameters())
    total = [torch.zeros_like(p) for p in params]
    n = len(labels)
    for s in range(0, n, chunk):
        keys = positions[s:s + chunk]
        ce, kdc = C.per_image(model(C.to_x(images, keys)), teacher[keys], labels[s:s + chunk])
        for acc, g in zip(total, torch.autograd.grad((ce - beta * kdc).sum() / n, params)):
            acc += g
    return total


@torch.no_grad()
def diagnostics(model, images, teacher, positions, labels):
    z = torch.cat([model(C.to_x(images, positions[s:s + 2000])) for s in range(0, len(positions), 2000)])
    teacher_class = teacher[positions].argmax(-1)
    wrong_minority = (labels < 5) & (teacher_class != labels)
    p = torch.softmax(z, -1).gather(1, teacher_class[:, None])[:, 0]
    return {"logit_norm_labelled": float(z.norm(dim=-1).mean()),
            "p_teacher_class_on_teacher_wrong_0_4": float(p[wrong_minority].mean()) if wrong_minority.any() else float("nan")}


def train(case, arm, lr, checkpoints, seed=None):
    """Train one arm; return one row per checkpoint."""
    seed = case["seed"] if seed is None else seed
    images, teacher, labels_all = case["images"], case["teacher"], case["labels"]
    positions = torch.from_numpy(case["train"])
    labels = torch.from_numpy(labels_all[case["train"]])
    n, n_pool = len(labels), len(images)
    val = (images[case["val"]], torch.from_numpy(labels_all[case["val"]]), case["val_weights"])
    model = C.new_student(seed)
    opt = C.adam(model, C.BASE_LR * lr)
    pool_batches = C.shuffled_batches(n_pool, C.BATCH, seed, 5921)
    anchor_rng = np.random.default_rng([seed, 5922])
    if arm == "ppi_strat":
        by_class = [np.flatnonzero(labels.numpy() == k) for k in range(10)]
        q = quotas(case["prior"], C.BATCH)
        strat_rng = np.random.default_rng([seed, 7171])
    else:
        labeled_batches = C.shuffled_batches(n, C.BATCH, seed, 741)
    weights = C.class_weights(case["prior"], labels.numpy(), 0.5) if arm == "ppi_w05" else torch.ones(n)
    snapshot = anchor = None
    rows = []
    wanted = set(checkpoints)
    model.train()
    for step in range(1, max(checkpoints) + 1):
        beta = C.beta_at(step - 1, n, n_pool)
        if arm in SNAPSHOT_ARMS and (step - 1) % REFRESH == 0:
            snapshot, beta_r = copy.deepcopy(model), beta
            if arm in GYX:
                anchor = pool_anchor(snapshot, images, teacher, torch.from_numpy(anchor_rng.choice(n_pool, GYX[arm][1], replace=False)))
            elif arm == "labelled_svrg":
                anchor = full_rectifier(snapshot, images, teacher, positions, labels, beta_r)
            else:
                anchor = pool_anchor(snapshot, images, teacher, torch.from_numpy(anchor_rng.choice(n_pool, POOL_ANCHOR, replace=False)))
        opt.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        if arm == "ppi_strat":
            batch = torch.from_numpy(np.concatenate([strat_rng.choice(by_class[k], q[k], replace=True) for k in range(10) if q[k]]))
        else:
            batch = next(labeled_batches)
        keys = positions[batch]
        x_lab = C.to_x(images, keys)
        if arm in GYX:
            logits = model(x_lab)
            torch.nn.functional.cross_entropy(logits, labels[batch]).backward()
            m = GYX[arm][0]
            _, kdc = C.per_image(snapshot(x_lab[:m]), teacher[keys[:m]], labels[batch[:m]])
            g_snap = grads(snapshot, kdc.mean())
            for p, a, g in zip(model.parameters(), anchor, g_snap):
                p.grad.add_(a - g, alpha=beta)
        else:
            logits = model(x_lab)
            z_pool = model(C.to_x(images, pool))
            if arm == "brier_ppi":
                loss = (torch.nn.functional.cross_entropy(logits, labels[batch])
                        - BRIER_SCALE * beta * C.brier(logits, teacher[keys]).mean()
                        + BRIER_SCALE * beta * C.brier(z_pool, teacher[pool]).mean())
            else:
                cap = None if arm == "ppi_unbounded" else C.KL_CAP
                ce, kdc = C.per_image(logits, teacher[keys], labels[batch], cap)
                strength = 0.0 if arm == "soft_distill" else beta
                loss = (weights[batch] * (ce - strength * kdc)).mean() + beta * C.kd(z_pool, teacher[pool])
            if not torch.isfinite(loss.detach()):
                for s in sorted(wanted):
                    if s >= step:
                        rows.append({"arm": arm, "updates": s, "gradient_examples": work_after(arm, s, n), "diverged": True})
                return rows
            loss.backward()
            if arm in ("svrg_pool", "alpha_svrg"):
                alpha = 1.0 if arm == "svrg_pool" else 1 - (step - 1) / LAST_UPDATE
                g_snap = grads(snapshot, C.kd(snapshot(C.to_x(images, pool)), teacher[pool]))
                for p, a, g in zip(model.parameters(), anchor, g_snap):
                    p.grad.add_(g - a, alpha=-beta * alpha)
            elif arm == "labelled_svrg":
                ce_s, kdc_s = C.per_image(snapshot(x_lab), teacher[keys], labels[batch])
                g_snap = grads(snapshot, (ce_s - beta_r * kdc_s).mean())
                for p, a, g in zip(model.parameters(), anchor, g_snap):
                    p.grad.add_(g - a, alpha=-1.0)
        opt.step()
        if step in wanted:
            metrics, _ = C.evaluate(model, *case["test"])
            rows.append({"arm": arm, "updates": step, "gradient_examples": work_after(arm, step, n), "diverged": False,
                         "validation_accuracy_pct": C.weighted_accuracy(model, *val),
                         **{k: metrics[k] for k in C.METRICS},
                         **diagnostics(model, images, teacher, positions, labels)})
    return rows


def grid():
    return list(range(EVAL_EVERY, LAST_UPDATE + 1, EVAL_EVERY))


def tune_mask(scenario, seed):
    C.configure_threads(1)
    case = C.mask_case(scenario, seed)
    out = []
    for arm in TUNE_ARMS:
        for lr in LR_GRID:
            out += [{"scenario": scenario, "seed": seed, "lr_mult": lr, **r} for r in train(case, arm, lr, grid())]
    return out


def study_mask(scenario, seed, lrs):
    C.configure_threads(1)
    case = C.mask_case(scenario, seed)
    n = len(case["train"])
    matched = {work_after(a, h, n) // (2 * C.BATCH) for a in SNAPSHOT_ARMS for h in HORIZONS}
    rows = []
    for arm in ARMS:
        lr = lrs.get(arm, lrs["ppi"])
        points = sorted(set(grid()) | matched) if arm in CONTROLS else grid()
        rows += [{"scenario": scenario, "seed": seed, "lr_mult": lr, **r} for r in train(case, arm, lr, points)]
    info = {"scenario": scenario, "seed": seed, "train_labels": n, "val_labels": len(case["val"]),
            "train_labels_0_4": int((case["labels"][case["train"]] < 5).sum()),
            "bbse_prior_0_4": float(case["prior"][:5].sum()),
            **{k: v for k, v in case["teacher_record"].items() if k != "key"}}
    return {"rows": rows, "info": info}


def run_parallel(fn, jobs, cache_dir, jobs_n, extra=()):
    cache_dir.mkdir(parents=True, exist_ok=True)
    results, pending = {}, {}
    with ProcessPoolExecutor(max_workers=jobs_n, mp_context=get_context("spawn")) as pool:
        for scenario, seed in jobs:
            path = cache_dir / f"{scenario}_{seed}.json"
            if path.is_file():
                results[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
            else:
                pending[pool.submit(fn, scenario, seed, *extra)] = (scenario, seed, path)
        for future in as_completed(pending):
            scenario, seed, path = pending[future]
            results[scenario, seed] = future.result()
            C.save_json(path, results[scenario, seed])
            print(f"{fn.__name__} {scenario} {seed} done ({len(results)}/{len(jobs)})", flush=True)
    return [results[j] for j in jobs]


def tune(jobs_n=8):
    out = C.RESULTS_DIR / "mlp_tune"
    rows = [r for chunk in run_parallel(tune_mask, [(s, m) for s in C.SCENARIOS for m in C.DEV_MASKS],
                                        C.CACHE_DIR / "mlp_tune", jobs_n) for r in chunk]
    d = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "curves.csv", index=False)
    sel = d[d.updates.isin(HORIZONS) & ~d.diverged].groupby(["arm", "lr_mult"]).validation_accuracy_pct.mean()
    chosen = {arm: int(sel[arm].idxmax()) for arm in TUNE_ARMS}
    C.save_json(out / "chosen_lr.json", {"rule": "max mean validation accuracy over updates 200/350/500, both "
                                                 "scenarios, dev masks 200-203", "chosen": chosen,
                                         "score": {f"{a}@{l}": float(v) for (a, l), v in sel.items()}})
    print("chosen learning-rate multipliers:", chosen, flush=True)
    return chosen


def study(jobs_n=8):
    chosen = json.loads((C.RESULTS_DIR / "mlp_tune" / "chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    out = C.RESULTS_DIR / "mlp"
    cases = run_parallel(study_mask, [(s, m) for s in C.SCENARIOS for m in C.STUDY_MASKS], C.CACHE_DIR / "mlp",
                         jobs_n, (chosen,))
    rows = [r for c in cases for r in c["rows"]]
    d = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "curves.csv", index=False)
    pd.DataFrame([c["info"] for c in cases]).to_csv(out / "masks.csv", index=False)
    pd.DataFrame(paired(d)).to_csv(out / "paired.csv", index=False)
    C.save_json(out / "settings.json", {"learning_rate_multipliers": chosen, "base_lr": C.BASE_LR, "kl_cap": C.KL_CAP,
                                        "refresh": REFRESH, "horizons": list(HORIZONS), "masks": list(C.STUDY_MASKS)})


def paired(d):
    look = d.set_index(["scenario", "arm", "updates", "seed"])
    rows = []
    for scenario in C.SCENARIOS:
        seeds = sorted(d[d.scenario == scenario].seed.unique())
        for arm in ARMS:
            for control in CONTROLS:
                if arm == control:
                    continue
                for h in HORIZONS:
                    conditions = ["same_updates"] + (["same_budget"] if arm in SNAPSHOT_ARMS else [])
                    for cond in conditions:
                        for metric in C.METRICS:
                            diffs, ctrl_steps = [], []
                            for s in seeds:
                                t = look.loc[(scenario, arm, h, s)]
                                cs = h if cond == "same_updates" else int(t.gradient_examples) // (2 * C.BATCH)
                                c = look.loc[(scenario, control, cs, s)]
                                diffs.append(float(t[metric]) - float(c[metric]))
                                ctrl_steps.append(cs)
                            rows.append({"scenario": scenario, "arm": arm, "control": control, "horizon": h,
                                         "condition": cond, "metric": metric, "control_updates": float(np.mean(ctrl_steps)),
                                         **C.paired_interval(diffs)})
    return rows
