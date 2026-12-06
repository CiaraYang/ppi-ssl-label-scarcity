"""MLP student (784-1000-500-100-10, Adam): PPI, its fixes, and SVRG snapshots.

Every arm uses the same minibatch streams (256 labelled + 256 pool images per update) and is evaluated every
EVAL_EVERY updates up to LAST_UPDATE (test metrics, weighted validation accuracy, two diagnostics).

Base arms
    soft_distill    CE(lab) + beta KD(pool)
    ppi_unbounded   CE(lab) - beta KD(lab) + beta KD(pool)                     original PPI (no lower bound)
    ppi             CE(lab) - beta KDcap(lab) + beta KD(pool)                  bounded PPI (labelled KL <= 1 nat)
SVRG snapshots (base = bounded PPI; snapshot refreshed every REFRESH updates)
    snapshot_standard    grad CE(lab; theta) + beta [A(snap) - grad KDcap(lab[:256]; snap)], anchor A on 1,500 pool images
    snapshot_light       same with a 160-image labelled correction and a 1,050-image anchor
    svrg_pool       bounded PPI - beta (grad KD(pool; snap) - A(snap))         textbook SVRG on the pool term
    labelled_svrg   bounded PPI - (grad r(lab; snap) - Rbar(snap)), Rbar = rectifier over all training labels
Cost (per-image gradients): base arms 512 per update; snapshot_standard 512 (+1,500 per refresh); snapshot_light 416
(+1,050); svrg_pool 768 (+1,500); labelled_svrg 768 (+n labels). Same-budget comparisons use the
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
SNAPSHOT_ARMS = ("snapshot_standard", "snapshot_light", "svrg_pool", "labelled_svrg")
# Adam learning-rate multipliers of BASE_LR tried on the development masks; every arm except the original
# (unbounded) PPI, which diverges above 1x, gets the same widened grid so that no arm is tuned more than another.
LR_GRID = (1, 2, 4, 8, 16, 32, 64)
TUNE_GRID = {"soft_distill": LR_GRID, "ppi": LR_GRID, "ppi_unbounded": (1, 2, 4, 8, 16),
             **{arm: LR_GRID for arm in SNAPSHOT_ARMS}}
TUNE_ARMS = tuple(TUNE_GRID)
ARMS = ("soft_distill", "ppi_unbounded", "ppi", *SNAPSHOT_ARMS)
CONTROLS = ("ppi", "soft_distill")
SNAPSHOT_DESIGNS = {"snapshot_standard": (256, 1500), "snapshot_light": (160, 1050)}
POOL_ANCHOR = 1500


def work_after(arm, step, n):
    refreshes = (step - 1) // REFRESH + 1
    if arm in SNAPSHOT_DESIGNS:
        lab, anchor = SNAPSHOT_DESIGNS[arm]
        return (C.BATCH + lab) * step + anchor * refreshes
    if arm == "svrg_pool":
        return 3 * C.BATCH * step + POOL_ANCHOR * refreshes
    if arm == "labelled_svrg":
        return 3 * C.BATCH * step + n * refreshes
    return 2 * C.BATCH * step


def work_delayed(arm, step, n, start=0, refresh=REFRESH):
    """Per-image gradients after step updates when bounded PPI runs for the first start updates and arm afterwards."""
    if step <= start:
        return 2 * C.BATCH * step
    k = step - start
    refreshes = (k - 1) // refresh + 1
    if arm in SNAPSHOT_DESIGNS:
        lab, anchor = SNAPSHOT_DESIGNS[arm]
        tail = (C.BATCH + lab) * k + anchor * refreshes
    elif arm == "svrg_pool":
        tail = 3 * C.BATCH * k + POOL_ANCHOR * refreshes
    elif arm == "labelled_svrg":
        tail = 3 * C.BATCH * k + n * refreshes
    else:
        tail = 2 * C.BATCH * k
    return 2 * C.BATCH * start + tail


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


def train(case, arm, lr, checkpoints, seed=None, start=0, lr_after=None, refresh=REFRESH):
    """Train one arm; return one row per checkpoint.

    start > 0: bounded PPI at lr for the first start updates, then arm with the Adam learning rate set to lr_after
    (model and Adam state carried over, beta keeps following the total update count, snapshots refreshed every
    refresh updates counted from the switch). start = 0 is the original single-phase run."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported MLP arm: {arm}")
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
    labeled_batches = C.shuffled_batches(n, C.BATCH, seed, 741)
    snapshot = anchor = None
    rows = []
    wanted = set(checkpoints)
    model.train()
    delayed = start > 0
    cost = (lambda s: work_delayed(arm, s, n, start, refresh)) if delayed else (lambda s: work_after(arm, s, n))
    for step in range(1, max(checkpoints) + 1):
        beta = C.beta_at(step - 1, n, n_pool)
        active = arm if step > start else "ppi"
        if delayed and step == start + 1 and lr_after is not None:
            for group in opt.param_groups:
                group["lr"] = C.BASE_LR * lr_after
        if active in SNAPSHOT_ARMS and (step - start - 1) % (refresh if delayed else REFRESH) == 0:
            snapshot, beta_r = copy.deepcopy(model), beta
            if arm in SNAPSHOT_DESIGNS:
                anchor = pool_anchor(snapshot, images, teacher, torch.from_numpy(anchor_rng.choice(n_pool, SNAPSHOT_DESIGNS[arm][1], replace=False)))
            elif arm == "labelled_svrg":
                anchor = full_rectifier(snapshot, images, teacher, positions, labels, beta_r)
            else:
                anchor = pool_anchor(snapshot, images, teacher, torch.from_numpy(anchor_rng.choice(n_pool, POOL_ANCHOR, replace=False)))
        opt.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        batch = next(labeled_batches)
        keys = positions[batch]
        x_lab = C.to_x(images, keys)
        if active in SNAPSHOT_DESIGNS:
            logits = model(x_lab)
            torch.nn.functional.cross_entropy(logits, labels[batch]).backward()
            m = SNAPSHOT_DESIGNS[arm][0]
            _, kdc = C.per_image(snapshot(x_lab[:m]), teacher[keys[:m]], labels[batch[:m]])
            g_snap = grads(snapshot, kdc.mean())
            for p, a, g in zip(model.parameters(), anchor, g_snap):
                p.grad.add_(a - g, alpha=beta)
        else:
            logits = model(x_lab)
            z_pool = model(C.to_x(images, pool))
            cap = None if active == "ppi_unbounded" else C.KL_CAP
            ce, kdc = C.per_image(logits, teacher[keys], labels[batch], cap)
            strength = 0.0 if active == "soft_distill" else beta
            loss = (ce - strength * kdc).mean() + beta * C.kd(z_pool, teacher[pool])
            if not torch.isfinite(loss.detach()):
                for s in sorted(wanted):
                    if s >= step:
                        rows.append({"arm": arm, "updates": s, "gradient_examples": cost(s), "diverged": True})
                return rows
            loss.backward()
            if active == "svrg_pool":
                g_snap = grads(snapshot, C.kd(snapshot(C.to_x(images, pool)), teacher[pool]))
                for p, a, g in zip(model.parameters(), anchor, g_snap):
                    p.grad.add_(g - a, alpha=-beta)
            elif active == "labelled_svrg":
                ce_s, kdc_s = C.per_image(snapshot(x_lab), teacher[keys], labels[batch])
                g_snap = grads(snapshot, (ce_s - beta_r * kdc_s).mean())
                for p, a, g in zip(model.parameters(), anchor, g_snap):
                    p.grad.add_(g - a, alpha=-1.0)
        opt.step()
        if step in wanted:
            metrics, _ = C.evaluate(model, *case["test"])
            rows.append({"arm": arm, "updates": step, "gradient_examples": cost(step), "diverged": False,
                         "validation_accuracy_pct": C.weighted_accuracy(model, *val),
                         **{k: metrics[k] for k in C.METRICS},
                         **diagnostics(model, images, teacher, positions, labels)})
    return rows


def grid():
    return list(range(EVAL_EVERY, LAST_UPDATE + 1, EVAL_EVERY))


def tune_mask(scenario, seed, combos):
    """Train the (arm, lr) pairs in combos on one development mask."""
    C.configure_threads(1)
    case = C.mask_case(scenario, seed)
    out = []
    for arm, lr in combos:
        out += [{"scenario": scenario, "seed": seed, "lr_mult": lr, **r} for r in train(case, arm, lr, grid())]
    return out


def study_mask(scenario, seed, todo, done=()):
    """Train the (arm, lr) pairs in todo on one study mask; rows in done (from the cache) are kept as they are."""
    C.configure_threads(1)
    case = C.mask_case(scenario, seed)
    n = len(case["train"])
    matched = {work_after(a, h, n) // (2 * C.BATCH) for a in SNAPSHOT_ARMS for h in HORIZONS}
    rows = list(done)
    for arm, lr in todo:
        points = sorted(set(grid()) | matched) if arm in CONTROLS else grid()
        rows += [{"scenario": scenario, "seed": seed, "lr_mult": lr, **r} for r in train(case, arm, lr, points)]
    info = {"scenario": scenario, "seed": seed, "train_labels": n, "val_labels": len(case["val"]),
            "train_labels_0_4": int((case["labels"][case["train"]] < 5).sum()),
            "bbse_prior_0_4": float(case["prior"][:5].sum()),
            **{k: v for k, v in case["teacher_record"].items() if k != "key"}}
    return {"rows": rows, "info": info}


def settings(**extra):
    """Settings that change what an MLP run computes (cache fingerprint); arm and learning rate are stored per row."""
    return {**C.split_settings(), "batch": C.BATCH, "base_lr": C.BASE_LR, "kl_cap": C.KL_CAP, "beta_max": C.BETA_MAX,
            "ramp_updates": C.RAMP_UPDATES, "refresh": REFRESH, "snapshot_designs": SNAPSHOT_DESIGNS,
            "pool_anchor": POOL_ANCHOR, "eval_every": EVAL_EVERY, "last_update": LAST_UPDATE, **extra}


def run_parallel(fn, jobs, cache_dir, jobs_n, plan, extra=None):
    """Per-mask cache with incremental reruns. plan(scenario, seed, cached) returns the extra arguments for fn, or
    None when the cached result is already complete; cached is the cached result or None. A cache whose settings
    fingerprint does not match is ignored (recomputed from scratch)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    results, pending = {}, {}
    config = {"fn": fn.__name__, "settings": settings(**(extra or {}))}
    with ProcessPoolExecutor(max_workers=jobs_n, mp_context=get_context("spawn")) as pool:
        for scenario, seed in jobs:
            path = cache_dir / f"{scenario}_{seed}.json"
            cached = (json.loads(path.read_text(encoding="utf-8"))
                      if path.is_file() and C.cache_fresh(path, config) else None)
            args = plan(scenario, seed, cached)
            if args is None:
                results[scenario, seed] = cached
            else:
                pending[pool.submit(fn, scenario, seed, *args)] = (scenario, seed, path, cached)
        for future in as_completed(pending):
            scenario, seed, path, cached = pending[future]
            new = future.result()
            if isinstance(new, list) and cached:     # list-valued jobs only add the missing rows
                new = cached + new
            results[scenario, seed] = new
            C.save_json(path, new)
            C.mark_cache(path, config)
            print(f"{fn.__name__} {scenario} {seed} done ({len(results)}/{len(jobs)})", flush=True)
    return [results[j] for j in jobs]


def tune(jobs_n=8):
    out = C.RESULTS_DIR / "mlp_tune"
    wanted = [(arm, lr) for arm, lrs in TUNE_GRID.items() for lr in lrs]

    def plan(scenario, seed, cached):
        have = {(r["arm"], r["lr_mult"]) for r in cached or ()}
        missing = [c for c in wanted if c not in have]
        return (missing,) if missing else None

    rows = [r for chunk in run_parallel(tune_mask, [(s, m) for s in C.SCENARIOS for m in C.DEV_MASKS],
                                        C.CACHE_DIR / "mlp_tune", jobs_n, plan) for r in chunk]
    d = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "curves.csv", index=False)
    d = d[d.apply(lambda r: r.lr_mult in TUNE_GRID.get(r.arm, ()), axis=1)]
    # a diverged run scores 0, so a learning rate that blows up on some masks is never chosen from the survivors
    score = d.validation_accuracy_pct.where(~d.diverged.astype(bool), 0.0)
    sel = score[d.updates.isin(HORIZONS)].groupby([d.arm, d.lr_mult]).mean()
    chosen = {arm: int(sel[arm].idxmax()) for arm in TUNE_ARMS}
    C.save_json(out / "chosen_lr.json", {"rule": "max mean validation accuracy over updates 200/350/500, both "
                                                 "scenarios, dev masks 200-203", "chosen": chosen,
                                         "score": {f"{a}@{l}": float(v) for (a, l), v in sel.items()}})
    print("chosen learning-rate multipliers:", chosen, flush=True)
    return chosen


def study(jobs_n=8):
    chosen = json.loads((C.RESULTS_DIR / "mlp_tune" / "chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    out = C.RESULTS_DIR / "mlp"
    lr_of = {arm: chosen.get(arm, chosen["ppi"]) for arm in ARMS}

    def plan(scenario, seed, cached):
        rows = cached["rows"] if cached else []
        done = [r for r in rows if r["arm"] in lr_of and r["lr_mult"] == lr_of[r["arm"]]]
        todo = [(arm, lr_of[arm]) for arm in ARMS if not any(r["arm"] == arm for r in done)]
        return (todo, done) if todo else None

    cases = run_parallel(study_mask, [(s, m) for s in C.SCENARIOS for m in C.STUDY_MASKS], C.CACHE_DIR / "mlp",
                         jobs_n, plan)
    rows = [r for c in cases for r in c["rows"] if r["arm"] in ARMS]
    d = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "curves.csv", index=False)
    pd.DataFrame([c["info"] for c in cases]).to_csv(out / "masks.csv", index=False)
    pd.DataFrame(paired(d)).to_csv(out / "paired.csv", index=False)
    C.save_json(out / "settings.json", {"learning_rate_multipliers": chosen, "base_lr": C.BASE_LR, "kl_cap": C.KL_CAP,
                                        "arms": list(ARMS), "refresh": REFRESH, "horizons": list(HORIZONS), "masks": list(C.STUDY_MASKS)})


def paired(d):
    """Every arm minus each control, same updates (and same gradient budget for snapshot arms), via runs.paired."""
    from ppi_mnar import runs
    r = runs.from_mlp(d, "mlp_study")
    out = []
    for arm in ARMS:
        for control in CONTROLS:
            if arm == control:
                continue
            for cond in ["same_updates"] + (["same_budget"] if arm in SNAPSHOT_ARMS else []):
                for metric in C.METRICS:
                    out.append(runs.paired(r, "mlp_study", arm, control, HORIZONS, cond, metric, by=("scenario",)))
    p = pd.concat(out, ignore_index=True)
    return p.rename(columns={"treatment": "arm", "control_at": "control_updates"}).drop(columns="experiment_id")
