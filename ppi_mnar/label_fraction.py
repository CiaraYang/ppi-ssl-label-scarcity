"""Prespecified label-budget sensitivity study; old 5% studies are never overwritten.

Run `python run.py label_fraction --jobs 4`. The resumable pipeline trains teachers,
retains the previously dev-selected common mu, tunes all ten solvers for precision, and
runs masks 180--199. All four fractions use fixed per-image reveal/role uniforms.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from ppi_mnar import core as C, convex as X, precision_budget as P
from ppi_mnar.convex_accuracy import ACC_EVAL_GRID

FRACTIONS = (0.01, 0.05, 0.10, 0.20)
MASKS = tuple(range(180, 200))
SCENARIO = "mnar_severe"
OUT = C.RESULTS_DIR / "label_fraction"
CACHE = C.CACHE_DIR / "label_fraction_v2" / "jobs"
VERSION = "nested_precision_v2_common_mu"
COMMON_MU = 0.001


def _sources():
    return {name: hashlib.sha256((C.ROOT / "ppi_mnar" / name).read_bytes()).hexdigest()
            for name in ("core.py", "convex.py", "label_fraction.py", "models.py", "mnist_data.py",
                         "precision_budget.py", "convex_accuracy.py")}


def protocol():
    return {"version": VERSION, "fractions": FRACTIONS, "scenario": SCENARIO,
            "dev_masks": C.DEV_MASKS, "evaluation_masks": MASKS, "methods": P.PB_METHODS,
            "lambdas": X.LAMBDAS, "common_mu": COMMON_MU, "teacher": C.TEACHER,
            "split": "Bernoulli reveal and independent fixed image-ID train/val roles; 80/20 in expectation",
            "weights": "BBSE from training OOF predictions only; validation labels excluded",
            "mu_rule": "common 0.001, previously selected on 5% development masks; frozen across fractions",
            "lr_rule": "min mean log10(max(functional_error/SE,1e-6)) at 5/10/20 passes on dev; ties smaller lr",
            "grids": P.PB_GRID, "max_edge_extensions": P.PB_MAX_EXTENSIONS,
            "checkpoints": ACC_EVAL_GRID, "functional_thresholds": P.SE_THRESHOLDS,
            "gap_thresholds": P.GAP_THRESHOLDS, "reference_gap_bound_max": P.GAP_BOUND_MAX,
            "precomputation_cost_passes": 1, "batch": X.BATCH, "sources": _sources(),
            "missing_class_policy": "no redraw; skip solver cases missing a training class; retain status/counts; report conditional denominator",
            "validation_missing_class_policy": "retain and flag; validation score covers represented classes only, hence noisy at 1%",
            "SE_caveat": "diagnostic scale only; weights, teacher dependence, pool overlap not fully propagated"}


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "protocol.json"
    value = json.loads(json.dumps(protocol()))
    if p.exists() and json.loads(p.read_text()) != value:
        raise RuntimeError("Frozen study protocol/source changed. Use a new version/output directory; do not mix results.")
    if not p.exists():
        C.save_json(p, value)
    return value


def _cache(fn, keyed, jobs):
    if not keyed:
        return []
    return X._cached(fn, keyed, CACHE, jobs, {"label_fraction_protocol": freeze()})


def diagnostics(fraction, seed, case=None):
    y = C.mnist()["labels"]
    train, val = C.split(SCENARIO, seed, fraction)
    tc, vc = np.bincount(y[train], minlength=10), np.bincount(y[val], minlength=10)
    row = {"fraction": fraction, "seed": seed, "train_labels": len(train), "validation_labels": len(val),
           "train_low": int(tc[:5].sum()), "val_low": int(vc[:5].sum()),
           "missing_train_classes": int((tc == 0).sum()), "missing_val_classes": int((vc == 0).sum()),
           "status": "missing_training_class" if (tc == 0).any() else "ok",
           "train_sha256": C.digest(train), "validation_sha256": C.digest(val)}
    row.update({f"train_class_{k}": int(tc[k]) for k in range(10)})
    row.update({f"val_class_{k}": int(vc[k]) for k in range(10)})
    if case is not None:
        pred = case["teacher"][train].argmax(-1).numpy()
        cm = np.column_stack([np.bincount(pred[y[train] == k], minlength=10) / tc[k] for k in range(10)])
        w = C.class_weights(case["prior"], y[train]).numpy()
        condition = float(np.linalg.cond(cm))
        row.update(bbse_rank=int(np.linalg.matrix_rank(cm)), bbse_condition=condition if math.isfinite(condition) else None,
                   ess=float(w.sum()**2 / (w*w).sum()), prior_low=float(case["prior"][:5].sum()),
                   teacher_accuracy=case["teacher_record"]["teacher_test_accuracy_pct"],
                   teacher_low_recall=case["teacher_record"]["teacher_test_0_4_recall_pct"])
    return row


def teacher_job(fraction, seed):
    C.configure_threads(1)
    row = diagnostics(fraction, seed)
    if row["status"] != "ok":
        return row
    return diagnostics(fraction, seed, C.mask_case(SCENARIO, seed, fraction))


def _problem(fraction, seed, mu, lam):
    problem, val = X.mask_problem(SCENARIO, seed, mu, lam, label_fraction=fraction)
    problem.val = val
    # Cache only the small reference arrays, never the pool design matrix.
    refdir = CACHE.parent / "references"
    refdir.mkdir(parents=True, exist_ok=True)
    path = refdir / f"f{fraction:g}_s{seed}_mu{mu:g}_l{lam:g}.npz"
    cfg = {"protocol": freeze(), "fraction": fraction, "seed": seed, "mu": mu, "lam": lam}
    with FileLock(str(path) + ".lock"):
        if path.exists() and C.cache_fresh(path, cfg):
            with np.load(path, allow_pickle=False) as z:
                problem.exact_info = json.loads(str(z["info"]))
                reference = (z["theta"], float(z["loss"]), z["funcs"], z["ses"])
        else:
            reference = X.prepare(problem)
            th, f, funcs, ses = reference
            if not math.isfinite(problem.exact_info["gap_bound"]) or problem.exact_info["gap_bound"] > P.GAP_BOUND_MAX:
                raise RuntimeError(f"Unreliable reference: fraction={fraction}, seed={seed}, lambda={lam}")
            if not np.isfinite(ses).all() or (ses <= 0).any():
                raise RuntimeError("Nonpositive/nonfinite functional SE; refusing silent rescaling.")
            np.savez(path, theta=th, loss=f, funcs=funcs, ses=ses, info=json.dumps(problem.exact_info))
            C.mark_cache(path, cfg)
    return problem, reference


def tune_job(fraction, seed, mu, lam, solver, rates):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(fraction, seed, mu, lam)
    return [{"fraction": fraction, "seed": seed, "lam": lam, "solver": solver, "lr": lr,
             "items_per_pass": problem.M, "train_labels": problem.n, "mu": mu, **r}
            for lr in rates for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, P.PB_SCORE_PASSES)]


def confirm_job(fraction, seed, mu, lam, rates):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(fraction, seed, mu, lam)
    rows = [{"fraction": fraction, "seed": seed, "lam": lam, "solver": "exact", "lr": 0.0, "passes": 0.0,
             "items_per_pass": problem.M, "train_labels": problem.n, "mu": mu,
             **problem.exact_info, **problem.test_metrics(th)}]
    for solver, lr in rates.items():
        rows.extend({"fraction": fraction, "seed": seed, "lam": lam, "solver": solver, "lr": lr,
                     "items_per_pass": problem.M, "train_labels": problem.n, "mu": mu, **r}
                    for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, ACC_EVAL_GRID))
    return rows


def _scores(d, ndev):
    d = d[d.passes.isin(P.PB_SCORE_PASSES)].copy()
    d["score"] = np.log10(d.max_err_over_se.clip(lower=P.PB_LOG_FLOOR))
    d["bad"] = (~np.isfinite(d["score"])) | (d.max_err_over_se >= 1e29)
    g = d.groupby(["lam", "solver", "lr"])
    return g.score.mean().where((g.size() == ndev * len(P.PB_SCORE_PASSES)) & ~g.bad.any(), np.inf)


def select(fraction, dev, jobs):
    mu = COMMON_MU
    folder = OUT / f"fraction_{fraction:.2f}"
    folder.mkdir(parents=True, exist_ok=True)
    grids = {(l, m): list(P.PB_GRID[m]) for l in X.LAMBDAS for m in P.PB_METHODS}
    extensions = {(l, m): {"low": 0, "high": 0} for l, m in grids}
    chunks, done = [], set()
    while True:
        tasks = []
        for (lam, method), grid in grids.items():
            missing = tuple(sorted(r for r in grid if (lam, method, r) not in done))
            if missing:
                tasks.extend((f"tune_f{fraction:g}_s{s}_l{lam:g}_{method}_{'-'.join(f'{r:g}' for r in missing)}",
                              (fraction, s, mu, lam, method, missing)) for s in dev)
                done.update((lam, method, r) for r in missing)
        if tasks:
            chunks.extend(pd.DataFrame(rows) for rows in _cache(tune_job, tasks, jobs))
        d = pd.concat(chunks, ignore_index=True)
        sc = _scores(d, len(dev))
        needs_more = False
        for (lam, method), grid in grids.items():
            ss = sc.loc[lam, method].reindex(sorted(grid))
            if not np.isfinite(ss).any():
                raise RuntimeError(f"No finite learning rate for {fraction}/{lam}/{method}.")
            best = P._pick(ss)
            for end, up in (("low", False), ("high", True)):
                if best == (min(grid) if end == "low" else max(grid)):
                    if extensions[lam, method][end] >= P.PB_MAX_EXTENSIONS:
                        raise RuntimeError(f"Grid boundary unresolved for {fraction}/{lam}/{method}; extend on dev only.")
                    grid.append(P._next(best, up)); extensions[lam, method][end] += 1; needs_more = True
        d.to_csv(folder / "tuning.csv", index=False)
        if not needs_more:
            break
    chosen = {f"{lam:g}": {method: P._pick(sc.loc[lam, method]) for method in P.PB_METHODS} for lam in X.LAMBDAS}
    C.save_json(folder / "chosen.json", {"fraction": fraction, "mu": mu, "chosen": chosen,
                                         "dev_masks_used": dev, "grids": {f"{l:g}|{m}": sorted(g) for (l,m),g in grids.items()}})
    print(f"LOCKED fraction={fraction}: mu={mu}, learning rates={chosen}", flush=True)
    return mu, chosen


def analyse():
    parts = [pd.read_csv(p) for p in sorted(OUT.glob("fraction_*/confirm.csv"))]
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True)
    d["nominal_gradient_budget"] = d.passes * d.items_per_pass
    d.to_csv(OUT / "all_runs.csv", index=False)
    rows, pairs = [], []
    for fraction, block in d.groupby("fraction"):
        for (lam, solver), g in block[block.solver != "exact"].groupby(["lam", "solver"]):
            for metric, thresholds, col in (("functional_se", P.SE_THRESHOLDS, "max_err_over_se"),
                                             ("objective_gap", P.GAP_THRESHOLDS, "objective_gap_signed")):
                for threshold in thresholds:
                    hits = [P._reach(gg, col, threshold) for _, gg in g.groupby("seed")]
                    first, stay = zip(*hits)
                    rows.append({"fraction": fraction, "lam": lam, "solver": solver, "metric": metric,
                                 "threshold": threshold, "eligible_masks": len(hits), "planned_masks": len(MASKS),
                                 "reached_first": int(np.isfinite(first).sum()), "reached_stay": int(np.isfinite(stay).sum()),
                                 "median_first": P._median(first), "median_stay": P._median(stay)})
        sv = block[block.solver == "svrg"]
        for method in P.PB_METHODS:
            if method == "svrg": continue
            paired = sv.merge(block[block.solver == method], on=["seed", "lam", "passes"], suffixes=("_s", "_c"), validate="one_to_one")
            for (lam, passes), g in paired.groupby(["lam", "passes"]):
                for metric in ("accuracy_pct", "low_group_recall_pct"):
                    delta = g[f"{metric}_s"] - g[f"{metric}_c"]
                    ci = C.paired_interval(delta.to_numpy())
                    pairs.append({"fraction": fraction, "lam": lam, "passes": passes, "control": method,
                                  "metric": metric, **ci})
    pd.DataFrame(rows).to_csv(OUT / "passes_to_threshold.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)
    plot(d)


def plot(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    colors = {"svrg": "#d95f02", "sgd_avg_pc": "#009e73", "adam": "#0072b2"}
    for j, frac in enumerate(FRACTIONS):
        for i, lam in enumerate((0.5, 1.0)):
            ax = axes[i,j]
            for m, col in colors.items():
                b = d[(d.fraction == frac) & (d.lam == lam) & (d.solver == m)]
                if b.empty: continue
                q = b.groupby("passes").max_err_over_se.quantile([.25,.5,.75]).unstack()
                ax.plot(q.index, q[.5].clip(lower=1e-6), color=col, label=m)
                ax.fill_between(q.index, q[.25].clip(lower=1e-6), q[.75].clip(lower=1e-6), color=col, alpha=.12)
            ax.set(xscale="log", yscale="log", title=f"{100*frac:g}% labels; lambda={lam:g}", ylim=(1e-6,1e3))
            ax.axhline(.1, color="grey", ls=":", lw=.8); ax.grid(alpha=.15)
            if i==1: ax.set_xlabel("Effective passes (all solver costs included)")
            if j==0: ax.set_ylabel("Functional error / estimated SE (median, IQR)")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.suptitle("Label-scarcity sensitivity: independently precision-tuned at each fraction")
    fig.tight_layout(rect=(0,.06,1,.95))
    for ext in ("pdf", "png"): fig.savefig(OUT / f"label_fraction_precision.{ext}", dpi=300)
    plt.close(fig)


def run(jobs_n=4):
    freeze()
    start = time.monotonic()
    for fraction in FRACTIONS:
        print(f"START fraction={fraction}, elapsed={time.monotonic()-start:.0f}s", flush=True)
        seeds = (*C.DEV_MASKS, *MASKS)
        records = _cache(teacher_job, [(f"teacher_f{fraction:g}_s{s}", (fraction,s)) for s in seeds], jobs_n)
        folder = OUT / f"fraction_{fraction:.2f}"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(folder / "masks.csv", index=False)
        eligible = {r["seed"] for r in records if r["status"] == "ok"}
        dev = tuple(s for s in C.DEV_MASKS if s in eligible)
        if len(dev) < 2:
            raise RuntimeError("Fewer than two eligible development masks; no label-based redraw allowed.")
        mu, chosen = select(fraction, dev, jobs_n)
        todo = [(f"confirm_f{fraction:g}_s{s}_l{lam:g}", (fraction,s,mu,lam,chosen[f"{lam:g}"]))
                for lam in X.LAMBDAS for s in MASKS if s in eligible]
        d = pd.DataFrame([r for chunk in _cache(confirm_job, todo, jobs_n) for r in chunk])
        d.to_csv(folder / "confirm.csv", index=False)
        analyse()
        print(f"COMPLETE fraction={fraction}, elapsed={time.monotonic()-start:.0f}s", flush=True)
    print("ALL label-fraction studies complete", flush=True)
