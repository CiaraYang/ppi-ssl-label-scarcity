"""Precision-budget study (protocol: results/precision_budget/protocol.md, fixed before any run on masks 160-179).

Every method is tuned for optimisation precision by one rule on the development masks; the chosen configurations are
then run on new masks 160-179. Question: how many effective passes does each method need to reach fixed precision
thresholds, and how do these precision-tuned configurations predict? This complements, and does not replace, the
accuracy-tuned comparisons in convex_accuracy.py and convex_baselines.py.

tune     score = mean over dev masks 200-203 and passes {5, 10, 20} of log10(max(max_err_over_se, 1e-6)); diverged rates
         are ineligible; ties go to the smaller rate; a choice at a grid end adds the next value beyond it (dev only,
         at most three times per end). Existing dev runs are read from the convex_acc cache.
confirm  the 10 methods and the reference solution on masks 160-179, severe MNAR, lambda 0.5 and 1, with reference
         diagnostics (L-BFGS status, gradient norm, strong-convexity gap bound) and the signed objective gap.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ppi_mnar import convex as X
from ppi_mnar import core as C
from ppi_mnar.convex_accuracy import ACC_EVAL_GRID, ACC_LR_GRID, ACC_TUNE_GRID, _mu, _problem
from ppi_mnar.convex_baselines import PC_LR_GRID, teacher_job

PB_METHODS = ("svrg", "sgd_decay", "sgd_avg", "adam") + X.PC_SOLVERS
PB_GRID = {m: tuple(PC_LR_GRID[m]) if m in PC_LR_GRID else tuple(ACC_LR_GRID[m]) for m in PB_METHODS}
PB_SCORE_PASSES = (5.0, 10.0, 20.0)
PB_LOG_FLOOR = 1e-6
PB_MAX_EXTENSIONS = 3
PB_SCENARIO = "mnar_severe"
PB_MASKS = tuple(range(160, 180))
SE_THRESHOLDS = (0.3, 0.1, 0.03)
GAP_THRESHOLDS = (1e-3, 1e-4, 1e-5)
GAP_BOUND_MAX = 1e-7
PAIRED_PASSES = (10.0, 20.0, 50.0)
OUT = C.RESULTS_DIR / "precision_budget"
CACHE = C.CACHE_DIR / "precision_budget"


def _extra():
    return {"pb_methods": PB_METHODS, "pb_score_passes": PB_SCORE_PASSES, "acc_tune_grid": ACC_TUNE_GRID,
            "acc_eval_grid": ACC_EVAL_GRID}


def _next(lr, up):
    """Next value on the 1, 3, 10, 30, ... ladder."""
    e = math.floor(math.log10(lr) + 1e-9)
    lead = lr / 10 ** e
    if up:
        x = 10.0 ** (e + 1) if lead > 2 else 3 * 10.0 ** e
    else:
        x = 10.0 ** e if lead > 2 else 3 * 10.0 ** (e - 1)
    return float(f"{x:.6g}")


def dev_tune_job(scenario, seed, mu, lam, solver, lr):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(scenario, seed, mu, lam)
    return [{"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, "lr": lr, **r}
            for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, ACC_TUNE_GRID)]


def _dev_cached():
    """Development runs already computed for the accuracy tuning (same solver code, same tune checkpoints)."""
    acc = C.RESULTS_DIR / "accuracy"
    d = pd.concat([pd.read_csv(acc / "convex_tuning.csv"), pd.read_csv(acc / "pc_tuning.csv")], ignore_index=True)
    return d[(d.scenario == PB_SCENARIO) & d.solver.isin(PB_METHODS) & d.seed.isin(C.DEV_MASKS)]


def score(d):
    """Per (lam, solver, lr): mean log10 error over dev masks and score passes; inf if any run diverged."""
    d = d[d.passes.isin(PB_SCORE_PASSES)].copy()
    div = d.get("diverged", pd.Series(False, index=d.index)).fillna(False).astype(bool) | (d.max_err_over_se >= 1e29)
    d["s"] = np.log10(d.max_err_over_se.clip(lower=PB_LOG_FLOOR))
    d["div"] = div
    g = d.groupby(["lam", "solver", "lr"])
    s = g.s.mean().where(~g["div"].any(), np.inf)
    n = g.size()
    full = len(C.DEV_MASKS) * len(PB_SCORE_PASSES)
    return s.where(n == full, np.nan)


def _pick(s):
    """Lowest score; ties (< 1e-9) to the smaller rate."""
    s = s.dropna().sort_index()
    best = s.min()
    return float(s[s <= best + 1e-9].index.min())


def tune(jobs_n=6):
    mu = _mu()
    OUT.mkdir(parents=True, exist_ok=True)
    d = _dev_cached()
    grids = {(lam, m): list(PB_GRID[m]) for lam in X.LAMBDAS for m in PB_METHODS}
    ext = {(lam, m): {"low": 0, "high": 0} for lam in X.LAMBDAS for m in PB_METHODS}
    extra_rows = []
    while True:
        s = score(pd.concat([d] + extra_rows, ignore_index=True))
        todo = []
        for (lam, m), grid in grids.items():
            sc = s.loc[lam, m].reindex(grid)
            missing = sc[sc.isna()].index.tolist()
            if missing:
                todo += [(lam, m, lr) for lr in missing]
                continue
            lr = _pick(sc)
            for end, up in (("low", False), ("high", True)):
                if lr == (min(grid) if end == "low" else max(grid)) and ext[(lam, m)][end] < PB_MAX_EXTENSIONS:
                    new = _next(lr, up)
                    grid.append(new)
                    ext[(lam, m)][end] += 1
                    todo.append((lam, m, new))
        if not todo:
            break
        keyed = [(f"pbtune_l{lam:g}_{m}_{lr:g}_{PB_SCENARIO}_{seed}", (PB_SCENARIO, seed, mu, lam, m, lr))
                 for lam, m, lr in sorted(set(todo)) for seed in C.DEV_MASKS]
        extra_rows.append(pd.DataFrame([r for chunk in X._cached(dev_tune_job, keyed, CACHE, jobs_n, _extra())
                                        for r in chunk]))
    full = pd.concat([d] + extra_rows, ignore_index=True)
    full.to_csv(OUT / "tuning.csv", index=False)
    chosen, flags, table = {}, {}, []
    for lam in X.LAMBDAS:
        chosen[f"{lam:g}"], flags[f"{lam:g}"] = {}, []
        for m in PB_METHODS:
            grid = sorted(grids[(lam, m)])
            sc = s.loc[lam, m].reindex(grid)
            lr = _pick(sc)
            chosen[f"{lam:g}"][m] = lr
            if lr in (grid[0], grid[-1]):
                flags[f"{lam:g}"].append(m)
            table += [{"lam": lam, "solver": m, "lr": r, "score": float(v), "chosen": r == lr} for r, v in sc.items()]
    pd.DataFrame(table).to_csv(OUT / "tuning_scores.csv", index=False)
    C.save_json(OUT / "chosen_lr.json", {
        "rule": "min mean log10(max(max_err_over_se, 1e-6)) over dev masks 200-203 and passes 5/10/20; "
                "diverged ineligible; ties to smaller lr; grid ends extended (max 3 per end)",
        "scenario": PB_SCENARIO, "mu": mu, "chosen": chosen, "still_at_grid_end": flags,
        "extensions": {f"{lam:g}|{m}": v for (lam, m), v in ext.items() if v["low"] or v["high"]}})
    print("precision-tuned learning rates:", json.dumps(chosen), "still at grid end:", json.dumps(flags), flush=True)
    return chosen


def confirm_job(scenario, seed, mu, lam, lrs):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(scenario, seed, mu, lam)
    out = [{"scenario": scenario, "seed": seed, "lam": lam, "solver": "exact", "lr": 0.0, "passes": 0.0,
            **problem.exact_info, **problem.test_metrics(th)}]
    for solver, lr in lrs.items():
        out += [{"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, "lr": lr, **r}
                for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, ACC_EVAL_GRID)]
    return out


def build_teachers(masks=PB_MASKS, jobs_n=6):
    X._cached(teacher_job, [(f"teacher_{PB_SCENARIO}_{m}", (PB_SCENARIO, m)) for m in masks],
              C.CACHE_DIR / "convex_acc", jobs_n)


def confirm(jobs_n=6):
    mu = _mu()
    chosen = json.loads((OUT / "chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    build_teachers(jobs_n=jobs_n)   # each new teacher once, before the parallel solver jobs
    keyed = [(f"pbconfirm_l{lam:g}_{PB_SCENARIO}_{m}", (PB_SCENARIO, m, mu, lam, chosen[f"{lam:g}"]))
             for lam in X.LAMBDAS for m in PB_MASKS]
    d = pd.DataFrame([r for chunk in X._cached(confirm_job, keyed, CACHE, jobs_n, _extra()) for r in chunk])
    d.to_csv(OUT / "confirm.csv", index=False)
    analyse(d)
    return d


def _reach(g, col, thr):
    """First checkpoint meeting col <= thr, and first from which every later recorded checkpoint meets it (inf = not
    within the run, right-censored)."""
    g = g.sort_values("passes")
    ok = (g[col] <= thr).to_numpy()
    stay = ok[::-1].cumprod()[::-1].astype(bool)
    p = g.passes.to_numpy()
    return (float(p[ok][0]) if ok.any() else math.inf), (float(p[stay][0]) if stay.any() else math.inf)


def _median(x):
    """Median with right-censored values (inf) kept; inf when more than half are censored."""
    x = np.sort(np.asarray(x, dtype=float))
    return float(np.median(x)) if np.isfinite(np.median(x)) else math.inf


def analyse(d=None):
    from ppi_mnar import runs
    d = pd.read_csv(OUT / "confirm.csv") if d is None else d
    ref = d[d.solver == "exact"]
    bad = ref[ref.gap_bound > GAP_BOUND_MAX][["lam", "seed"]]
    ref[["lam", "seed", "lbfgs_success", "lbfgs_message", "lbfgs_iterations", "grad_norm", "gap_bound"]].to_csv(
        OUT / "reference_check.csv", index=False)
    s = d[d.solver != "exact"]
    rows = []
    for metric, thrs, col in (("functional_se", SE_THRESHOLDS, "max_err_over_se"),
                              ("objective_gap", GAP_THRESHOLDS, "objective_gap_signed")):
        src = s if metric == "functional_se" else s.merge(bad.assign(_bad=True), on=["lam", "seed"], how="left").pipe(
            lambda x: x[x._bad.isna()])
        for (lam, solver), g in src.groupby(["lam", "solver"]):
            for thr in thrs:
                hits = [_reach(gg, col, thr) for _, gg in g.groupby("seed")]
                first, stay = zip(*hits)
                rows.append({"lam": lam, "solver": solver, "metric": metric, "threshold": thr, "masks": len(hits),
                             "reached_first": int(np.isfinite(first).sum()), "reached_stay": int(np.isfinite(stay).sum()),
                             "median_first": _median(first), "median_stay": _median(stay)})
    pd.DataFrame(rows).to_csv(OUT / "passes_to_threshold.csv", index=False)
    r = runs.from_convex(d, "precision_budget", "functional_error", "new_masks_160")
    p = pd.concat([runs.paired(r, "precision_budget", "svrg", c, list(PAIRED_PASSES), "same_budget", m)
                   for c in PB_METHODS if c != "svrg" for m in ("accuracy_pct", "low_group_recall_pct")],
                  ignore_index=True)
    p = p.rename(columns={"horizon": "passes"})[["lam", "passes", "treatment", "control", "metric", "n", "mean_delta",
                                                 "ci95_low", "ci95_high", "better"]]
    p.to_csv(OUT / "paired.csv", index=False)
    return rows, p
