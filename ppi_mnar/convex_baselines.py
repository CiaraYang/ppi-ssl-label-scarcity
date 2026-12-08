"""Logistic PPI baselines with theta-free gradient terms precomputed (convex.Problem.const_grad), severe MNAR.

SVRG's update cancels every theta-free gradient term inside each minibatch. The "_pc" (labelled rectifier) and "_pcall"
(every theta-free term) variants of SGD decay, averaged SGD and Adam remove that sampling noise without a snapshot; the
precomputation is charged one effective pass.

tune     learning rates on the development masks 200-203, same rule as convex_accuracy.convex_tune; grids at least one
         value wider on each side than the base solvers'
confirm  every base solver (its accuracy-tuned learning rate), every pc baseline and the exact PPI solution on masks
         140-159, lambda 1 and 0.5
paired   SVRG minus every solver and each pc baseline minus its base solver, equal effective passes
"""

from __future__ import annotations

import json

import pandas as pd

from ppi_mnar import convex as X
from ppi_mnar import core as C
from ppi_mnar.convex_accuracy import ACC_SCORE_PASSES, ACC_TUNE_GRID, _extra, _mu, _problem, convex_confirm_job

# sgd_decay and adam were extended one step down after their first grids' lower edges were chosen at lambda 1 on the
# development masks (before any run on masks 140-159).
PC_LR_GRID = {"sgd_decay": (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), "adam": (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
              "sgd_avg": (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)}
PC_LR_GRID = {solver: PC_LR_GRID[solver.partition("_pc")[0]] for solver in X.PC_SOLVERS}
PC_MASKS = tuple(range(140, 160))
PC_SCENARIO = "mnar_severe"


def _pc_extra():
    return {**_extra(), "pc_lr_grid": PC_LR_GRID, "pc_solvers": X.PC_SOLVERS}


def pc_tune_job(scenario, seed, mu, lam):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(scenario, seed, mu, lam)
    return [{"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, "lr": lr, **r}
            for solver, lrs in PC_LR_GRID.items() for lr in lrs
            for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, ACC_TUNE_GRID)]


def pc_tune(jobs_n=6):
    """Same selection rule as convex_tune (mean weighted validation accuracy at 5/10/20 passes, dev masks)."""
    mu, out = _mu(), C.RESULTS_DIR / "accuracy"
    keyed = [(f"pc_tune_l{lam:g}_{PC_SCENARIO}_{m}", (PC_SCENARIO, m, mu, lam)) for lam in X.LAMBDAS for m in C.DEV_MASKS]
    d = pd.DataFrame([r for chunk in X._cached(pc_tune_job, keyed, C.CACHE_DIR / "convex_acc", jobs_n, _pc_extra()) for r in chunk])
    d.to_csv(out / "pc_tuning.csv", index=False)
    d["score"] = d.validation_accuracy_pct.where(~d.get("diverged", pd.Series(False, index=d.index)).fillna(False).astype(bool), 0.0)
    sel = d[d.passes.isin(ACC_SCORE_PASSES)].groupby(["lam", "solver", "lr"]).score.mean()
    chosen = {f"{lam:g}": {solver: float(sel[lam, solver].idxmax()) for solver in PC_LR_GRID} for lam in X.LAMBDAS}
    edge = {lam: [solver for solver, lr in by.items() if lr in (PC_LR_GRID[solver][0], PC_LR_GRID[solver][-1])]
            for lam, by in chosen.items()}
    C.save_json(out / "pc_chosen_lr.json", {"rule": "max mean weighted validation accuracy at 5/10/20 passes, dev masks",
                                            "scenario": PC_SCENARIO, "chosen": chosen, "at_grid_edge": edge, "mu": mu,
                                            "score": {f"{l:g}|{v}|{r:g}": float(x) for (l, v, r), x in sel.items()}})
    print("pc learning rates:", json.dumps(chosen), "at grid edge:", json.dumps(edge), flush=True)
    return chosen


def teacher_job(scenario, seed):
    C.configure_threads(1)
    return C.teacher_logits(scenario, seed)[1]


def pc_confirm(jobs_n=6):
    """Every base solver (learning rates from convex_chosen_lr.json) and every pc baseline (pc_chosen_lr.json) plus the
    exact PPI solution on masks 140-159, severe MNAR, lambda 1 and 0.5."""
    mu, out = _mu(), C.RESULTS_DIR / "accuracy"
    base = json.loads((out / "convex_chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    pc = json.loads((out / "pc_chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    X._cached(teacher_job, [(f"teacher_{PC_SCENARIO}_{m}", (PC_SCENARIO, m)) for m in PC_MASKS],
              C.CACHE_DIR / "convex_acc", jobs_n)   # build each new teacher once before the parallel solver jobs
    keyed = [(f"pc_confirm_l{lam:g}_{PC_SCENARIO}_{m}", (PC_SCENARIO, m, mu, lam, {**base[f"{lam:g}"][PC_SCENARIO], **pc[f"{lam:g}"]}))
             for lam in X.LAMBDAS for m in PC_MASKS]
    d = pd.DataFrame([r for chunk in X._cached(convex_confirm_job, keyed, C.CACHE_DIR / "convex_acc", jobs_n, _pc_extra())
                      for r in chunk])
    d.to_csv(out / "pc_confirm.csv", index=False)
    pc_paired(d)
    return d


def pc_paired(d=None):
    """Masks 140-159, equal effective passes: SVRG minus every other solver, and each pc baseline minus its base solver."""
    from ppi_mnar import runs
    out = C.RESULTS_DIR / "accuracy"
    d = pd.read_csv(out / "pc_confirm.csv") if d is None else d
    r = runs.from_convex(d, "convex_pc", "validation_accuracy", "new_masks")
    passes = sorted(d[d.solver == "svrg"].passes.unique())
    pairs = [("svrg", c) for c in d.solver.unique() if c not in ("svrg", "exact")]
    pairs += [(s, s.partition("_pc")[0]) for s in X.PC_SOLVERS]
    p = pd.concat([runs.paired(r, "convex_pc", t, c, passes, "same_budget", m)
                   for t, c in pairs for m in ("accuracy_pct", "low_group_recall_pct")], ignore_index=True)
    p = p.rename(columns={"horizon": "passes"})[["lam", "passes", "treatment", "control", "metric", "n", "mean_delta",
                                                 "ci95_low", "ci95_high", "better"]]
    p.to_csv(out / "pc_paired.csv", index=False)
    return p


TARGET_DELTA = 0.2   # pp below the exact PPI solution's test accuracy on the same mask


def passes_to_target(d, delta=TARGET_DELTA, stay=False):
    """Per mask: first evaluated budget with test accuracy >= exact PPI accuracy - delta (stay=True: and at every later
    budget). Not reached within the run = inf. The target is anchored to the exact solution, not picked from any solver's
    curve; on masks 140-159 the analysis is exploratory (they were used for the pc comparison first)."""
    exact = d[d.solver == "exact"].set_index(["lam", "seed"]).accuracy_pct
    rows = []
    for (lam, solver, seed), g in d[d.solver != "exact"].groupby(["lam", "solver", "seed"]):
        g = g.sort_values("passes")
        ok = (g.accuracy_pct >= exact[lam, seed] - delta).to_numpy()
        if stay:
            ok = ok[::-1].cumprod()[::-1].astype(bool)
        hit = g.passes.to_numpy()[ok]
        rows.append({"lam": lam, "solver": solver, "seed": seed, "passes": float(hit[0]) if len(hit) else float("inf")})
    return pd.DataFrame(rows)
