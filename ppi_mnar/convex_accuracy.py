"""Convex PPI accuracy study: solvers tuned for validation *accuracy* (not optimisation precision), then confirmed.

tune     every solver gets a five-value learning-rate grid (equal search budget); score = mean weighted validation
         accuracy at 5, 10 and 20 effective passes on the development masks 200-203, per scenario and lambda.
confirm  the selected learning rates on fresh confirmation masks 120-139 (not used for any choice): test accuracy vs
         effective passes (snapshot cost included) for every solver, plus the exact PPI solution.
paired   SVRG minus each other solver, per lambda and budget: paired 95% t intervals over the confirmation masks
         (per-comparison intervals, no multiplicity correction).

Precomputed-constant baselines: convex_baselines.py; Adam noise intervention: convex_noise.py.
This is separate from convex.py, whose solvers are tuned for distance to the exact solution (optimisation precision).
"""

from __future__ import annotations

import json

import pandas as pd

from ppi_mnar import convex as X
from ppi_mnar import core as C


ACC_LR_GRID = {"sgd_const": (0.003, 0.01, 0.03, 0.1, 0.3), "sgd_decay": (0.1, 0.3, 1.0, 3.0, 10.0),
               "adam": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2), "svrg": (0.03, 0.1, 0.3, 1.0, 3.0),
               "sgd_avg": (0.003, 0.01, 0.03, 0.1, 0.3)}
ACC_TUNE_GRID = (2.0, 5.0, 10.0, 20.0)
ACC_SCORE_PASSES = (5.0, 10.0, 20.0)
ACC_EVAL_GRID = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0)
CONFIRM_MASKS = tuple(range(120, 140))


def _problem(scenario, seed, mu, lam):
    problem, val = X.mask_problem(scenario, seed, mu, lam)
    problem.val = val
    return problem, X.prepare(problem)


def convex_tune_job(scenario, seed, mu, lam):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(scenario, seed, mu, lam)
    out = [{"scenario": scenario, "seed": seed, "lam": lam, "solver": "exact", "lr": 0.0, "passes": 0.0,
            **problem.test_metrics(th)}]
    for solver, lrs in ACC_LR_GRID.items():
        for lr in lrs:
            out += [{"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, "lr": lr, **r}
                    for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, ACC_TUNE_GRID)]
    return out


def convex_confirm_job(scenario, seed, mu, lam, lrs):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(scenario, seed, mu, lam)
    out = [{"scenario": scenario, "seed": seed, "lam": lam, "solver": "exact", "lr": 0.0, "passes": 0.0,
            **problem.test_metrics(th)}]
    for solver, lr in lrs.items():
        out += [{"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, "lr": lr, **r}
                for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, ACC_EVAL_GRID)]
    return out


def _extra():
    return {"acc_lr_grid": ACC_LR_GRID, "acc_tune_grid": ACC_TUNE_GRID, "acc_eval_grid": ACC_EVAL_GRID}


def _mu():
    return json.loads((C.RESULTS_DIR / "convex" / "settings.json").read_text(encoding="utf-8"))["mu"]


def convex_tune(jobs_n=6):
    mu, out = _mu(), C.RESULTS_DIR / "accuracy"
    keyed = [(f"acc_tune_l{lam:g}_{s}_{m}", (s, m, mu, lam)) for lam in X.LAMBDAS for s in C.SCENARIOS for m in C.DEV_MASKS]
    d = pd.DataFrame([r for chunk in X._cached(convex_tune_job, keyed, C.CACHE_DIR / "convex_acc", jobs_n, _extra()) for r in chunk])
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "convex_tuning.csv", index=False)
    t = d[d.solver != "exact"].copy()
    t["score"] = t.validation_accuracy_pct.where(~t.get("diverged", pd.Series(False, index=t.index)).fillna(False).astype(bool), 0.0)
    sel = t[t.passes.isin(ACC_SCORE_PASSES)].groupby(["lam", "scenario", "solver", "lr"]).score.mean()
    chosen = {f"{lam:g}": {s: {solver: float(sel[lam, s, solver].idxmax()) for solver in ACC_LR_GRID}
                           for s in C.SCENARIOS} for lam in X.LAMBDAS}
    C.save_json(out / "convex_chosen_lr.json", {"rule": "max mean weighted validation accuracy at 5/10/20 passes, dev masks",
                                                "chosen": chosen, "mu": mu,
                                                "score": {f"{l:g}|{s}|{v}|{r:g}": float(x) for (l, s, v, r), x in sel.items()}})
    print("convex accuracy-tuned learning rates:", json.dumps(chosen), flush=True)
    return chosen


def convex_confirm(jobs_n=6, scenarios=("mnar_severe",)):
    mu, out = _mu(), C.RESULTS_DIR / "accuracy"
    chosen = json.loads((out / "convex_chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    keyed = [(f"acc_confirm_l{lam:g}_{s}_{m}", (s, m, mu, lam, chosen[f"{lam:g}"][s]))
             for lam in X.LAMBDAS for s in scenarios for m in CONFIRM_MASKS]
    d = pd.DataFrame([r for chunk in X._cached(convex_confirm_job, keyed, C.CACHE_DIR / "convex_acc", jobs_n, _extra()) for r in chunk])
    d.to_csv(out / "convex_confirm.csv", index=False)
    confirm_paired(d)
    return d


def confirm_paired(d=None):
    """SVRG minus each other solver at every budget, paired over confirmation masks (accuracy and 0-4 recall)."""
    from ppi_mnar import runs
    out = C.RESULTS_DIR / "accuracy"
    d = pd.read_csv(out / "convex_confirm.csv") if d is None else d
    r = runs.from_convex(d, "convex_accuracy", "validation_accuracy", "confirmation")
    passes = sorted(d[d.solver == "svrg"].passes.unique())
    p = pd.concat([runs.paired(r, "convex_accuracy", "svrg", c, passes, "same_budget", m)
                   for c in ACC_LR_GRID if c != "svrg" for m in ("accuracy_pct", "low_group_recall_pct")], ignore_index=True)
    p = p.rename(columns={"horizon": "passes"})[["scenario", "lam", "passes", "control", "metric", "n", "mean_delta",
                                                 "ci95_low", "ci95_high", "better"]]
    p.to_csv(out / "convex_confirm_paired.csv", index=False)
    return p


# ----------------------------------------------------------------------------- reference and grid-edge checks

def reference_job(scenario, seed, mu):
    """Exact soft-distillation solution on one mask: CE on labelled images (BBSE-weighted under MNAR, as in PPI) plus
    pool KL to the teacher, pool weight 1, the same L2 strength mu and preprocessing as the PPI solvers. A fully
    optimised reference for a different objective, not an equal-budget baseline."""
    C.configure_threads(1)
    problem, _ = X.mask_problem(scenario, seed, mu, 1.0, a_lab=1.0, a_qlab=0.0, a_pool=1.0)
    th, _ = X.exact(problem)
    return {"scenario": scenario, "seed": seed, "solver": "soft_distill_exact", **problem.test_metrics(th)}


def reference(jobs_n=6, scenarios=("mnar_severe",)):
    mu, out = _mu(), C.RESULTS_DIR / "accuracy"
    keyed = [(f"acc_ref_softdistill_{s}_{m}", (s, m, mu)) for s in scenarios for m in CONFIRM_MASKS]
    d = pd.DataFrame(X._cached(reference_job, keyed, C.CACHE_DIR / "convex_acc", jobs_n, _extra()))
    d.to_csv(out / "convex_reference.csv", index=False)
    return d


EDGE_LRS = {"svrg": (0.003, 0.01), "sgd_decay": (0.01, 0.03)}   # below the lower edge chosen under severe MNAR


def edge_job(scenario, seed, mu, lam):
    C.configure_threads(1)
    problem, (th, f, funcs, ses) = _problem(scenario, seed, mu, lam)
    return [{"scenario": scenario, "seed": seed, "lam": lam, "solver": solver, "lr": lr, **r}
            for solver, lrs in EDGE_LRS.items() for lr in lrs
            for r in X.solve(problem, solver, lr, seed, th, f, funcs, ses, ACC_TUNE_GRID)]


def edge_check(jobs_n=6):
    """Development masks only: does a learning rate below the grid's lower edge score higher on validation accuracy?
    Reported next to the original grid; the chosen learning rates are not changed by this check."""
    mu, out = _mu(), C.RESULTS_DIR / "accuracy"
    keyed = [(f"acc_edge_l{lam:g}_mnar_severe_{m}", ("mnar_severe", m, mu, lam)) for lam in X.LAMBDAS for m in C.DEV_MASKS]
    new = pd.DataFrame([r for chunk in X._cached(edge_job, keyed, C.CACHE_DIR / "convex_acc", jobs_n, {**_extra(), "edge": EDGE_LRS})
                        for r in chunk])
    old = pd.read_csv(out / "convex_tuning.csv")
    d = pd.concat([old[(old.scenario == "mnar_severe") & old.solver.isin(EDGE_LRS)].assign(extension=False),
                   new.assign(extension=True)])
    s = d[d.passes.isin(ACC_SCORE_PASSES)].groupby(["lam", "solver", "lr", "extension"]).validation_accuracy_pct.mean().reset_index()
    s.to_csv(out / "convex_edge_check.csv", index=False)
    return s
