"""Cost-accounting check for the precomputed-correction baseline (ASGD+PC).

The paper charges ASGD+PC one effective pass (M = N + n item gradients) for its precomputation and counts every
sampled component toward its budget. Its precomputed correction touches only the n labelled items, and at lambda 1
the labelled components it samples need no gradient. This study reruns ASGD+PC and SVRG with the original problems,
seeds and learning rates on a 0.25-pass checkpoint grid, so the trajectories are the saved ones, and counts the
sampled labelled components. For ASGD+PC each checkpoint carries
    passes           the paper's convention, one pass for precomputation plus every sampled component
    adjusted_passes  n / M for precomputation plus only the sampled pool components
The precomputation is a single matrix product over the labelled items with no softmax, so n / M is itself an upper
bound on its work. SVRG's cost is unchanged (adjusted_passes = passes).

Studies, all at lambda 1 and the learning rates chosen in the original runs:
    label_fraction    masks 180-199 at 1, 5, 10 and 20% visibility, SVRG and ASGD+PC (precision-tuned)
    precision_budget  masks 160-179 at 5%, SVRG and ASGD+PC (precision-tuned)
    accuracy          masks 140-159 at 5%, ASGD+PC (accuracy-tuned); SVRG is read from results/accuracy/pc_confirm.csv

Run `python run.py cost_accounting --jobs 6`; outputs go to results/cost_accounting/.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy import stats

from ppi_mnar import core as C, convex as X
from ppi_mnar import convex_accuracy as CA
from ppi_mnar import label_fraction as LF
from ppi_mnar import precision_budget as P

OUT = C.RESULTS_DIR / "cost_accounting"
CACHE = C.CACHE_DIR / "cost_accounting"
SCENARIO = "mnar_severe"
STEP = 0.25
BUDGET = 50.0
CHECKPOINTS = CA.ACC_EVAL_GRID
PC = "sgd_avg_pc"


def _grid(problem, solver):
    """0.25-pass checkpoints through the budget. ASGD+PC continues until its adjusted cost passes the budget, with
    extra checkpoints where its expected adjusted cost equals each original checkpoint."""
    if solver != PC:
        return tuple(float(g) for g in np.round(np.arange(STEP, BUDGET + 1e-9, STEP), 2))
    r = problem.n / problem.M
    to_reported = lambda p: 1 + (p - r) / (1 - r)
    grid = set(np.round(np.arange(STEP, to_reported(BUDGET) + 2 * STEP, STEP), 2).tolist())
    grid |= {round(to_reported(p), 4) for p in CHECKPOINTS}
    return tuple(sorted(float(g) for g in grid))


def _instrument(problem):
    """Count sampled and sampled-labelled components; snapshot the counts at every recorded checkpoint."""
    count, seen = {"sampled": 0, "labelled": 0}, []
    grad_pc, metrics = problem.batch_grad_pc, problem.test_metrics

    def batch_grad_pc(th, items, variant="pc"):
        count["sampled"] += len(items)
        count["labelled"] += int((items < problem.n).sum())
        return grad_pc(th, items, variant)

    def test_metrics(th):
        seen.append(dict(count))
        return metrics(th)

    problem.batch_grad_pc, problem.test_metrics = batch_grad_pc, test_metrics
    return seen


def job(study, fraction, seed, solver, lr):
    C.configure_threads(1)
    if study == "label_fraction":
        problem, (th, f, funcs, ses) = LF._problem(fraction, seed, LF.COMMON_MU, 1.0)
    else:
        problem, (th, f, funcs, ses) = CA._problem(SCENARIO, seed, CA._mu(), 1.0)
    seen = _instrument(problem)
    rows = X.solve(problem, solver, lr, seed, th, f, funcs, ses, _grid(problem, solver))
    out = []
    for i, r in enumerate(rows):
        c = seen[i] if i < len(seen) else {"sampled": math.nan, "labelled": math.nan}
        if solver == PC:
            adjusted = (problem.n + c["sampled"] - c["labelled"]) / problem.M
            reported = 1 + c["sampled"] / problem.M
        else:
            adjusted = reported = r["passes"]
        out.append({"study": study, "fraction": fraction, "seed": seed, "solver": solver, "lr": lr,
                    "n": problem.n, "M": problem.M, "sampled": c["sampled"], "labelled_sampled": c["labelled"],
                    "reported_work_passes": reported, "adjusted_passes": adjusted, **r})
    return out


def _tasks():
    tasks = []
    for fraction in LF.FRACTIONS:
        lrs = json.loads((LF.OUT / f"fraction_{fraction:.2f}" / "chosen.json").read_text())["chosen"]["1"]
        tasks += [(f"lf_f{fraction:g}_s{m}_{s}", ("label_fraction", fraction, m, s, lrs[s]))
                  for m in LF.MASKS for s in ("svrg", PC)]
    lrs = json.loads((P.OUT / "chosen_lr.json").read_text())["chosen"]["1"]
    tasks += [(f"pb_s{m}_{s}", ("precision_budget", 0.05, m, s, lrs[s])) for m in P.PB_MASKS for s in ("svrg", PC)]
    lr = json.loads((C.RESULTS_DIR / "accuracy" / "pc_chosen_lr.json").read_text())["chosen"]["1"][PC]
    tasks += [(f"acc_s{m}_{PC}", ("accuracy", 0.05, m, PC, lr)) for m in range(140, 160)]
    return tasks


def collect(jobs_n=6, tasks=None):
    chunks = X._cached(job, tasks or _tasks(), CACHE, jobs_n, {"step": STEP, "budget": BUDGET, "study": "cost_accounting_v1"})
    return pd.DataFrame([r for chunk in chunks for r in chunk])


# ----------------------------------------------------------------------------- checks and summaries

def _saved():
    """The original runs at the original checkpoints, lambda 1."""
    lf = pd.concat([pd.read_csv(p) for p in sorted(LF.OUT.glob("fraction_*/confirm.csv"))], ignore_index=True)
    lf = lf.assign(study="label_fraction")
    pb = pd.read_csv(P.OUT / "confirm.csv").assign(study="precision_budget", fraction=0.05)
    acc = pd.read_csv(C.RESULTS_DIR / "accuracy" / "pc_confirm.csv").assign(study="accuracy", fraction=0.05)
    d = pd.concat([lf, pb, acc], ignore_index=True)
    return d[(d.lam == 1.0) & d.solver.isin(["svrg", PC])]


def reproduction(d):
    """Largest difference between the rerun and the saved runs at the original checkpoints."""
    s = _saved()
    keys = ["study", "fraction", "seed", "solver", "passes"]
    m = d[d.passes.isin(CHECKPOINTS)].merge(s, on=keys, suffixes=("", "_saved"))
    out = {"matched_rows": int(len(m))}
    for col in ("max_err_over_se", "accuracy_pct", "low_group_recall_pct"):
        out[f"max_abs_diff_{col}"] = float((m[col] - m[f"{col}_saved"]).abs().max())
    return out


def _sustain(times, ok, horizon):
    """First time from which every recorded checkpoint up to the horizon meets the target (inf if none)."""
    keep = times <= horizon + 1e-9
    t, o = times[keep], ok[keep]
    stay = o[::-1].cumprod()[::-1].astype(bool)
    return float(t[stay][0]) if stay.any() else math.inf


def sustain_table(d):
    """Per mask: passes to sustain each SE target, on the original checkpoints and on the fine grid, under the
    paper's accounting and the adjusted accounting. Medians keep right-censored masks as inf."""
    rows = []
    prec = d[d.study.isin(["label_fraction", "precision_budget"])]
    for (study, fraction, seed, solver), g in prec.groupby(["study", "fraction", "seed", "solver"]):
        g = g.sort_values("passes")
        for thr in P.SE_THRESHOLDS:
            ok = (g.max_err_over_se <= thr).to_numpy()
            coarse = g.passes.isin(CHECKPOINTS).to_numpy()
            rows.append({"study": study, "fraction": fraction, "seed": seed, "solver": solver, "threshold": thr,
                         "original_checkpoints": _sustain(g.passes.to_numpy()[coarse], ok[coarse], BUDGET),
                         "fine_reported": _sustain(g.passes.to_numpy(), ok, BUDGET),
                         "fine_adjusted": _sustain(g.adjusted_passes.to_numpy(), ok, BUDGET)})
    per_mask = pd.DataFrame(rows)
    cols = ["original_checkpoints", "fine_reported", "fine_adjusted"]
    summary = per_mask.groupby(["study", "fraction", "solver", "threshold"])[cols].agg(P._median)
    reached = per_mask.groupby(["study", "fraction", "solver", "threshold"])[cols].agg(lambda x: int(np.isfinite(x).sum()))
    return per_mask, summary.join(reached, rsuffix="_masks").reset_index()


def paired_sustain(per_mask):
    """Per mask SVRG minus ASGD+PC passes to sustain each target (fine grid), for masks where both sustain it."""
    w = per_mask.pivot_table(index=["study", "fraction", "seed", "threshold"], columns="solver",
                             values=["fine_reported", "fine_adjusted"]).reset_index()
    rows = []
    for (study, fraction, thr), g in w.groupby(["study", "fraction", "threshold"]):
        for acct in ("fine_reported", "fine_adjusted"):
            sv, pc = g[(acct, "svrg")].to_numpy(), g[(acct, PC)].to_numpy()
            rows.append({"study": study, "fraction": fraction, "threshold": thr, "accounting": acct,
                         "masks_svrg_cheaper": int((sv < pc).sum()), "masks_pc_cheaper": int((pc < sv).sum()),
                         "masks_tied": int((sv == pc).sum())})
    return pd.DataFrame(rows)


def accuracy_table(d):
    """SVRG minus ASGD+PC test accuracy at matched budgets (masks 140-159): paper's accounting, and ASGD+PC at the
    first checkpoint whose adjusted cost reaches the budget."""
    sv = pd.read_csv(C.RESULTS_DIR / "accuracy" / "pc_confirm.csv")
    sv = sv[(sv.lam == 1.0) & (sv.solver == "svrg")].set_index(["seed", "passes"])
    acc = d[d.study == "accuracy"]
    rows = []
    for budget in (5.0, 10.0, 20.0, 50.0):
        for acct in ("reported", "adjusted"):
            diffs, cost = [], []
            for seed, g in acc.groupby("seed"):
                g = g.sort_values("passes")
                if acct == "reported":
                    pick = g[np.isclose(g.passes, budget)].iloc[0]
                else:
                    pick = g[g.adjusted_passes >= budget - 1e-9].iloc[0]
                diffs.append(sv.loc[(seed, budget), "accuracy_pct"] - pick.accuracy_pct)
                cost.append(pick.adjusted_passes)
            x = np.asarray(diffs)
            half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
            rows.append({"budget": budget, "accounting": acct, "mean_diff_pp": x.mean(), "ci_low": x.mean() - half,
                         "ci_high": x.mean() + half, "masks_svrg_ahead": int((x > 0).sum()), "masks": len(x),
                         "pc_adjusted_cost_mean": float(np.mean(cost))})
    return pd.DataFrame(rows)


def run(jobs_n=6):
    OUT.mkdir(parents=True, exist_ok=True)
    d = collect(jobs_n)
    d.to_csv(OUT / "runs.csv", index=False)
    C.save_json(OUT / "reproduction.json", reproduction(d))
    per_mask, summary = sustain_table(d)
    per_mask.to_csv(OUT / "sustain_per_mask.csv", index=False)
    summary.to_csv(OUT / "sustain_summary.csv", index=False)
    paired_sustain(per_mask).to_csv(OUT / "sustain_paired.csv", index=False)
    accuracy_table(d).to_csv(OUT / "accuracy.csv", index=False)
    print(json.dumps(reproduction(d)), flush=True)
    print(summary.to_string(), flush=True)
    return d
