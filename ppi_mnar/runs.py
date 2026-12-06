"""One long table of every evaluated run (results/all_runs.csv) and one paired-comparison function used by all studies.

Columns
    experiment_id      mlp_study | mlp_delayed | convex_accuracy | convex_reference | convex_precision
    tuning_objective   validation_accuracy | suboptimality | none (exact solutions)
    split_role         study (masks 100-119) | confirmation (masks 120-139)
    model              mlp | logistic
    objective_variant  soft_distillation | ppi_unbounded | ppi_bounded | ppi_lambda0.5 | ppi_lambda1
    method             arm or solver; snapshot = whether the method uses an SVRG-style snapshot
    budget, budget_unit  per-image gradients (MLP) or effective passes (logistic), snapshot cost included
    updates            optimiser steps (MLP only)

Paired comparisons: same_updates matches the control at the same number of updates; same_budget matches it at the
largest evaluated budget not above the treatment's (MLP: floor(treatment gradients / 512) updates, because every
control is also evaluated there; logistic: the same pass count).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppi_mnar import core as C

SNAPSHOT_METHODS = {"snapshot_standard", "snapshot_light", "svrg_pool", "labelled_svrg", "svrg"}
MLP_OBJECTIVE = {"soft_distill": "soft_distillation", "ppi_unbounded": "ppi_unbounded"}
METRIC_COLS = ("accuracy_pct", "macro_f1", "low_group_recall_pct", "validation_accuracy_pct", "suboptimality",
               "max_err_over_se")


def _metrics(d):
    return {m: d[m] if m in d else np.nan for m in METRIC_COLS}


def from_mlp(d, experiment_id, split_role="study"):
    lr = d.lr_after if "lr_after" in d else d.lr_mult
    return pd.DataFrame({"experiment_id": experiment_id, "tuning_objective": "validation_accuracy", "split_role": split_role,
                         "model": "mlp", "objective_variant": d.arm.map(MLP_OBJECTIVE).fillna("ppi_bounded"),
                         "scenario": d.scenario, "lam": np.nan, "method": d.arm, "snapshot": d.arm.isin(SNAPSHOT_METHODS),
                         "lr": lr, "seed": d.seed, "updates": d.updates, "budget": d.gradient_examples.astype(float),
                         "budget_unit": "per_image_gradients", **_metrics(d),
                         "diverged": d.diverged.fillna(False).astype(bool) if "diverged" in d else False})


def from_convex(d, experiment_id, tuning_objective, split_role):
    exact = d.solver.isin(("exact", "soft_distill_exact"))
    lam = d.lam if "lam" in d else pd.Series(np.nan, index=d.index)
    variant = np.where(d.solver == "soft_distill_exact", "soft_distillation", "ppi_lambda" + lam.map(lambda x: f"{x:g}"))
    return pd.DataFrame({"experiment_id": experiment_id, "tuning_objective": np.where(exact, "none", tuning_objective),
                         "split_role": split_role, "model": "logistic", "objective_variant": variant,
                         "scenario": d.scenario, "lam": lam.where(d.solver != "soft_distill_exact"), "method": d.solver,
                         "snapshot": d.solver.isin(SNAPSHOT_METHODS), "lr": d.lr if "lr" in d else np.nan, "seed": d.seed,
                         "updates": np.nan, "budget": d.passes.where(~exact) if "passes" in d else np.nan,
                         "budget_unit": "effective_passes", **_metrics(d),
                         "diverged": d.diverged.fillna(False).astype(bool) if "diverged" in d else False})


def build(write=True):
    R, parts = C.RESULTS_DIR, []
    sources = ((R / "mlp" / "curves.csv", lambda d: from_mlp(d, "mlp_study")),
               (R / "accuracy" / "delayed_study.csv", lambda d: from_mlp(d, "mlp_delayed")),
               (R / "accuracy" / "convex_confirm.csv", lambda d: from_convex(d, "convex_accuracy", "validation_accuracy", "confirmation")),
               (R / "accuracy" / "convex_reference.csv", lambda d: from_convex(d, "convex_reference", "none", "confirmation")),
               (R / "convex" / "convergence.csv", lambda d: from_convex(d, "convex_precision", "suboptimality", "study")))
    for path, fn in sources:
        if path.is_file():
            parts.append(fn(pd.read_csv(path)))
    runs = pd.concat(parts, ignore_index=True)
    if write:
        runs.to_csv(R / "all_runs.csv", index=False)
    return runs


def paired(runs, experiment_id, treatment, control, horizons, condition="same_budget", metric="accuracy_pct",
           by=("scenario", "lam")):
    """treatment minus control per seed, paired 95% t interval, one row per group in by and horizon.

    horizon = the treatment's updates (MLP) or effective passes (logistic)."""
    d = runs[runs.experiment_id == experiment_id].assign(lam=lambda x: x.lam.fillna(-1.0))
    xcol = "updates" if d.model.iloc[0] == "mlp" else "budget"
    t, c = d[d.method == treatment], d[d.method == control]
    rows = []
    for keys, tg in t.groupby(list(by)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        cg = c
        for k, v in zip(by, keys):
            cg = cg[cg[k] == v]
        cseed = {s: g for s, g in cg.groupby("seed")}
        for h in horizons:
            diffs, cx = [], []
            for _, r in tg[tg[xcol] == h].sort_values("seed").iterrows():
                g = cseed[r.seed]
                m = g[g.updates == r.updates] if condition == "same_updates" else g[g.budget <= r.budget + 1e-9].nlargest(1, "budget")
                diffs.append(float(r[metric]) - float(m[metric].iloc[0]))
                cx.append(float(m[xcol].iloc[0]))
            row = dict(zip(by, keys))
            if "lam" in row and row["lam"] == -1.0:
                row["lam"] = np.nan
            rows.append({"experiment_id": experiment_id, **row, "treatment": treatment, "control": control,
                         "horizon": h, "condition": condition, "metric": metric,
                         "control_at": float(np.mean(cx)) if cx else np.nan, **C.paired_interval(diffs)})
    return pd.DataFrame(rows)
