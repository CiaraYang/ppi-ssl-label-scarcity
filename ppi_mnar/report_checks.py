"""Read-only checks of report pairing, censoring, reference accuracy and figure data. No training."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy.stats import t
from ppi_mnar import core as C, runs


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def check_results():
    R = C.RESULTS_DIR
    d = pd.read_csv(R / "precision_budget/confirm.csv")
    raw = d[d.solver != "exact"]
    require(set(d.seed) == set(range(160, 180)), "Precision confirmation masks changed")
    require(raw.solver.nunique() == 10, "Expected all ten precision methods")
    require(not d.duplicated(["lam", "solver", "seed", "passes"]).any(), "Duplicate confirmation rows")
    require(len(raw) == 4000 and raw.groupby(["lam", "solver", "seed"]).size().eq(10).all(), "Incomplete precision study")
    chosen = json.loads((R / "precision_budget/chosen_lr.json").read_text())["chosen"]
    for (lam, solver), g in raw.groupby(["lam", "solver"]):
        require(g.lr.eq(chosen[f"{lam:g}"][solver]).all(), f"Unselected learning rate: {lam}, {solver}")
    ref = pd.read_csv(R / "precision_budget/reference_check.csv")
    require(len(ref) == 40 and np.isfinite(ref.gap_bound).all() and ref.gap_bound.le(1e-7).all(), "Inaccurate/missing reference")
    require(np.isfinite(raw.objective_gap_signed).all(), "Non-finite signed objective gap")
    require(raw.objective_gap_signed.min() >= -1e-7, "An iterate is substantially below the reference")

    # Independently reconstruct first and persistent attainment. Never discard non-attainment from the median.
    th = pd.read_csv(R / "precision_budget/passes_to_threshold.csv")
    for _, r in th.iterrows():
        col = "max_err_over_se" if r.metric == "functional_se" else "objective_gap_signed"
        hits, sustained = [], []
        for _, g in raw[(raw.lam == r.lam) & (raw.solver == r.solver)].groupby("seed"):
            g = g.sort_values("passes")
            ok = g[col].to_numpy() <= r.threshold
            later = np.logical_and.accumulate(ok[::-1])[::-1]
            budgets = g.passes.to_numpy()
            hits.append(budgets[ok][0] if ok.any() else np.inf)
            sustained.append(budgets[later][0] if later.any() else np.inf)
        require(r.masks == 20 and r.reached_first == np.isfinite(hits).sum()
                and r.reached_stay == np.isfinite(sustained).sum(), "Incorrect attainment count")
        require(np.isclose(np.median(hits), r.median_first) and np.isclose(np.median(sustained), r.median_stay),
                "Threshold median drops censored masks or uses wrong persistence rule")

    paired = pd.read_csv(R / "precision_budget/paired.csv")
    for _, r in paired.iterrows():
        p = raw[(raw.lam == r.lam) & (raw.passes == r.passes)].pivot(index="seed", columns="solver", values=r.metric)
        diff = p[r.treatment] - p[r.control]
        half = t.ppf(.975, len(diff)-1) * diff.std(ddof=1) / np.sqrt(len(diff))
        require(r.n == 20 and np.allclose([r.mean_delta, r.ci95_low, r.ci95_high],
                                         [diff.mean(), diff.mean()-half, diff.mean()+half], atol=1e-10), "Incorrect paired interval")

    unified = runs.build(write=False)
    require(not unified.duplicated(["experiment_id", "scenario", "lam", "method", "lr", "seed", "updates", "budget"]).any(),
            "Duplicate keys in unified table")
    require(unified[unified.experiment_id == "adam_noise"].budget_unit.eq("update_passes").all(), "Noise mislabelled as compute cost")
    require(unified[(unified.experiment_id == "precision_budget") & (unified.method != "exact")]
            .objective_gap_signed.notna().all(), "Signed gaps missing from unified table")
    for experiment, path, treatment_col, horizon_col in (
            ("convex_pc", R / "accuracy/pc_paired.csv", "treatment", "passes"),
            ("mlp_study", R / "mlp/paired.csv", "arm", "horizon")):
        saved = pd.read_csv(path)
        if experiment == "mlp_study":
            saved = saved[(saved.condition == "same_budget") & saved.arm.isin(["snapshot_standard", "snapshot_light"])]
        else:
            saved = saved[(saved.treatment == "svrg") & saved.control.isin(["sgd_avg", "sgd_avg_pc", "adam"])]
        for (method, control, metric), rows in saved.groupby([treatment_col, "control", "metric"]):
            by = ("scenario",) if experiment == "mlp_study" else ("scenario", "lam")
            p = runs.paired(unified, experiment, method, control, sorted(rows[horizon_col].unique()), metric=metric, by=by)
            keys = ["scenario", "horizon"] if experiment == "mlp_study" else ["lam", "horizon"]
            merged = p.merge(rows.rename(columns={horizon_col: "horizon"}), on=keys, suffixes=("_new", "_saved"), validate="one_to_one")
            require(len(merged) == len(rows), "Missing paired comparison")
            for field in ("mean_delta", "ci95_low", "ci95_high", "n"):
                require(np.allclose(merged[f"{field}_new"], merged[f"{field}_saved"], atol=1e-10),
                        f"Pairing changed: {experiment}, {method}, {field}")
    print(f"Checked {len(unified):,} result rows, thresholds, reference bounds and paired intervals.", flush=True)


def check_artifacts():
    from ppi_mnar import paper_figures
    F = paper_figures.OUT
    for name, recompute in paper_figures.FIGURES.items():
        for suffix in (".png", ".pdf"):
            require((F / (name + suffix)).stat().st_size > 1000, f"Missing or empty figure {name}{suffix}")
        saved = pd.read_csv(F / "data" / f"{name}.csv")
        require(len(saved) > 0, f"Missing plotted data: {name}")
        pd.testing.assert_frame_equal(saved, recompute(), check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-10,
                                      obj=f"plotted data of {name} (rerun `python run.py paper_figures`)")
    pd.testing.assert_frame_equal(pd.read_csv(C.RESULTS_DIR / "all_runs.csv"), runs.build(write=False),
                                  check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-10)
    print(f"Checked the {len(paper_figures.FIGURES)} report figures (PDF, PNG, plotted data against results/) "
          "and the unified results table.", flush=True)


def run():
    check_results()
    check_artifacts()
