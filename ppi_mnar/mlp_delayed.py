"""Supplementary MLP study: delayed snapshot start.

Bounded PPI at 16x for the first DELAY_START updates, then branch into bounded PPI, the standard snapshot or the light
snapshot, each with lr_after in DELAY_LRS chosen by validation accuracy (updates 200/350/500, development masks). The
bounded-PPI branch may lower its learning rate too, so a gain cannot come from the learning-rate drop alone. The cost of
the first DELAY_START updates and of every snapshot refresh is counted.

delayed_tune    choose lr_after per branch on development masks 200-203
delayed_study   the chosen branches on study masks 100-119; paired differences vs the bounded-PPI branch
"""

from __future__ import annotations

import json

import pandas as pd

from ppi_mnar import core as C
from ppi_mnar import mlp as M

DELAY_START = 100
DELAY_LRS = (2, 8, 16)
DELAY_ARMS = ("ppi", "snapshot_standard", "snapshot_light")
DELAY_LAST = 500


def delayed_points(n, arms=DELAY_ARMS, refresh=M.REFRESH):
    base = set(range(M.EVAL_EVERY, DELAY_LAST + 1, M.EVAL_EVERY))
    matched = {M.work_delayed(a, h, n, DELAY_START, refresh) // (2 * C.BATCH) for a in arms if a != "ppi" for h in M.HORIZONS}
    return sorted(base | matched)


def delayed_mask(scenario, seed, combos, refresh=M.REFRESH):
    """combos: (arm, lr_after) pairs; bounded PPI branches are also evaluated at matched-gradient checkpoints."""
    C.configure_threads(1)
    case = C.mask_case(scenario, seed)
    n = len(case["train"])
    out = []
    for arm, lr_after in combos:
        pts = delayed_points(n, refresh=refresh) if arm == "ppi" else list(range(M.EVAL_EVERY, DELAY_LAST + 1, M.EVAL_EVERY))
        out += [{"scenario": scenario, "seed": seed, "start": DELAY_START, "lr_after": lr_after, "refresh": refresh, **r}
                for r in M.train(case, arm, 16, pts, start=DELAY_START, lr_after=lr_after, refresh=refresh)]
    return out


def _run_delayed(masks, combos, cache_name, jobs_n):
    def plan(scenario, seed, cached):
        have = {(r["arm"], r["lr_after"]) for r in cached or ()}
        missing = [c for c in combos if c not in have]
        return (missing,) if missing else None

    def fn_wrap():
        return M.run_parallel(delayed_mask, [(s, m) for s in C.SCENARIOS for m in masks],
                              C.CACHE_DIR / cache_name, jobs_n, plan,
                              {"delay_start": DELAY_START, "delay_last": DELAY_LAST})
    return pd.DataFrame([r for chunk in fn_wrap() for r in chunk])


def delayed_tune(jobs_n=8):
    out = C.RESULTS_DIR / "accuracy"
    combos = [(a, lr) for a in DELAY_ARMS for lr in DELAY_LRS]
    d = _run_delayed(C.DEV_MASKS, combos, "delayed_tune", jobs_n)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "delayed_tuning.csv", index=False)
    score = d.validation_accuracy_pct.where(~d.diverged.astype(bool), 0.0)
    sel = score[d.updates.isin(M.HORIZONS)].groupby([d.arm, d.lr_after]).mean()
    chosen = {a: int(sel[a].idxmax()) for a in DELAY_ARMS}
    C.save_json(out / "delayed_chosen_lr.json", {"rule": "max mean validation accuracy at 200/350/500 updates, both scenarios, dev masks",
                                                 "start": DELAY_START, "chosen": chosen,
                                                 "score": {f"{a}@{l}": float(v) for (a, l), v in sel.items()}})
    print("delayed-start learning rates:", chosen, flush=True)
    return d, chosen


def delayed_paired(d, chosen, metric="accuracy_pct"):
    """Snapshot branch minus bounded-PPI branch (each at its chosen lr_after), same updates and same gradients."""
    from ppi_mnar import runs
    out = []
    for control_lr in sorted({chosen["ppi"], 16}):
        sub = d[(d.arm != "ppi") | (d.lr_after == control_lr)]
        sub = sub[(sub.arm == "ppi") | (sub.lr_after == sub.arm.map(chosen))]
        r = runs.from_mlp(sub, "mlp_delayed")
        for arm in DELAY_ARMS[1:]:
            for cond in ("same_updates", "same_budget"):
                out.append(runs.paired(r, "mlp_delayed", arm, "ppi", M.HORIZONS, cond, metric, by=("scenario",))
                           .assign(lr_after=chosen[arm], control_lr_after=control_lr))
    p = pd.concat(out, ignore_index=True).rename(columns={"treatment": "arm"})
    return p[["scenario", "arm", "lr_after", "control_lr_after", "horizon", "condition", "metric", "n", "mean_delta",
              "ci95_low", "ci95_high", "better"]]


def delayed_study(jobs_n=4):
    out = C.RESULTS_DIR / "accuracy"
    chosen = json.loads((out / "delayed_chosen_lr.json").read_text(encoding="utf-8"))["chosen"]
    combos = sorted({("ppi", 16), *((a, chosen[a]) for a in DELAY_ARMS)})
    d = _run_delayed(C.STUDY_MASKS, combos, "delayed_study", jobs_n)
    d.to_csv(out / "delayed_study.csv", index=False)
    p = pd.concat([delayed_paired(d, chosen, m) for m in C.METRICS])
    p.to_csv(out / "delayed_paired.csv", index=False)
    return d, p

