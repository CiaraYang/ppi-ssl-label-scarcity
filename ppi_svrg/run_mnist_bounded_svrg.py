"""GYX's snapshot question on top of bounded PPI (same teacher, same masks).

Question (unchanged): does adding an SVRG snapshot to PPI give higher accuracy at the same number
of updates or the same gradient budget? The PPI base is bounded PPI (run_mnist_bounded_ppi.py): the
labelled-side KL in every rectifier term, at theta or at the snapshot, is capped at KL_CAP, so the
base no longer degrades with more updates. The pool term is unchanged.

Arms (every PPI-type arm uses the capped labelled term):
    soft_distill, ppi_only   controls; ppi_only here IS bounded PPI (also run to matched-budget checkpoints)
    original_svrg            GYX's archived PPI-SVRG, g_sup + beta * (A(snap) - L_b(snap))
    subsampled_svrg          GYX's light version (160-image snapshot correction, 1050-image anchor)
    svrg_pool                alpha = 1: textbook SVRG on the PPI pool term
    alpha_linear             alpha decays linearly from 1 to 0 over the run
Same gradient budget: the control's last checkpoint whose cumulative sample gradients do not
exceed the snapshot arm's, with every snapshot pool batch and anchor refresh counted.
"""

from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg import alpha_svrg
from ppi_svrg import run_mnist_bounded_ppi as bounded
from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import snapshots
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.run_mnist_missingness import budget_schedule, interval_row
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, STEPS, TEACHER

CONTROLS = {"ppi": "ppi_only", "distill": "soft_distill"}
ALPHA_ARMS = {"svrg_pool": ("constant", 1.0), "alpha_linear": ("linear", 1.0)}
SWEEP_ARMS = ("original_svrg", "subsampled_svrg")
TREATED = (*SWEEP_ARMS, *ALPHA_ARMS)
KL_CAP = bounded.KL_CAP
METRICS = base.METRICS
SUMMARY_KEYS = (*METRICS, "updates", "gradient_examples", "training_seconds")
initialize = base.initialize


def plan(steps):
    """Checkpoints for every arm and the matched-budget control checkpoints."""
    sweep, sweep_work = snapshots.sweep_plan(steps)
    alpha_work = alpha_svrg.work_schedule(fair.FAIR_PROTOCOL, max(steps))
    cap = max(alpha_work[max(steps)], *(sweep_work[a][max(steps)] for a in SWEEP_ARMS))
    protocol = replace(fair.FAIR_PROTOCOL, gradient_budget=cap)
    control_work = budget_schedule(protocol, "ipw_ppi")
    points = {f"step_{s}": s for s in steps}
    checkpoints = {c: dict(points) for c in CONTROLS.values()}
    treated_work = {**{a: sweep_work[a] for a in SWEEP_ARMS}, **{a: alpha_work for a in ALPHA_ARMS}}
    for arm, work in treated_work.items():
        for s in steps:
            for control in CONTROLS.values():
                checkpoints[control][f"{arm}_work_{s}"] = bisect_right(control_work, work[s]) - 1
    return {"protocol": protocol, "control_checkpoints": checkpoints, "sweep": {a: sweep[a] for a in SWEEP_ARMS},
            "points": points,
            "work": {**{c: control_work for c in CONTROLS.values()}, **treated_work}}


def contrasts(steps):
    rows = []
    for s in steps:
        point = f"step_{s}"
        for arm in TREATED:
            for short, control in CONTROLS.items():
                rows.append((f"{arm}_vs_{short}", "same_updates", s, (arm, point), (control, point)))
                rows.append((f"{arm}_vs_{short}", "same_work", s, (arm, point), (control, f"{arm}_work_{s}")))
        rows.append(("ppi_vs_distill", "same_updates", s, ("ppi_only", point), ("soft_distill", point)))
    return rows


def run_mask(root, scenario, seed, steps, teacher_steps, lr_mult=1.0):
    inputs = base.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    reference = {**reference, "adam_lr": reference["adam_lr"] * lr_mult}
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, reference["label_n"], scenario, seed)  # Y decides the mask only
    visible = revealed[0]
    train_visible = visible[train_map[visible] >= 0]
    logits, record = cf.cached_crossfit(root, scenario, seed, images, y, train_ids, train_visible, teacher_steps, test)
    data, ipw, validation, counts = fair.make_case(
        scenario, seed, images, logits, y, None, train_ids, train_map, reference["label_n"], "oracle", None,
        revealed_labels=revealed,
    )
    weights = torch.ones_like(ipw)
    digest = cf.tensor_digest(data[1])
    p = plan(steps)
    device = torch.device("cpu")
    scores = []

    def keep(method, rows):
        if cf.tensor_digest(data[1]) != digest:
            raise AssertionError("Arms must read identical teacher logits.")
        scores.extend({"scenario": scenario, "mask_seed": seed, "method": method, "teacher_logits_sha256": digest,
                       **{k: v for k, v in r.items() if k not in ("loss", "validation_ipw_loss")}} for r in rows)

    for control in CONTROLS.values():
        mode = "ipw_ppi" if control == "ppi_only" else "soft_distill"
        rows, _, _ = fair.fit(mode, data, weights, validation, test, p["protocol"], reference, seed, device, (), False,
                              fixed_checkpoints=p["control_checkpoints"][control], labelled_kl_cap=KL_CAP)
        keep(control, rows)
    for name, arm in p["sweep"].items():
        rows, _, _ = fair.fit(arm.mode, data, weights, validation, test, arm.protocol, reference, seed, device,
                              (), False, fixed_checkpoints=p["points"], snapshot_batch_size=arm.correction_size,
                              labelled_kl_cap=KL_CAP)
        keep(name, rows)
    for arm, schedule in ALPHA_ARMS.items():
        keep(arm, alpha_svrg.fit_alpha(schedule, data, weights, test, fair.FAIR_PROTOCOL, reference, seed, device,
                                       p["points"], labelled_kl_cap=KL_CAP))
    return {"teacher": {"scenario": scenario, "mask_seed": seed, "train_labels": len(train_visible),
                        "train_labels_0_4": int((y[train_visible] < 5).sum()),
                        "oof_accuracy_on_visible_pct": record["audit"]["oof_accuracy_on_visible_pct"],
                        "pool_logits_sha256": digest, **record.get("teacher_test", {})},
            "scores": scores}


def uniform(rows):
    """Same columns on every row (alpha columns are blank for the non-alpha arms)."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return [{k: r.get(k, "") for k in keys} for r in rows]


def write_results(out, cases, steps):
    scores = [r for c in cases for r in c["scores"]]
    lookup = {(r["method"], r["checkpoint"], r["mask_seed"]): r for r in scores}
    seeds = sorted({r["mask_seed"] for r in scores})
    summary, paired = [], []
    for method, point in sorted({(r["method"], r["checkpoint"]) for r in scores}):
        rows = [lookup[method, point, s] for s in seeds]
        extra = {"mean_alpha": float(np.mean([r["mean_alpha"] for r in rows]))} if "mean_alpha" in rows[0] else {}
        summary.append({"method": method, "checkpoint": point, "masks": len(seeds),
                        **{k: float(np.mean([r[k] for r in rows])) for k in SUMMARY_KEYS}, **extra})
    for name, condition, step, (t_method, t_point), (c_method, c_point) in contrasts(steps):
        treated, control = lookup[t_method, t_point, seeds[0]], lookup[c_method, c_point, seeds[0]]
        if condition == "same_work" and control["gradient_examples"] > treated["gradient_examples"]:
            raise AssertionError("A same-work control must not use more gradients than the snapshot arm.")
        for metric in METRICS:
            diffs = [lookup[t_method, t_point, s][metric] - lookup[c_method, c_point, s][metric] for s in seeds]
            paired.append({"contrast": name, "condition": condition, "horizon": step,
                           "treated_updates": treated["updates"], "treated_gradient_examples": treated["gradient_examples"],
                           "control_updates": control["updates"], "control_gradient_examples": control["gradient_examples"],
                           **interval_row(diffs, metric)})
    fair.write_csv(out / "scores.csv", uniform(scores))
    fair.write_csv(out / "summary.csv", uniform(summary))
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "crossfit_teachers.csv", [c["teacher"] for c in cases])


def run(args, scenario="mnar_severe"):
    quick = getattr(args, "quick", False)
    steps = (200,) if quick else STEPS
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    teacher_steps = 60 if quick else TEACHER["steps"]
    lr_mult = float(getattr(args, "lr_mult", 1.0))
    out = args.out / (f"bounded_svrg_{scenario}" if lr_mult == 1 else f"bounded_svrg_lr{lr_mult:g}_{scenario}")
    out.mkdir(parents=True, exist_ok=True)
    p = plan(steps)
    design = {"version": "mnist-bounded-svrg-1", "labelled_kl_cap": KL_CAP,
              **({"adam_lr_multiplier": lr_mult} if lr_mult != 1 else {}), "crossfit": cf.CROSSFIT_VERSION, "folds": cf.FOLDS,
              "fold_seed": cf.FOLD_SEED, "quick": quick, "scenario": scenario, "mask_seeds": list(seeds),
              "steps": list(steps), "alpha_arms": {k: list(v) for k, v in ALPHA_ARMS.items()},
              "alpha_ema_decay": alpha_svrg.EMA_DECAY, "anchor_stream": alpha_svrg.ANCHOR_STREAM,
              "control_checkpoints": {c: {k: {"updates": s, "gradient_examples": p["work"][c][s]} for k, s in cps.items()}
                                      for c, cps in p["control_checkpoints"].items()},
              "treated_gradient_examples": {a: {f"step_{s}": p["work"][a][s] for s in steps} for a in TREATED},
              "teacher_training": {**TEACHER, "steps": teacher_steps}, "protocol": asdict(fair.FAIR_PROTOCOL),
              "train_weights": "ones", "external_teacher": "none",
              "python": platform.python_version(), "torch": str(torch.__version__)}
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        cases, pending = {}, {}
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"), initializer=initialize,
                                 initargs=(args.data_dir, args.reference_run, args.threads)) as pool:
            for seed in seeds:
                path = out / f"case_{seed}.json"
                if path.is_file():
                    cases[seed] = json.loads(path.read_text(encoding="utf-8"))
                else:
                    pending[pool.submit(run_mask, args.out, scenario, seed, steps, teacher_steps, lr_mult)] = (seed, path)
            for future in as_completed(pending):
                seed, path = pending[future]
                cases[seed] = future.result()
                fair.save_json(path, cases[seed])
                print(f"bounded_svrg {scenario} mask {seed} complete ({len(cases)}/{len(seeds)})", flush=True)
        write_results(out, [cases[m] for m in seeds], steps)
    print(f"Saved bounded snapshot results under {out}", flush=True)
