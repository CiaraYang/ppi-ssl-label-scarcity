"""Snapshot study with the equal-label-budget teacher: is adding an SVRG snapshot to PPI worth it?

Research question (unchanged from the PPI-SVRG report): under severe MNAR (main) and MCAR (check), does adding an SVRG
snapshot to PPI give higher accuracy at the same number of updates, or at the same gradient budget?
Only the teacher changes: instead of the archived 30,000-label teacher, every arm reads the
pool-wide OOF cross-fit logits of ppi_svrg/crossfit.py, trained only on the student's own visible
labels (the same cache as run_mnist_crossfit.py, so the same predictions).

Arms (same visible labels, OOF logits, student initialisation, batch streams and beta schedule):
    soft_distill     CE(visible) + beta * KD(pool batch)
    ppi_only         CE(visible) + beta * (KD(pool batch) - KD(visible batch))
    original_svrg    PPI with a snapshot control variate on the pool term (anchor 1500, refresh 11)
    subsampled_svrg  light snapshot: 160-image correction batch, anchor 1050

Comparisons, each for PPI-SVRG vs PPI-only and PPI-SVRG vs soft distillation:
    same_updates  both at 200 / 350 / 500 updates
    same_work     the control's last checkpoint whose cumulative sample gradients do not exceed the
                  snapshot arm's at that horizon; the snapshot arm's work includes every anchor refresh.
All arms are unweighted. The visible labels are a class-biased sample (mostly digits 5-9); neither
cross-fitting nor the snapshot removes that selection bias.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_crossfit as base
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import snapshots
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.run_mnist_missingness import interval_row
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, STEPS, TEACHER

SCENARIO = "mnar_severe"
ARMS = ("soft_distill", "ppi_only", "original_svrg", "subsampled_svrg")
METRICS = base.METRICS
SUMMARY_KEYS = (*METRICS, "updates", "gradient_examples", "training_seconds")
CONTROLS = {"ppi": "ppi_only", "distill": "soft_distill"}
TEACHER_NAME = base.TEACHER_NAME
initialize = base.initialize


def plan(steps):
    arms, work = snapshots.sweep_plan(steps)
    return {name: arms[name] for name in ARMS}, work


def contrasts(steps):
    rows = []
    for step in steps:
        point = f"step_{step}"
        for variant in snapshots.VARIANTS:
            for short, control in CONTROLS.items():
                rows.append((f"{variant}_vs_{short}", "same_updates", step, (variant, point), (control, point)))
                rows.append((f"{variant}_vs_{short}", "same_work", step, (variant, point),
                             (control, f"{variant}_work_{step}")))
        rows.append(("ppi_vs_distill", "same_updates", step, ("ppi_only", point), ("soft_distill", point)))
    return rows


def run_mask(root, scenario, seed, steps, teacher_steps):
    inputs = base.inputs
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, None, reference["label_n"], scenario, seed)  # Y decides the mask only
    visible = revealed[0]
    train_visible = visible[train_map[visible] >= 0]
    logits, record = cf.cached_crossfit(root, scenario, seed, images, y, train_ids, train_visible, teacher_steps, test)
    data, ipw, validation, counts = fair.make_case(
        scenario, seed, images, logits, y, None, train_ids, train_map, reference["label_n"], "oracle", None,
        revealed_labels=revealed,
    )
    counts["simulation_only_oracle_ipw_ess"] = counts.pop("train_ipw_ess")
    counts["simulation_only_oracle_ipw_max_weight"] = counts.pop("train_ipw_max_weight")
    counts.pop("validation_ipw_ess")
    weights = torch.ones_like(ipw)
    digest = cf.tensor_digest(data[1])
    arms, _ = plan(steps)
    scores = []
    for name, arm in arms.items():
        if cf.tensor_digest(data[1]) != digest:
            raise AssertionError("Arms must read identical teacher logits.")
        rows, _, _ = fair.fit(arm.mode, data, weights, validation, test, arm.protocol, reference, seed,
                              torch.device("cpu"), (), False, fixed_checkpoints=arm.checkpoints,
                              snapshot_batch_size=arm.correction_size)
        scores.extend({"scenario": scenario, "mask_seed": seed, "teacher": TEACHER_NAME, "method": name,
                       "teacher_logits_sha256": digest,
                       **{k: v for k, v in row.items() if k not in ("loss", "validation_ipw_loss")}} for row in rows)
    teacher = {"scenario": scenario, "mask_seed": seed, "train_labels": len(train_visible),
               "train_labels_0_4": int((y[train_visible] < 5).sum()),
               "oof_accuracy_on_visible_pct": record["audit"]["oof_accuracy_on_visible_pct"],
               "pool_logits_sha256": digest, **record.get("teacher_test", {})}
    return {"split": counts, "teacher": teacher, "scores": scores}


def write_results(out, cases, steps, work):
    scores = [r for c in cases for r in c["scores"]]
    lookup = {(r["method"], r["checkpoint"], r["mask_seed"]): r for r in scores}
    seeds = sorted({r["mask_seed"] for r in scores})
    summary, paired = [], []
    for method, point in sorted({(r["method"], r["checkpoint"]) for r in scores}):
        rows = [lookup[method, point, s] for s in seeds]
        summary.append({"method": method, "checkpoint": point, "masks": len(seeds),
                        **{k: float(np.mean([r[k] for r in rows])) for k in SUMMARY_KEYS}})
    for name, condition, step, (t_method, t_point), (c_method, c_point) in contrasts(steps):
        treated, control = lookup[t_method, t_point, seeds[0]], lookup[c_method, c_point, seeds[0]]
        if control["gradient_examples"] > treated["gradient_examples"] and condition == "same_work":
            raise AssertionError("A same-work control must not use more gradients than the snapshot arm.")
        for metric in METRICS:
            diffs = [lookup[t_method, t_point, s][metric] - lookup[c_method, c_point, s][metric] for s in seeds]
            paired.append({"contrast": name, "condition": condition, "horizon": step,
                           "treated_updates": treated["updates"], "treated_gradient_examples": treated["gradient_examples"],
                           "control_updates": control["updates"], "control_gradient_examples": control["gradient_examples"],
                           **interval_row(diffs, metric)})
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "crossfit_teachers.csv", [c["teacher"] for c in cases])
    fair.write_csv(out / "split_counts.csv", [c["split"] for c in cases])


def output_dir(root, scenario):
    return root / ("crossfit_svrg" if scenario == SCENARIO else f"crossfit_svrg_{scenario}")


def run(args, scenario=SCENARIO):
    quick = getattr(args, "quick", False)
    steps = (200,) if quick else STEPS
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    teacher_steps = 60 if quick else TEACHER["steps"]
    out = output_dir(args.out, scenario)
    out.mkdir(parents=True, exist_ok=True)
    arms, work = plan(steps)
    design = {"version": "mnist-crossfit-svrg-1", "crossfit": cf.CROSSFIT_VERSION, "folds": cf.FOLDS,
              "fold_seed": cf.FOLD_SEED, "quick": quick, "scenario": scenario, "mask_seeds": list(seeds),
              "steps": list(steps), "arms": list(ARMS),
              "snapshot_variants": {"original_svrg": {"anchor": fair.FAIR_PROTOCOL.anchor_size,
                                                      "refresh_interval": fair.FAIR_PROTOCOL.refresh_interval},
                                    "subsampled_svrg": dict(zip(("correction_batch", "anchor"),
                                                                snapshots.CANDIDATES[snapshots.SWEEP_CANDIDATE]))},
              "method_checkpoints": {name: {key: {"updates": step, "gradient_examples": work[name][step]}
                                            for key, step in arm.checkpoints.items()} for name, arm in arms.items()},
              "same_work_rule": "control's last checkpoint with gradient_examples <= snapshot arm's, refreshes included",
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
                    pending[pool.submit(run_mask, args.out, scenario, seed, steps, teacher_steps)] = (seed, path)
            for future in as_completed(pending):
                seed, path = pending[future]
                cases[seed] = future.result()
                fair.save_json(path, cases[seed])
                print(f"crossfit_svrg {scenario} mask {seed} complete ({len(cases)}/{len(seeds)})", flush=True)
        write_results(out, [cases[m] for m in seeds], steps, work)
    print(f"Saved cross-fit snapshot results under {out}", flush=True)
