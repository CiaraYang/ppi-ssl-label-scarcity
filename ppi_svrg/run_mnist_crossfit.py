"""Equal-label-budget study: does the PPI correction beat soft distillation with the same teacher?

The whole project sees only the student's visible labels. The teacher is the pool-wide OOF
cross-fit teacher of ppi_svrg/crossfit.py, trained on exactly those labels. No external labels,
archived teacher checkpoint or archived teacher logits are read.

Arms (all with the same visible labels, OOF logits, student initialisation, batch orders, update
counts and beta schedule; only the loss differs):
    supervised    CE(visible labels)
    soft_distill  CE(visible labels) + beta * KD(pool batch)
    ppi_only      CE(visible labels) + beta * (KD(pool batch) - KD(visible batch))
Labelled images stay in the pool. All arms are unweighted. Under severe MNAR the visible labels
are a class-biased sample; cross-fitting does not remove that selection bias. The mask simulator
uses the true labels only to decide which labels are revealed; the oracle inclusion
probabilities appear only in the reported effective sample size (a simulation diagnostic).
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
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import snapshots
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.run_mnist_missingness import interval_row
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, SCENARIOS, STEPS, TEACHER

ARMS = ("supervised", "soft_distill", "ppi_only")
MODES = {"supervised": "ipw", "soft_distill": "soft_distill", "ppi_only": "ipw_ppi"}
METRICS = ("accuracy_pct", "macro_f1", "low_group_recall_pct")
CONTRASTS = (("ppi_vs_distill", "ppi_only", "soft_distill"),
             ("distill_vs_supervised", "soft_distill", "supervised"),
             ("ppi_vs_supervised", "ppi_only", "supervised"))
TEACHER_NAME = "crossfit_oof_k5"


def initialize(data_dir, reference_dir, threads):
    global inputs
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    inputs = cf.read_student_inputs(data_dir, reference_dir)


def run_mask(root, scenario, seed, steps, teacher_steps):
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
    protocol = snapshots.sweep_plan(steps)[0]["ppi_only"].protocol
    points = {f"step_{s}": s for s in steps}
    weights = torch.ones_like(ipw)
    teacher_digest = cf.tensor_digest(data[1])
    scores = []
    for arm in ARMS:
        if cf.tensor_digest(data[1]) != teacher_digest:
            raise AssertionError("Arms must read identical teacher logits.")
        rows, _, _ = fair.fit(MODES[arm], data, weights, validation, test, protocol, reference, seed,
                              torch.device("cpu"), (), False, fixed_checkpoints=points)
        scores.extend({"scenario": scenario, "mask_seed": seed, "teacher": TEACHER_NAME, "method": arm,
                       "teacher_logits_sha256": teacher_digest if arm != "supervised" else "",
                       **{k: v for k, v in row.items() if k not in ("loss", "validation_ipw_loss")}} for row in rows)
    audit = record["audit"]
    teacher = {"scenario": scenario, "mask_seed": seed, "train_labels": len(train_visible),
               "train_labels_0_4": int((y[train_visible] < 5).sum()),
               "oof_accuracy_on_visible_pct": audit["oof_accuracy_on_visible_pct"],
               "pool_logits_sha256": cf.tensor_digest(data[1]), **record.get("teacher_test", {})}
    return {"split": counts, "teacher": teacher, "folds": [{"scenario": scenario, "mask_seed": seed, **f}
                                                           for f in audit["folds"]], "scores": scores}


def write_results(out, cases, steps):
    scores = [r for c in cases for r in c["scores"]]
    lookup = {(r["scenario"], r["method"], r["checkpoint"], r["mask_seed"]): r for r in scores}
    summary, paired = [], []
    for scenario in SCENARIOS:
        seeds = sorted({r["mask_seed"] for r in scores if r["scenario"] == scenario})
        for step in steps:
            point = f"step_{step}"
            for arm in ARMS:
                rows = [lookup[scenario, arm, point, s] for s in seeds]
                summary.append({"scenario": scenario, "method": arm, "updates": step, "masks": len(seeds),
                                **{m: float(np.mean([r[m] for r in rows])) for m in METRICS}})
            for name, treated, control in CONTRASTS:
                for metric in METRICS:
                    diffs = [lookup[scenario, treated, point, s][metric] - lookup[scenario, control, point, s][metric]
                             for s in seeds]
                    paired.append({"scenario": scenario, "contrast": name, "updates": step, **interval_row(diffs, metric)})
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "crossfit_teachers.csv", [c["teacher"] for c in cases])
    fair.write_csv(out / "crossfit_folds.csv", [f for c in cases for f in c["folds"]])
    fair.write_csv(out / "split_counts.csv", [c["split"] for c in cases])


def run(args):
    quick = getattr(args, "quick", False)
    steps = (200,) if quick else STEPS
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    teacher_steps = 60 if quick else TEACHER["steps"]
    out = args.out / "crossfit_study"
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-crossfit-equal-budget-1", "crossfit": cf.CROSSFIT_VERSION, "folds": cf.FOLDS,
              "fold_seed": cf.FOLD_SEED, "quick": quick, "scenarios": list(SCENARIOS), "mask_seeds": list(seeds),
              "steps": list(steps), "arms": list(ARMS), "teacher_training": {**TEACHER, "steps": teacher_steps},
              "protocol": asdict(fair.FAIR_PROTOCOL), "train_weights": "ones",
              "external_teacher": "none", "python": platform.python_version(), "torch": str(torch.__version__)}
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
            for scenario in SCENARIOS:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        future = pool.submit(run_mask, args.out, scenario, seed, steps, teacher_steps)
                        pending[future] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"crossfit {scenario} mask {seed} complete ({len(cases)}/{len(SCENARIOS) * len(seeds)})",
                      flush=True)
        write_results(out, [cases[s, m] for s in SCENARIOS for m in seeds], steps)
    print(f"Saved cross-fit equal-budget results under {out}", flush=True)
