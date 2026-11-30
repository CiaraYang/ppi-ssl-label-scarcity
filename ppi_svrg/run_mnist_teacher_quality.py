"""Teacher-quality study: does the PPI correction or the snapshot matter once the teacher can be wrong?

The archived studies use one teacher trained on 30,000 fully labelled A images (the paper's
setting). This study holds the student data fixed (same B pool, split, label masks, seeds,
optimizer and schedule) and changes only where the teacher logits come from:

external_30000      archived 2C2D teacher on all 30,000 A labels (the paper's setting)
external_3000       2C2D on a uniform 3,000-label subset of A
external_1000       2C2D on a uniform 1,000-label subset of A
external_300        2C2D on a uniform 300-label subset of A
external_3000_mnar  2C2D on a 3,000-label subset of A drawn with the severe-MNAR class
                    probabilities, so the teacher inherits the student's label bias
crossfit_k5         no A labels at all: five 2C2D teachers trained on the student's own
                    visible training labels. Each visible label gets the logits of the fold
                    teacher that did not see it; every other image gets the fold average
                    (cross-prediction-powered inference, Zrnic & Candes 2024)

crossfit_k5 is the equal-label-budget setting: every arm, including supervised Adam, uses only
the same ~2,400 visible training labels. The external teachers are "pre-trained models" of
graded quality. Teachers are trained with a fixed step rule; test scores never select them.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
import platform
import time

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import snapshots
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.mnist_data import load_mnist
from ppi_svrg.models import Teacher2C2D
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_ppi_svrg import predict_logits, seed_everything, to_x

SCENARIOS = ("mcar", "mnar_severe")
MASK_SEEDS = tuple(range(100, 120))  # the main study's evaluation masks
STEPS = (200, 350, 500)
EXTERNAL = {"external_30000": None, "external_3000": 3000, "external_1000": 1000,
            "external_300": 300, "external_3000_mnar": 3000}
CROSSFIT = "crossfit_k5"
FOLDS = 5
# One fixed rule for every newly trained teacher (the archived 30K teacher keeps its own run).
TEACHER = {"steps": 600, "batch_size": 128, "lr": 1e-3, "betas": (0.9, 0.999), "seed": 31415}
TEACHER_SEED_OFFSET = {"external_3000": 1, "external_1000": 2, "external_300": 3, "external_3000_mnar": 4}
SUBSET_SEED = 8123
ARMS = ("supervised", "soft_distill", "ppi_only", "original_svrg", "subsampled_svrg")
SUMMARY_KEYS = (*METRICS, "updates", "gradient_examples", "training_seconds")


def train_teacher(images, labels, seed, steps, device=torch.device("cpu")):
    """2C2D teacher, Adam, fixed number of updates over reshuffled sweeps of the given labels."""
    seed_everything(seed)
    model = Teacher2C2D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=TEACHER["lr"], betas=TEACHER["betas"],
                                 eps=1e-8, weight_decay=0, foreach=False)
    batches = fair.shuffled_batches(len(labels), min(TEACHER["batch_size"], len(labels)), seed, 4401)
    model.train()
    for _ in range(steps):
        idx = next(batches)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(to_x(images, idx, device)), labels[idx].to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError("Teacher loss is not finite.")
        loss.backward()
        optimizer.step()
    return model.eval()


def teacher_scores(model, test):
    metrics, _, _ = evaluate(model, *test, torch.device("cpu"), 512)
    return {"teacher_test_accuracy_pct": metrics["accuracy_pct"],
            "teacher_test_low_group_recall_pct": metrics["low_group_recall_pct"],
            "teacher_test_high_group_recall_pct": metrics["high_group_recall_pct"]}


def external_subset(name, labels_a):
    size = EXTERNAL[name]
    if name.endswith("_mnar"):
        visible, _, _ = simulate_labels(labels_a, None, size, "mnar_severe", SUBSET_SEED)
        return np.sort(visible)
    return np.sort(np.random.default_rng([SUBSET_SEED, size]).choice(len(labels_a), size, replace=False))


def build_external_teachers(data_dir, reference_dir, out, steps, names, test):
    """Train each external teacher once and cache its logits on the B images."""
    folder = out / "teachers"
    folder.mkdir(parents=True, exist_ok=True)
    x, y, _, _, _ = load_mnist(data_dir)
    with np.load(reference_dir / "split_manifest.npz", allow_pickle=False) as manifest:
        a_ids, b_ids = manifest["A_train_indices"], manifest["B_train_indices"]
    images_a, labels_a = torch.from_numpy(x[a_ids][:, None]), y[a_ids]
    images_b = torch.from_numpy(x[b_ids][:, None])
    rows = []
    for name in names:
        cache, info = folder / f"{name}_logits_B.pt", folder / f"{name}.json"
        if name == "external_30000":
            model = Teacher2C2D()
            model.load_state_dict(torch.load(reference_dir / "teacher_checkpoint.pt", map_location="cpu",
                                             weights_only=True)["model"])
            record = {"teacher": name, "training_labels": len(a_ids), "labels_0_4": int((labels_a < 5).sum()),
                      "source": "archived reference checkpoint (20 epochs, batch 256)",
                      **teacher_scores(model.eval(), test)}
            fair.save_json(info, record)
            rows.append(record)
            continue
        if cache.is_file() and info.is_file():
            rows.append(json.loads(info.read_text(encoding="utf-8")))
            continue
        subset = external_subset(name, labels_a)
        start = time.perf_counter()
        model = train_teacher(images_a[subset], torch.from_numpy(labels_a[subset]),
                              TEACHER["seed"] + TEACHER_SEED_OFFSET[name], steps)
        record = {"teacher": name, "training_labels": len(subset), "labels_0_4": int((labels_a[subset] < 5).sum()),
                  "source": f"2C2D, {steps} Adam updates on an A subset", "training_seconds": time.perf_counter() - start,
                  **teacher_scores(model, test)}
        torch.save(predict_logits(model, images_b, torch.device("cpu"), 512), cache)
        fair.save_json(info, record)
        rows.append(record)
        print(f"Teacher {name}: {record['teacher_test_accuracy_pct']:.2f}% test accuracy, "
              f"{record['teacher_test_low_group_recall_pct']:.2f}% recall on 0-4", flush=True)
    return rows


def crossfit_logits(images, labels, train_visible, mask_seed, steps):
    """Out-of-fold logits for visible training labels; fold-average logits everywhere else."""
    order = np.random.default_rng([mask_seed, 6113]).permutation(len(train_visible))
    folds = np.array_split(order, FOLDS)
    total = torch.zeros(len(images), 10)
    held_out = torch.zeros(len(train_visible), 10)
    models = []
    for fold, held in enumerate(folds):
        keep = np.setdiff1d(order, held)
        ids = train_visible[keep]
        model = train_teacher(images[ids], torch.from_numpy(labels[ids]), 10_000 * mask_seed + fold, steps)
        logits = predict_logits(model, images, torch.device("cpu"), 512)
        total += logits / FOLDS
        held_out[held] = logits[train_visible[held]]
        models.append(model)
    combined = total.clone()
    combined[train_visible] = held_out
    oof_accuracy = float((held_out.argmax(-1).numpy() == labels[train_visible]).mean() * 100)
    return combined, models, oof_accuracy


def initialize(data_dir, reference_dir, out, threads, teacher_names):
    global inputs
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    reference, _, x, y, teacher, test_x, test_y, visible = fair.read_reference(data_dir, reference_dir)
    train_ids, train_map = fair.student_partition(len(x))
    teachers = {"external_30000": teacher}
    for name in teacher_names:
        if name not in (CROSSFIT, "external_30000"):
            teachers[name] = torch.load(out / "teachers" / f"{name}_logits_B.pt", map_location="cpu",
                                        weights_only=True)
    inputs = {"reference": reference, "images": torch.from_numpy(x[:, None]), "labels": y, "visible": visible,
              "train_ids": train_ids, "train_map": train_map, "teachers": teachers,
              "test": (torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y))}


def plan(steps):
    arms, work = snapshots.sweep_plan(steps)
    supervised = snapshots.Arm("ipw", arms["ppi_only"].protocol, None, {f"step_{s}": s for s in steps})
    return {"supervised": supervised, **arms}, work


def run_mask(scenario, seed, teacher_names, steps, teacher_steps):
    images, y, reference = inputs["images"], inputs["labels"], inputs["reference"]
    train_ids, train_map, test = inputs["train_ids"], inputs["train_map"], inputs["test"]
    revealed = simulate_labels(y, inputs["teachers"]["external_30000"], reference["label_n"], scenario, seed,
                               inputs["visible"])
    arms, _ = plan(steps)
    scores, teacher_rows = [], []
    supervised_rows = None
    for name in teacher_names:
        if name == CROSSFIT:
            visible = revealed[0]
            train_visible = visible[train_map[visible] >= 0]
            start = time.perf_counter()
            logits, models, oof = crossfit_logits(images, y, train_visible, seed, teacher_steps)
            fold_scores = [teacher_scores(model, test) for model in models]
            teacher_rows.append({
                "scenario": scenario, "mask_seed": seed, "teacher": name, "training_labels": len(train_visible),
                "labels_0_4": int((y[train_visible] < 5).sum()), "out_of_fold_accuracy_pct": oof,
                "training_seconds": time.perf_counter() - start,
                **{key: float(np.mean([row[key] for row in fold_scores])) for key in fold_scores[0]},
            })
        else:
            logits = inputs["teachers"][name]
        data, ipw, validation, counts = fair.make_case(
            scenario, seed, images, logits, y, inputs["visible"], train_ids, train_map,
            reference["label_n"], "oracle", None, revealed_labels=revealed,
        )
        weights = torch.ones_like(ipw)
        for arm_name, arm in arms.items():
            if arm_name == "supervised" and supervised_rows is not None:
                rows = supervised_rows  # supervised Adam never reads the teacher
            else:
                rows, _, _ = fair.fit(arm.mode, data, weights, validation, test, arm.protocol, reference, seed,
                                      torch.device("cpu"), (), False, fixed_checkpoints=arm.checkpoints,
                                      snapshot_batch_size=arm.correction_size)
                if arm_name == "supervised":
                    supervised_rows = rows
            scores.extend({"scenario": scenario, "mask_seed": seed, "teacher": name, "method": arm_name, **row}
                          for row in rows)
    return {"split": counts, "teachers": teacher_rows, "scores": scores}


def contrasts(steps):
    rows = []
    for step in steps:
        point = f"step_{step}"
        rows += [
            ("teacher_information", step, ("soft_distill", point), ("supervised", point)),
            ("ppi_correction", step, ("ppi_only", point), ("soft_distill", point)),
            ("ppi_vs_supervised", step, ("ppi_only", point), ("supervised", point)),
        ]
        for variant in snapshots.VARIANTS:
            rows += [
                (f"{variant}_vs_ppi_same_updates", step, (variant, point), ("ppi_only", point)),
                (f"{variant}_vs_ppi_same_work", step, (variant, point), ("ppi_only", f"{variant}_work_{step}")),
                (f"{variant}_vs_distill_same_work", step, (variant, point),
                 ("soft_distill", f"{variant}_work_{step}")),
            ]
    return rows


def write_results(out, cases, steps, external_rows):
    scores = [row for case in cases for row in case["scores"]]
    lookup = {(r["scenario"], r["teacher"], r["method"], r["checkpoint"], r["mask_seed"]): r for r in scores}
    groups = sorted({(r["scenario"], r["teacher"]) for r in scores})
    summary, paired = [], []
    for scenario, teacher in groups:
        seeds = sorted({r["mask_seed"] for r in scores if (r["scenario"], r["teacher"]) == (scenario, teacher)})
        keys = sorted({(r["method"], r["checkpoint"]) for r in scores
                       if (r["scenario"], r["teacher"]) == (scenario, teacher)})
        for method, point in keys:
            rows = [lookup[scenario, teacher, method, point, s] for s in seeds]
            summary.append({"scenario": scenario, "teacher": teacher, "method": method, "checkpoint": point,
                            "masks": len(seeds), **{k: float(np.mean([r[k] for r in rows])) for k in SUMMARY_KEYS}})
        for name, step, (t_method, t_point), (c_method, c_point) in contrasts(steps):
            for metric in METRICS:
                diffs = [lookup[scenario, teacher, t_method, t_point, s][metric]
                         - lookup[scenario, teacher, c_method, c_point, s][metric] for s in seeds]
                paired.append({"scenario": scenario, "teacher": teacher, "contrast": name, "horizon": step,
                               "control_updates": lookup[scenario, teacher, c_method, c_point, seeds[0]]["updates"],
                               **interval_row(diffs, metric)})
    crossfit = [row for case in cases for row in case["teachers"]]
    teacher_table = list(external_rows)
    for scenario in sorted({r["scenario"] for r in crossfit}):
        rows = [r for r in crossfit if r["scenario"] == scenario]
        teacher_table.append({"teacher": CROSSFIT, "scenario": scenario, "masks": len(rows),
                              **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]
                                 if k not in ("scenario", "mask_seed", "teacher")}})
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "summary.csv", summary)
    fair.write_csv(out / "paired_comparisons.csv", paired)
    fair.write_csv(out / "crossfit_teachers.csv", crossfit)
    fair.write_csv(out / "split_counts.csv", [case["split"] for case in cases])
    fair.save_json(out / "teachers.json", teacher_table)


def run(args):
    quick = getattr(args, "quick", False)
    steps = (200,) if quick else STEPS
    seeds = MASK_SEEDS[:1] if quick else MASK_SEEDS[:args.teacher_masks]
    teacher_steps = 60 if quick else TEACHER["steps"]
    names = ("external_30000", "external_300", CROSSFIT) if quick else (*EXTERNAL, CROSSFIT)
    out = args.out / "teacher_quality"
    out.mkdir(parents=True, exist_ok=True)
    design = {
        "version": "mnist-teacher-quality-1", "quick": quick, "scenarios": list(SCENARIOS), "mask_seeds": list(seeds),
        "teachers": list(names), "steps": list(steps), "arms": list(ARMS), "folds": FOLDS,
        "teacher_training": {**TEACHER, "steps": teacher_steps}, "subset_seed": SUBSET_SEED,
        "lightweight_snapshot": list(snapshots.CANDIDATES[snapshots.SWEEP_CANDIDATE]),
        "protocol": asdict(fair.FAIR_PROTOCOL), "train_weights": "ones",
        "python": platform.python_version(), "torch": str(torch.__version__),
    }
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    test_x, test_y = load_mnist(args.data_dir)[2:4]
    test = (torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y))
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        external = build_external_teachers(args.data_dir, args.reference_run, out, teacher_steps,
                                           [n for n in names if n != CROSSFIT], test)
        worker = (args.data_dir, args.reference_run, out, args.threads, names)
        cases, pending = {}, {}
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"),
                                 initializer=initialize, initargs=worker) as pool:
            for scenario in SCENARIOS:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        future = pool.submit(run_mask, scenario, seed, names, steps, teacher_steps)
                        pending[future] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"teacher_quality {scenario} mask {seed} complete ({len(cases)}/{len(SCENARIOS) * len(seeds)})",
                      flush=True)
        ordered = [cases[s, m] for s in SCENARIOS for m in seeds]
        write_results(out, ordered, steps, external)
    print(f"Saved teacher-quality results under {out}", flush=True)
