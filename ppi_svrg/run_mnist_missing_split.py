"""Missing-label split and label-shift-aware PPI for the MLP student.

Split (one rule for every mask; only revealed labels are ever used for training or selection):
    pool        all 60,000 MNIST training images (no A/B halves)
    mask        expected LABEL_BUDGET = 3,000 visible labels (5%); MCAR uniform, severe MNAR: digits 0-4 at
                1/20 the inclusion probability of 5-9 (mnar_core.simulate_labels)
    visible     split 80/20 at random into train labels and validation labels
    teacher     5-fold cross-fit over the 60,000 positions, trained on train labels outside each fold
                (validation labels never enter); every pool image gets one out-of-fold prediction
    student     MLP on train labels + all 60,000 images as the PPI pool
    selection   validation labels only, weighted by the estimated class weights; test set only for reporting

Label shift: the pool class prior pi_hat is estimated by black-box shift estimation (BBSE) from the
out-of-fold teacher (confusion matrix on train labels, prediction frequencies on the pool); no simulator
information. Arms (all PPI arms use the bounded labelled KL, cap KL_CAP):
    soft_distill    CE(labelled) + beta KD(pool)
    distill_strat   as above, labelled batch drawn class-stratified with quotas from pi_hat
    ppi             bounded PPI, unit weights (biased under MNAR: the rectifier follows the labelled class mix)
    ppi_w           rectifier weighted by w_k = pi_hat_k / p_lab_k (mean one)
    ppi_w05         weights w_k^0.5 (mean one): less variance, partial correction
    ppi_strat       stratified PPI: labelled batch drawn class-stratified with quotas from pi_hat, unweighted
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import platform

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg import crossfit as cf
from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg.mnar_core import simulate_labels
from ppi_svrg.mnist_data import load_mnist
from ppi_svrg.models import StudentMLP
from ppi_svrg.ppi_core import PPI_CONFIG, auxiliary_loss, make_optimizer, ramp_strength
from ppi_svrg.run_mnist_bounded_ppi import KL_CAP
from ppi_svrg.run_mnist_fair_ipw import shuffled_batches
from ppi_svrg.run_mnist_labelled_svrg import per_image
from ppi_svrg.run_mnist_missingness import METRICS, interval_row
from ppi_svrg.run_mnist_mnar_combination import evaluate
from ppi_svrg.run_mnist_ppi_svrg import seed_everything, to_x
from ppi_svrg.run_mnist_teacher_quality import MASK_SEEDS, TEACHER

LABEL_BUDGET = 3000
VAL_FRACTION = 0.2
SPLIT_STREAM = 6060
LR_MULT = 8.0
BATCH = 256
STEPS = (200, 350, 500)
DEV_SEEDS = (200, 201, 202, 203)
SCENARIOS = ("mnar_severe", "mcar")
ARMS = ("soft_distill", "distill_strat", "ppi", "ppi_w", "ppi_w05", "ppi_strat")
CONTROLS = ("soft_distill", "ppi")
REFERENCE = {"adam_lr": 3e-4, "eval_batch_size": 2000}
inputs = None


def initialize(data_dir, threads):
    global inputs
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    x, y, test_x, test_y, _ = load_mnist(data_dir)
    inputs = {"images": torch.from_numpy(x[:, None]), "labels": np.asarray(y, dtype=np.int64),
              "test": (torch.from_numpy(test_x[:, None]), torch.from_numpy(np.asarray(test_y, dtype=np.int64)))}


def make_split(scenario, seed):
    y = inputs["labels"]
    visible = np.asarray(simulate_labels(y, None, LABEL_BUDGET, scenario, seed)[0])
    order = np.random.default_rng([seed, SPLIT_STREAM]).permutation(len(visible))
    n_val = int(round(VAL_FRACTION * len(visible)))
    return np.sort(visible[order[n_val:]]), np.sort(visible[order[:n_val]])


def bbse_prior(teacher_logits, train_labels, y):
    predicted = teacher_logits[train_labels].argmax(-1).numpy()
    truth = y[train_labels]
    confusion = np.zeros((10, 10))
    for j in range(10):
        confusion[:, j] = np.bincount(predicted[truth == j], minlength=10) / max(1, int((truth == j).sum()))
    pool_pred = np.bincount(teacher_logits.argmax(-1).numpy(), minlength=10) / len(teacher_logits)
    prior = np.clip(np.linalg.lstsq(confusion, pool_pred, rcond=None)[0], 1e-6, None)
    return prior / prior.sum()


def class_weights(prior, labels, power=1.0):
    p_lab = np.bincount(labels, minlength=10) / len(labels)
    w = (prior / np.maximum(p_lab, 1e-12)) ** power
    w = w[labels]
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def quotas(prior, batch):
    raw = prior * batch
    q = np.floor(raw).astype(int)
    q[np.argsort(raw - q)[::-1][:batch - q.sum()]] += 1
    return q


@torch.no_grad()
def weighted_accuracy(model, images, labels, weights):
    model.eval()
    pred = torch.cat([model(to_x(images, torch.arange(s, min(len(labels), s + 2000)), "cpu")).argmax(-1)
                      for s in range(0, len(labels), 2000)])
    model.train()
    return float(100 * ((pred == labels).float() * weights).sum() / weights.sum())


def train(arm, data, prior, validation, test, seed, checkpoints):
    images, teacher, positions, labels = data
    n = len(labels)
    settings = PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    rho = 1 - n / len(images)
    seed_everything(seed)
    model = StudentMLP()
    optimizer = make_optimizer(model, "adam", REFERENCE["adam_lr"] * LR_MULT)
    pool_batches = shuffled_batches(len(images), BATCH, seed, 5921)
    stratified = arm.endswith("strat")
    if stratified:
        by_class = [np.flatnonzero(labels.numpy() == k) for k in range(10)]
        q = quotas(prior, BATCH)
        if any(q[k] and not len(by_class[k]) for k in range(10)):
            raise ValueError("A class with a positive quota has no train labels.")
        strat_rng = np.random.default_rng([seed, 7171])
    else:
        labeled_batches = shuffled_batches(n, BATCH, seed, 741)
    if arm == "ppi_w":
        weights = class_weights(prior, labels.numpy(), 1.0)
    elif arm == "ppi_w05":
        weights = class_weights(prior, labels.numpy(), 0.5)
    else:
        weights = torch.ones(n)
    rows = []
    model.train()
    for step in range(1, max(checkpoints) + 1):
        beta = ramp_strength(step - 1, fair.FAIR_PROTOCOL.ramp_updates, settings, rho)
        optimizer.zero_grad(set_to_none=True)
        pool = next(pool_batches)
        if stratified:
            batch = torch.from_numpy(np.concatenate([strat_rng.choice(by_class[k], q[k], replace=True)
                                                     for k in range(10) if q[k]]))
        else:
            batch = next(labeled_batches)
        (beta * auxiliary_loss(model(to_x(images, pool, "cpu")), teacher[pool], temperature)).backward()
        keys = positions[batch]
        ce, kd = per_image(model(to_x(images, keys, "cpu")), teacher[keys], labels[batch], temperature)
        kd_strength = 0.0 if arm in ("soft_distill", "distill_strat") else beta
        (weights[batch] * (ce - kd_strength * kd)).mean().backward()
        optimizer.step()
        if step in checkpoints:
            metrics, _, _ = evaluate(model, *test, "cpu", REFERENCE["eval_batch_size"])
            rows.append({"method": arm, "updates": step, "validation_weighted_accuracy_pct": weighted_accuracy(model, *validation),
                         **{k: metrics[k] for k in METRICS}})
            model.train()
    return rows


def run_mask(root, scenario, seed):
    images, y, test = inputs["images"], inputs["labels"], inputs["test"]
    train_labels, val_labels = make_split(scenario, seed)
    pool_ids = np.arange(len(y))
    logits, record = cf.cached_crossfit(root, scenario, seed, images, y, pool_ids, train_labels, TEACHER["steps"], test)
    prior = bbse_prior(logits, train_labels, y)
    val_w = (class_weights(prior, y[val_labels]) if scenario != "mcar" else torch.ones(len(val_labels)))
    validation = (images[val_labels], torch.from_numpy(y[val_labels]), val_w)
    data = (images, logits, torch.from_numpy(train_labels), torch.from_numpy(y[train_labels]))
    tag = {"scenario": scenario, "mask_seed": seed}
    scores = []
    for arm in ARMS:
        scores += [{**tag, **r} for r in train(arm, data, prior, validation, test, seed, STEPS)]
    true_prior = np.bincount(y, minlength=10) / len(y)
    info = {**tag, "train_labels": len(train_labels), "val_labels": len(val_labels),
            "train_labels_0_4": int((y[train_labels] < 5).sum()), "val_labels_0_4": int((y[val_labels] < 5).sum()),
            "teacher_oof_accuracy_on_train_labels_pct": record["audit"]["oof_accuracy_on_visible_pct"],
            "teacher_test_accuracy_pct": record["teacher_test"]["teacher_test_accuracy_pct"],
            "teacher_test_0_4_recall_pct": record["teacher_test"]["teacher_test_low_group_recall_pct"],
            "bbse_prior_0_4": float(prior[:5].sum()), "true_prior_0_4": float(true_prior[:5].sum()),
            "bbse_prior_l1_error": float(np.abs(prior - true_prior).sum()),
            "ppi_w_ess": float(class_weights(prior, y[train_labels]).sum() ** 2 / (class_weights(prior, y[train_labels]) ** 2).sum())}
    return {"scores": scores, "info": info}


def write_results(out, cases, seeds):
    scores = [r for c in cases for r in c["scores"]]
    fair.write_csv(out / "scores.csv", scores)
    fair.write_csv(out / "masks.csv", [c["info"] for c in cases])
    lookup = {(r["scenario"], r["method"], r["updates"], r["mask_seed"]): r for r in scores}
    paired = []
    for scenario in SCENARIOS:
        for step in STEPS:
            for arm in ARMS:
                for control in CONTROLS:
                    if arm == control:
                        continue
                    for metric in (*METRICS, "validation_weighted_accuracy_pct"):
                        diffs = [lookup[scenario, arm, step, s][metric] - lookup[scenario, control, step, s][metric]
                                 for s in seeds]
                        paired.append({"scenario": scenario, "contrast": f"{arm}_vs_{control}", "updates": step,
                                       **interval_row(diffs, metric)})
    fair.write_csv(out / "paired_comparisons.csv", paired)


def run(args, masks="dev"):
    seeds = DEV_SEEDS if masks == "dev" else MASK_SEEDS[:args.teacher_masks]
    out = args.out / ("missing_split_dev" if masks == "dev" else "missing_split")
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": "mnist-missing-split-1", "label_budget": LABEL_BUDGET, "val_fraction": VAL_FRACTION,
              "pool": "all 60,000 MNIST training images", "lr_multiplier": LR_MULT, "batch": BATCH, "kl_cap": KL_CAP,
              "steps": list(STEPS), "arms": list(ARMS), "scenarios": list(SCENARIOS), "mask_seeds": list(seeds),
              "crossfit": cf.CROSSFIT_VERSION, "teacher_steps": TEACHER["steps"], "python": platform.python_version(),
              "torch": str(torch.__version__)}
    with FileLock(str(out / ".run.lock"), timeout=0):
        config = out / "study_design.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
            raise ValueError(f"{out} contains a different design. Choose another --out directory.")
        fair.save_json(config, design)
        cases, pending = {}, {}
        teacher_root = args.out / "missing_split_teachers"
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"), initializer=initialize,
                                 initargs=(args.data_dir, args.threads)) as pool:
            for scenario in SCENARIOS:
                for seed in seeds:
                    path = out / f"case_{scenario}_{seed}.json"
                    if path.is_file():
                        cases[scenario, seed] = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pending[pool.submit(run_mask, teacher_root, scenario, seed)] = (scenario, seed, path)
            for future in as_completed(pending):
                scenario, seed, path = pending[future]
                cases[scenario, seed] = future.result()
                fair.save_json(path, cases[scenario, seed])
                print(f"missing_split {scenario} mask {seed} complete ({len(cases)}/{len(SCENARIOS) * len(seeds)})", flush=True)
        write_results(out, [cases[s, m] for s in SCENARIOS for m in seeds], list(seeds))
    print(f"Saved missing-split results under {out}", flush=True)
