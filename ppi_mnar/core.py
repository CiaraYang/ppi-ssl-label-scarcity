"""Shared pieces: settings, the missing-label split, the cross-fit teacher, losses and statistics.

Missing-label split (one rule for every mask; only revealed labels are used for training or selection):
    pool        all 60,000 MNIST training images
    mask        expected 3,000 revealed labels (5%). MCAR: uniform. Severe MNAR: digits 0-4 are revealed with
                1/20 the probability of digits 5-9 (about 23 revealed training labels per minority class)
    revealed    split 80/20 at random into training labels and validation labels
    teacher     5-fold cross-fit 2C2D CNN over the 60,000 positions, trained only on training labels outside
                each fold; every pool image gets one out-of-fold prediction. Validation labels never enter.
    test        the official 10,000-image MNIST test set, used only for reporting
Hidden labels are read only by the mask simulator and for evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t
from torch.nn import functional as F

from ppi_mnar.mnist_data import load_mnist
from ppi_mnar.models import StudentMLP, Teacher2C2D

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "MNIST"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

LABEL_BUDGET = 3000
VAL_FRACTION = 0.2
MNAR_RATIO = 0.05
SCENARIOS = ("mnar_severe", "mcar")
DEV_MASKS = (200, 201, 202, 203)
STUDY_MASKS = tuple(range(100, 120))
FOLDS = 5
FOLD_SEED = 20261130
TEACHER = {"steps": 600, "batch_size": 128, "lr": 1e-3}
TEMPERATURE = 1.5
BETA_MAX = 0.6 * 0.7          # alpha * u_max of the archived PPI configuration
RAMP_UPDATES = 55             # 10% of the archived 550-update ramp horizon
BATCH = 256
BASE_LR = 3e-4
KL_CAP = 1.0
METRICS = ("accuracy_pct", "macro_f1", "low_group_recall_pct")


# ----------------------------------------------------------------------------- utilities

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_x(images, indices):
    return images[indices].to(dtype=torch.float32) / 255.0


def shuffled_batches(count, size, seed, stream):
    """Endless minibatches that visit every index once per sweep."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
    tail = np.empty(0, dtype=np.int64)
    while True:
        order = np.concatenate((tail, rng.permutation(count)))
        stop = len(order) - len(order) % size
        for start in range(0, stop, size):
            yield torch.from_numpy(order[start:start + size])
        tail = order[stop:]


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def split_settings():
    """Settings that define every mask, teacher and soft label; part of every cache fingerprint."""
    return {"label_budget": LABEL_BUDGET, "val_fraction": VAL_FRACTION, "mnar_ratio": MNAR_RATIO, "folds": FOLDS,
            "fold_seed": FOLD_SEED, "teacher": TEACHER, "temperature": TEMPERATURE}


def cache_fresh(path, config):
    """True if the cached result at path was produced under config (job arguments + settings).

    The fingerprint lives next to the result as <name>.config.json. A cache without a fingerprint is never trusted: it
    is recomputed. The fingerprint covers the job function, its arguments and the module settings, not the code itself,
    so a change to an algorithm's implementation needs a new setting or a cleared cache."""
    side = path.with_name(path.stem + ".config.json")
    fp = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    if not side.is_file():
        return False
    return json.loads(side.read_text(encoding="utf-8"))["sha256"] == fp


def mark_cache(path, config):
    side = path.with_name(path.stem + ".config.json")
    fp = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    side.write_text(json.dumps({"sha256": fp, "config": config}, indent=1, default=str), encoding="utf-8")


def configure_threads(threads=1):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


# ----------------------------------------------------------------------------- data and split

_DATA = None


def mnist():
    """60,000 training images (uint8, N x 1 x 28 x 28), their labels, and the test set (cached per process)."""
    global _DATA
    if _DATA is None:
        x, y, test_x, test_y, _ = load_mnist(DATA_DIR)
        _DATA = {"images": torch.from_numpy(x[:, None]), "labels": np.asarray(y, dtype=np.int64),
                 "test": (torch.from_numpy(test_x[:, None]), torch.from_numpy(np.asarray(test_y, dtype=np.int64)))}
    return _DATA


def reveal(labels, scenario, seed, label_fraction=None):
    """Indices of revealed labels and per-image inclusion probabilities (the simulator's only use of Y)."""
    n = len(labels)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7730]))
    if label_fraction is not None:
        if not 0 < label_fraction <= 1:
            raise ValueError("label_fraction must be in (0, 1].")
        if scenario not in SCENARIOS:
            raise ValueError(scenario)
        score = np.where(labels < 5, MNAR_RATIO, 1.0) if scenario == "mnar_severe" else np.ones(n)
        pi = label_fraction * n * score / score.sum()
        if pi.max() > 1:
            raise ValueError("Requested fraction is incompatible with the MNAR inclusion ratio.")
        # One uniform per image, shared across fractions. No class-based repair/redraw.
        return np.flatnonzero(rng.random(n) < pi), pi
    if scenario == "mcar":
        pi = np.full(n, LABEL_BUDGET / n)
        visible = rng.choice(n, LABEL_BUDGET, replace=False)
    elif scenario == "mnar_severe":
        score = np.where(labels < 5, MNAR_RATIO, 1.0)
        pi = LABEL_BUDGET * score / score.sum()
        visible = rng.permutation(np.flatnonzero(rng.random(n) < pi))
    else:
        raise ValueError(scenario)
    return np.asarray(visible), pi


def split(scenario, seed, label_fraction=None):
    """(training-label indices, validation-label indices), both sorted."""
    visible, _ = reveal(mnist()["labels"], scenario, seed, label_fraction)
    if label_fraction is not None:
        # The role is fixed by image ID and seed, before revealing labels. Thus train
        # and validation are separately nested, disjoint at every fraction.
        is_val = np.random.default_rng([seed, 6060]).random(len(mnist()["labels"])) < VAL_FRACTION
        return visible[~is_val[visible]], visible[is_val[visible]]
    order = np.random.default_rng([seed, 6060]).permutation(len(visible))
    n_val = int(round(VAL_FRACTION * len(visible)))
    return np.sort(visible[order[n_val:]]), np.sort(visible[order[:n_val]])


def bbse_prior(teacher_logits, train_labels, labels):
    """Pool class prior by black-box shift estimation from the out-of-fold teacher (no simulator information)."""
    predicted = teacher_logits[train_labels].argmax(-1).numpy()
    truth = labels[train_labels]
    confusion = np.zeros((10, 10))
    for j in range(10):
        confusion[:, j] = np.bincount(predicted[truth == j], minlength=10) / max(1, int((truth == j).sum()))
    pool_pred = np.bincount(teacher_logits.argmax(-1).numpy(), minlength=10) / len(teacher_logits)
    prior = np.clip(np.linalg.lstsq(confusion, pool_pred, rcond=None)[0], 1e-6, None)
    return prior / prior.sum()


def class_weights(prior, labels, power=1.0):
    """Per-label weights (prior_k / labelled share_k)^power, normalised to mean one."""
    share = np.bincount(labels, minlength=10) / len(labels)
    w = ((prior / np.maximum(share, 1e-12)) ** power)[labels]
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ----------------------------------------------------------------------------- cross-fit teacher

def pool_folds(n):
    order = np.random.default_rng(FOLD_SEED).permutation(n)
    fold = np.empty(n, dtype=np.int64)
    for k, part in enumerate(np.array_split(order, FOLDS)):
        fold[part] = k
    return fold


def train_teacher(images, labels, seed):
    seed_everything(seed)
    model = Teacher2C2D()
    opt = torch.optim.Adam(model.parameters(), lr=TEACHER["lr"], betas=(0.9, 0.999), eps=1e-8, foreach=False)
    batches = shuffled_batches(len(labels), min(TEACHER["batch_size"], len(labels)), seed, 4401)
    model.train()
    for _ in range(TEACHER["steps"]):
        idx = next(batches)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(to_x(images, idx)), labels[idx]).backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, images, batch=1024):
    model.eval()
    return torch.cat([model(to_x(images, torch.arange(s, min(len(images), s + batch)))) for s in range(0, len(images), batch)])


def teacher_logits(scenario, seed, label_fraction=None):
    """Out-of-fold logits for all 60,000 pool images; cached under cache/teachers."""
    data = mnist()
    train_labels, _ = split(scenario, seed, label_fraction)
    folder = (CACHE_DIR / "teachers" if label_fraction is None else
              CACHE_DIR / "label_fraction_v1" / f"fraction_{label_fraction:.6f}" / "teachers")
    folder.mkdir(parents=True, exist_ok=True)
    path, meta = folder / f"{scenario}_{seed}.pt", folder / f"{scenario}_{seed}.json"
    key = {"scenario": scenario, "seed": seed, "folds": FOLDS, "fold_seed": FOLD_SEED, "teacher": TEACHER,
           "train_labels_sha256": digest(train_labels.astype("<i8"))}
    if label_fraction is not None:
        key.update(label_fraction=label_fraction, split_version="nested_image_roles_v1",
                   images_sha256=digest(data["images"].numpy()), labels_sha256=digest(data["labels"]))
    if path.is_file() and meta.is_file():
        record = json.loads(meta.read_text(encoding="utf-8"))
        if record["key"] != key:
            raise ValueError(f"{path} was built from different inputs.")
        return torch.load(path, map_location="cpu", weights_only=True), record
    images, labels = data["images"], data["labels"]
    fold = pool_folds(len(labels))
    logits = torch.full((len(labels), 10), float("nan"))
    test_acc, test_low = [], []
    for k in range(FOLDS):
        fit = train_labels[fold[train_labels] != k]
        held = np.flatnonzero(fold == k)
        model = train_teacher(images[fit], torch.from_numpy(labels[fit]), 10_000 * seed + k)
        logits[held] = predict(model, images[held])
        m, _ = evaluate(model, *data["test"])
        test_acc.append(m["accuracy_pct"])
        test_low.append(m["low_group_recall_pct"])
    if not torch.isfinite(logits).all():
        raise AssertionError("Every pool image must receive one out-of-fold prediction.")
    record = {"key": key, "teacher_test_accuracy_pct": float(np.mean(test_acc)),
              "teacher_test_0_4_recall_pct": float(np.mean(test_low)),
              "oof_accuracy_on_train_labels_pct": float(100 * (logits[train_labels].argmax(-1).numpy()
                                                               == labels[train_labels]).mean())}
    torch.save(logits, path)
    save_json(meta, record)
    return logits, record


def mask_case(scenario, seed, label_fraction=None):
    """Everything a study needs for one mask."""
    data = mnist()
    images, labels = data["images"], data["labels"]
    train_labels, val_labels = split(scenario, seed, label_fraction)
    logits, record = teacher_logits(scenario, seed, label_fraction)
    prior = bbse_prior(logits, train_labels, labels)
    val_w = class_weights(prior, labels[val_labels]) if scenario != "mcar" else torch.ones(len(val_labels))
    return {"scenario": scenario, "seed": seed, "images": images, "labels": labels, "teacher": logits,
            "train": train_labels, "val": val_labels, "prior": prior, "val_weights": val_w, "teacher_record": record,
            "test": data["test"]}


# ----------------------------------------------------------------------------- losses and evaluation

def beta_at(step, n_labels, n_pool):
    """PPI auxiliary strength: linear ramp to BETA_MAX * (unlabelled fraction)."""
    return BETA_MAX * min(1.0, step / RAMP_UPDATES) * (1 - n_labels / n_pool)


def kd(logits, teacher):
    """Mean T^2 CE(softmax(teacher/T), softmax(logits/T))."""
    q = F.softmax(teacher / TEMPERATURE, -1)
    return -(q * F.log_softmax(logits / TEMPERATURE, -1)).sum(-1).mean() * TEMPERATURE ** 2


def per_image(logits, teacher, labels, cap=KL_CAP):
    """Per-image CE to the label and T^2 KD to the teacher with the KL part capped at `cap` (None: uncapped)."""
    q = F.softmax(teacher / TEMPERATURE, -1)
    log_p = F.log_softmax(logits / TEMPERATURE, -1)
    entropy = -(q * torch.log(q.clamp_min(1e-12))).sum(-1)
    kl = -(q * log_p).sum(-1) - entropy
    if cap is not None:
        kl = kl.clamp_max(cap)
    return F.cross_entropy(logits, labels, reduction="none"), (kl + entropy) * TEMPERATURE ** 2


def confusion_metrics(cm):
    cm = np.asarray(cm, dtype=float)
    tp = cm.diagonal()
    recall = np.divide(tp, cm.sum(1), out=np.zeros(10), where=cm.sum(1) > 0)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(10), where=cm.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(10), where=precision + recall > 0)
    return {"accuracy_pct": float(100 * tp.sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "low_group_recall_pct": float(100 * recall[:5].mean()), "high_group_recall_pct": float(100 * recall[5:].mean())}


@torch.no_grad()
def evaluate(model, images, labels, batch=2000):
    was_training = model.training
    model.eval()
    cm = np.zeros((10, 10), dtype=np.int64)
    for s in range(0, len(images), batch):
        pred = model(to_x(images, torch.arange(s, min(len(images), s + batch)))).argmax(-1)
        cm += torch.bincount(10 * labels[s:s + batch] + pred, minlength=100).numpy().reshape(10, 10)
    model.train(was_training)
    return confusion_metrics(cm), cm


@torch.no_grad()
def weighted_accuracy(model, images, labels, weights, batch=2000):
    was_training = model.training
    model.eval()
    pred = torch.cat([model(to_x(images, torch.arange(s, min(len(labels), s + batch)))).argmax(-1)
                      for s in range(0, len(labels), batch)])
    model.train(was_training)
    return float(100 * ((pred == labels).float() * weights).sum() / weights.sum())


def new_student(seed):
    seed_everything(seed)
    return StudentMLP()


def adam(model, lr):
    return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=0, foreach=False)


# ----------------------------------------------------------------------------- statistics

def paired_interval(differences):
    d = np.asarray(differences, dtype=float)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    half = float(student_t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))) if len(d) > 1 else 0.0
    return {"n": len(d), "mean_delta": mean, "ci95_low": mean - half, "ci95_high": mean + half,
            "better": int((d > 0).sum())}
