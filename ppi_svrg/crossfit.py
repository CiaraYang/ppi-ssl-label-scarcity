"""Pool-wide cross-fit teacher on the student's own visible labels (equal-label-budget setting).

Rule (version CROSSFIT_VERSION):
1. The 24,000-image student training pool is split into FOLDS folds by image position and a fixed
   seed only. The folds ignore labels and whether a label is visible, so they are the same for
   every mask and scenario.
2. Teacher k is trained only on the VISIBLE training labels outside fold k. It predicts every image
   in fold k, labelled or not. Each training image therefore gets exactly one out-of-fold (OOF)
   prediction, and labelled and unlabelled images follow the same rule. This is what PPI needs:
   the pool term and the labelled term are means of the same prediction function.
3. Validation-pool images (outside the 24,000) get the average of the five teachers' logits.
   Validation labels never enter teacher training.

Hidden labels are used only by the mask simulator and for evaluation/diagnostics. No external
labels and no archived teacher are read.

The previous rule (cache folder ``crossfit/``, teacher name ``crossfit_k5``) split only the visible
labels into folds and gave unlabelled images the five-teacher average, so the prediction rule
depended on label visibility. It is kept in ``legacy_crossfit_logits`` for provenance only.
"""

from __future__ import annotations

import hashlib
import json

from filelock import FileLock
import numpy as np
import torch

from ppi_svrg.mnist_data import load_mnist

CROSSFIT_VERSION = "pool-oof-v2"
FOLDS = 5
FOLD_SEED = 20261130
CACHE_DIR = "crossfit_oof"  # under the run root; never shared with the legacy "crossfit/" caches


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def tensor_digest(tensor):
    return digest(tensor.detach().cpu().contiguous().numpy())


def pool_folds(n_train):
    """Fold id for each training-pool position; depends only on the position and FOLD_SEED."""
    order = np.random.default_rng(FOLD_SEED).permutation(n_train)
    fold = np.empty(n_train, dtype=np.int64)
    for k, part in enumerate(np.array_split(order, FOLDS)):
        fold[part] = k
    return fold


def crossfit_logits(images, labels, train_ids, train_visible, mask_seed, steps):
    """Return (logits for every B image, fold teachers, audit dict).

    images, labels: all B images / labels (labels are read only at the visible training ids).
    train_ids: B ids of the 24,000 training images. train_visible: B ids of visible training labels.
    """
    from ppi_svrg.run_mnist_ppi_svrg import predict_logits
    from ppi_svrg.run_mnist_teacher_quality import train_teacher

    train_ids = np.asarray(train_ids)
    train_visible = np.asarray(train_visible)
    position = np.full(len(images), -1, dtype=np.int64)
    position[train_ids] = np.arange(len(train_ids))
    if np.any(position[train_visible] < 0):
        raise ValueError("Every cross-fit training label must lie in the student training pool.")
    fold_of_pool = pool_folds(len(train_ids))
    fold_of_visible = fold_of_pool[position[train_visible]]
    logits = torch.full((len(images), 10), float("nan"))
    val_ids = np.setdiff1d(np.arange(len(images)), train_ids)
    val_sum = torch.zeros(len(val_ids), 10)
    predicted = np.zeros(len(train_ids), dtype=np.int64)
    models, folds = [], []
    for k in range(FOLDS):
        fit_ids = train_visible[fold_of_visible != k]
        held_ids = train_ids[fold_of_pool == k]
        if np.intersect1d(fit_ids, held_ids).size:
            raise AssertionError(f"Fold {k} teacher saw a label from its own fold.")
        model = train_teacher(images[fit_ids], torch.from_numpy(labels[fit_ids]), 10_000 * mask_seed + k, steps)
        logits[held_ids] = predict_logits(model, images[held_ids], torch.device("cpu"), 512)
        if len(val_ids):  # empty when the pool is every image (missing-label split)
            val_sum += predict_logits(model, images[val_ids], torch.device("cpu"), 512)
        predicted[fold_of_pool == k] += 1
        models.append(model)
        folds.append({"fold": k, "teacher_training_labels": int(len(fit_ids)),
                      "teacher_training_labels_0_4": int((labels[fit_ids] < 5).sum()),
                      "heldout_pool_images": int(len(held_ids)),
                      "heldout_visible_labels": int((fold_of_visible == k).sum()),
                      "teacher_training_ids_sha256": digest(np.sort(fit_ids).astype("<i8"))})
    logits[val_ids] = val_sum / FOLDS
    if not (predicted == 1).all() or not torch.isfinite(logits).all():
        raise AssertionError("Every training image must receive exactly one out-of-fold prediction.")
    oof_visible = logits[train_visible].argmax(-1).numpy() == labels[train_visible]
    audit = {"version": CROSSFIT_VERSION, "folds": folds, "fold_seed": FOLD_SEED,
             "oof_accuracy_on_visible_pct": float(oof_visible.mean() * 100),
             "logits_sha256": tensor_digest(logits)}
    return logits, models, audit


def cached_crossfit(root, scenario, seed, images, labels, train_ids, train_visible, steps, test=None):
    """Load or build the OOF logits for one mask. The cache is keyed by version, labels and steps.

    Returns (logits, record). record holds the audit and, when built here with ``test``, fold-teacher
    test scores. A cache written under different inputs raises instead of being reused.
    """
    folder = root / CACHE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path, meta = folder / f"{scenario}_{seed}.pt", folder / f"{scenario}_{seed}.json"
    key = {"version": CROSSFIT_VERSION, "scenario": scenario, "mask_seed": seed, "teacher_steps": steps,
           "folds": FOLDS, "fold_seed": FOLD_SEED, "pool_ids_sha256": digest(np.sort(train_ids).astype("<i8")),
           "train_visible_sha256": digest(np.sort(train_visible).astype("<i8"))}
    with FileLock(str(folder / f".{scenario}_{seed}.lock")):
        if path.is_file() and meta.is_file():
            record = json.loads(meta.read_text(encoding="utf-8"))
            if record["key"] != key:
                raise ValueError(f"{path} was built from different inputs; use a new --out directory.")
            logits = torch.load(path, map_location="cpu", weights_only=True)
            if tensor_digest(logits) != record["audit"]["logits_sha256"]:
                raise ValueError(f"{path} does not match its recorded digest.")
            return logits, record
        logits, models, audit = crossfit_logits(images, labels, train_ids, train_visible, seed, steps)
        record = {"key": key, "audit": audit}
        if test is not None:
            from ppi_svrg.run_mnist_teacher_quality import teacher_scores

            fold_scores = [teacher_scores(model, test) for model in models]
            record["teacher_test"] = {k: float(np.mean([r[k] for r in fold_scores])) for k in fold_scores[0]}
        torch.save(logits, path)
        meta.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return logits, record


def read_student_inputs(data_dir, reference_dir):
    """B images/labels, the student split, test set and settings, without any teacher artifact.

    Only the A/B split manifest and the run settings are read from the reference folder; the
    archived teacher checkpoint and its logits are not touched.
    """
    from ppi_svrg.run_mnist_fair_ipw import student_partition

    config = json.loads((reference_dir / "run_config.json").read_text(encoding="utf-8-sig"))
    x, y, test_x, test_y, data = load_mnist(data_dir)
    if data["array_sha256"] != config["dataset_sha256"]:
        raise ValueError("MNIST arrays differ from the reference dataset.")
    with np.load(reference_dir / "split_manifest.npz", allow_pickle=False) as manifest:
        b_ids = manifest["B_train_indices"]
    train_ids, train_map = student_partition(len(b_ids))
    return {"reference": config, "images": torch.from_numpy(x[b_ids][:, None]), "labels": y[b_ids],
            "train_ids": train_ids, "train_map": train_map,
            "test": (torch.from_numpy(test_x[:, None]), torch.from_numpy(test_y))}


def legacy_crossfit_logits(images, labels, train_visible, mask_seed, steps):
    """Previous rule, for provenance of results/ only: folds over visible labels, OOF on labelled
    images, five-teacher average elsewhere. Not used by any current study."""
    from ppi_svrg.run_mnist_ppi_svrg import predict_logits
    from ppi_svrg.run_mnist_teacher_quality import train_teacher

    order = np.random.default_rng([mask_seed, 6113]).permutation(len(train_visible))
    total, held_out = torch.zeros(len(images), 10), torch.zeros(len(train_visible), 10)
    for fold, held in enumerate(np.array_split(order, FOLDS)):
        ids = train_visible[np.setdiff1d(order, held)]
        logits = predict_logits(train_teacher(images[ids], torch.from_numpy(labels[ids]), 10_000 * mask_seed + fold,
                                              steps), images, torch.device("cpu"), 512)
        total += logits / FOLDS
        held_out[held] = logits[train_visible[held]]
    total[train_visible] = held_out
    return total
