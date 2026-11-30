"""Post-training gradient diagnostic on the simulated MNIST training pool."""

from __future__ import annotations

import csv
import json

import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg import run_mnist_fair_ipw as fair
from ppi_svrg import snapshots as reference_run
from ppi_svrg.run_mnist_mnar_sensitivity import PROTOCOL, SEEDS, UPDATES, revealed_data


AUDIT_STUDENT_SEED = 1881


@torch.no_grad()
def head_features_and_logits(images):
    fair.seed_everything(AUDIT_STUDENT_SEED)
    model = fair.StudentMLP().eval()
    features, logits = [], []
    for images_batch in images.split(1024):
        hidden = images_batch.float() / 255.0
        for layer in list(model.children())[:-1]:
            hidden = layer(hidden)
        features.append(F.pad(hidden.double(), (0, 1), value=1.0))
        logits.append(model[-1](hidden))
    return torch.cat(features).numpy(), torch.cat(logits)


def audit(out, data_dir, reference_dir, threads):
    plan = json.loads((out / "study_design.json").read_text(encoding="utf-8"))
    seeds = plan.get("mask_seeds", SEEDS)
    with (out / "prior_audit.csv").open(encoding="utf-8-sig") as stream:
        audits = {int(row["mask_seed"]): row for row in csv.DictReader(stream)}
    with (out / "prior_by_class.csv").open(encoding="utf-8-sig") as stream:
        prior_rows = {(int(row["mask_seed"]), int(row["digit"])): row for row in csv.DictReader(stream)}
    reference_run.initialize(data_dir, reference_dir, threads)
    all_images, all_teacher, all_y, _, train_ids, *_ = reference_run.inputs["case"]
    if plan["teacher_logits_sha256"] != reference_run.inputs["teacher_logits_sha256"]:
        raise ValueError("The study used a different teacher reference.")
    features, logits = head_features_and_logits(all_images[train_ids])
    settings = fair.PPI_CONFIG["adam"]
    temperature = settings["temperature"]
    true_logit_grad = (F.softmax(logits, dim=1) - F.one_hot(torch.from_numpy(all_y[train_ids]), 10)).double().numpy()
    teacher_logit_grad = (temperature * (
        F.softmax(logits / temperature, dim=1) - F.softmax(all_teacher[train_ids] / temperature, dim=1)
    )).double().numpy()
    rows = []
    feature_norms = np.square(features).sum(axis=1)
    for seed in seeds:
        data, _, train_revealed, _ = revealed_data(seed)
        if audits[seed]["train_labels_id_sha256"] != fair.id_digest(train_revealed):
            raise ValueError(f"Mask {seed} does not match the archived run.")
        positions, labels = data[2].numpy(), data[3].numpy()
        beta = fair.ramp_strength(UPDATES - 1, PROTOCOL.ramp_updates, settings, 1 - len(labels) / len(train_ids))
        residual = true_logit_grad - beta * teacher_logit_grad
        truth = residual.T @ features / len(features)
        visible_prior, point_prior, mean_sensitivity_prior = (
            np.array([float(prior_rows[seed, digit][key]) for digit in range(10)])
            for key in ("visible_prior", "point_prior", "mean_selected_prior")
        )
        for method, prior in (
            ("ppi_only", visible_prior), ("point_prior_ppi", point_prior),
            ("sensitivity_ppi_mean_prior", mean_sensitivity_prior),
        ):
            weights = (prior / visible_prior)[labels]
            weighted = residual[positions] * weights[:, None]
            mean = weighted.T @ features[positions] / len(labels)
            second = np.mean(np.square(weighted).sum(axis=1) * feature_norms[positions])
            variance = max(0.0, second - np.square(mean).sum())
            # Variance of the uniform batch mean with no replacement.
            batch_size = PROTOCOL.batch_size
            batch_variance = variance * (len(labels) - batch_size) / ((len(labels) - 1) * batch_size)
            rows.append({
                "mask_seed": seed, "method": method, "audit_student_seed": AUDIT_STUDENT_SEED,
                "beta_at_end_of_training": beta, "head_mean_gradient_error_l2": float(np.linalg.norm(mean - truth)),
                "head_labeled_residual_minibatch_variance_trace": float(batch_variance),
                "global_weight_ess_fraction": float(weights.sum() ** 2 / np.square(weights).sum() / len(weights)),
            })
    fair.write_csv(out / "head_gradient_audit.csv", rows)
    print(f"Wrote fixed-parameter head gradient audit for {len(seeds)} masks.")

