"""Selection-aware gradient control for the existing MNIST PPI-SVRG code.

Training weights are r/pi with r=n_labeled/n_pool. Both supervised and
snapshot minibatch gradients receive the SAME weights; the full-pool auxiliary
anchor remains unweighted. No true unlabeled Y enters these training functions.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ppi_svrg.ppi_core import auxiliary_loss, capped_auxiliary_loss

SCENARIOS = ("mcar", "mnar_mild", "mnar_severe", "mar_confidence")
METHODS = ("supervised", "ppi_svrg", "ipw", "ipw_ppi", "ipw_ppi_tuned")


def simulate_labels(y, teacher_logits, budget, scenario, mask_seed, original_visible=None):
    """A SIMULATOR: Y may determine which labels are revealed, never train on hidden Y.

    MCAR uses fixed-size uniform sampling (known pi=budget/n). MNAR uses
    independent Bernoulli draws with known inclusion probabilities. Therefore
    budget means EXPECTED count under MNAR, not an incorrectly fixed-size
    weighted sample with unknown inclusion probabilities. No mask resampling.
    Digits 0..4 are the predeclared underlabeled group, chosen without test scores.
    """
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if scenario not in SCENARIOS or not 0 < budget < n:
        raise ValueError("Unknown scenario or invalid label budget.")
    rng = np.random.default_rng(np.random.SeedSequence([mask_seed, 7730]))
    if scenario == "mcar":
        pi = np.full(n, budget / n)
        if original_visible is not None and len(original_visible) == budget and mask_seed == 0:
            visible = np.asarray(original_visible, dtype=np.int64).copy()
        else:
            visible = rng.choice(n, budget, replace=False)
    elif scenario.startswith("mnar"):
        ratio = 0.2 if scenario == "mnar_mild" else 0.05
        score = np.where(y < 5, ratio, 1.0)
        pi = budget * score / score.sum()
        if pi.max() >= 1:
            raise ValueError("This budget/severity implies an inclusion probability >=1. Reduce the budget.")
        visible = np.flatnonzero(rng.random(n) < pi)
        visible = rng.permutation(visible)
    else:
        # Teacher confidence is a function of observed X, so this is MAR, not MNAR.
        confidence = torch.softmax(teacher_logits.float(), -1).max(-1).values.numpy()
        order = np.argsort(confidence, kind="stable")
        rank = np.empty(n, dtype=float)
        rank[order] = np.linspace(-1, 1, n)
        score = 2.0 * rank
        low, high = -30.0, 30.0
        for _ in range(80):
            mid = (low + high) / 2
            if (1 / (1 + np.exp(-(mid + score)))).sum() < budget:
                low = mid
            else:
                high = mid
        pi = 1 / (1 + np.exp(-((low + high) / 2 + score)))
        visible = rng.permutation(np.flatnonzero(rng.random(n) < pi))
    if len(visible) == 0:
        raise ValueError("The Bernoulli mask revealed zero labels. Use a larger expected budget.")
    return visible, pi[visible], {
        "scenario": scenario, "mask_seed": mask_seed, "expected_labels": float(pi.sum()),
        "realized_labels": int(len(visible)), "label_rate": len(visible) / n,
        "pi_min": float(pi.min()), "pi_max": float(pi.max()),
        "low_digits": [0, 1, 2, 3, 4],
        "population_class_counts_simulator_only": np.bincount(y, minlength=10).tolist(),
        "visible_class_counts": np.bincount(y[visible], minlength=10).tolist(),
        "mask_type": "fixed_size_uniform" if scenario == "mcar" else "independent_Bernoulli",
    }


def reference_prior(labels_a, smoothing=1.0):
    """Independent A labels already paid for when training the teacher; no B hidden Y."""
    counts = np.bincount(np.asarray(labels_a, dtype=np.int64), minlength=10)
    return (counts + smoothing) / (counts.sum() + 10 * smoothing)


def selection_weights(visible_y, pi_visible, n_pool, source, prior_a, scenario, ess_floor_fraction=0.8):
    """Oracle HT weights or estimated class-prior/poststratification weights.

    Reference mode assumes R depends only on Y and A/B share a population.
    It estimates pi_y=n_labeled_y/(n_pool*p_A_y); hence r/pi_y=p_A_y/p_L_y.
    It is NOT a general MNAR-propensity estimator and is invalid for MAR(X).
    """
    visible_y = np.asarray(visible_y, dtype=np.int64)
    n = len(visible_y)
    base_source = source.removesuffix("_shrunk")
    shrink = source.endswith("_shrunk")
    if not 0 < ess_floor_fraction <= 1:
        raise ValueError("ESS floor fraction must be in (0,1].")
    if base_source == "oracle":
        pi = np.asarray(pi_visible, dtype=float)
        if np.any(pi <= 0) or not np.isfinite(pi).all():
            raise ValueError("Oracle propensities must be finite and positive.")
        weights = (n / n_pool) / pi
    elif base_source == "reference":
        if scenario == "mar_confidence":
            raise ValueError("Reference class-prior weights require class-only MNAR; use oracle for MAR(X).")
        counts = np.bincount(visible_y, minlength=10)
        if np.any(counts == 0):
            raise ValueError("Reference correction cannot estimate class means for a class with zero observed labels. "
                             "Increase the budget or reduce severity; masks are never secretly resampled.")
        pi_by_class = counts / (n_pool * np.asarray(prior_a))
        if np.any(pi_by_class > 1):
            raise ValueError("Estimated class propensity exceeds one; the reference-population assumption is incompatible.")
        pi = pi_by_class[visible_y]
        weights = (n / n_pool) / pi
    else:
        raise ValueError(source)
    original_ess = float(weights.sum()**2 / np.square(weights).sum())
    amount = 1.0
    normalization = "r/pi; no minibatch normalization or clipping"
    if shrink:
        # Deliberately biased stabilization. Global Hajek normalization is NOT
        # minibatch normalization. For mean-one w, ESS/n=1/(1+CV(w)^2).
        normalized = weights / weights.mean()
        cv_squared = float(np.square(normalized - 1).mean())
        allowed_cv_squared = 1 / ess_floor_fraction - 1
        amount = min(1.0, np.sqrt(allowed_cv_squared / cv_squared)) if cv_squared > 1e-14 else 1.0
        weights = 1 + amount * (normalized - 1)
        normalization = "global_Hajek_then_shrink_to_ESS_floor; deliberately biased"
    return weights.astype(np.float32), {
        "source": source, "weight_mean": float(weights.mean()),
        "weight_min": float(weights.min()), "weight_max": float(weights.max()),
        "effective_sample_size": float(weights.sum()**2 / np.square(weights).sum()),
        "estimated_pi_min": float(pi.min()), "estimated_pi_max": float(pi.max()),
        "weights_normalization": normalization,
        "unshrunk_effective_sample_size": original_ess,
        "shrinkage_tau": float(amount),
        "ess_floor_fraction": ess_floor_fraction if shrink else None,
    }


def weighted_supervised_loss(logits, labels, weights):
    if torch.equal(weights, torch.ones_like(weights)):
        return F.cross_entropy(logits, labels)
    return (F.cross_entropy(logits, labels, reduction="none") * weights).mean()


def weighted_auxiliary_loss(logits, teacher, temperature, weights):
    if torch.equal(weights, torch.ones_like(weights)):
        return auxiliary_loss(logits, teacher, temperature)
    q = F.softmax(teacher.detach() / temperature, -1)
    individual = -(q * F.log_softmax(logits / temperature, -1)).sum(-1) * temperature**2
    return (individual * weights).mean()


def combined_direction(student, snapshot, x, visible_y, teacher, weights, anchor, temperature, beta,
                       *, snapshot_batch_size=None, labelled_kl_cap=None):
    sup = weighted_supervised_loss(student(x), visible_y, weights)
    gs = torch.autograd.grad(sup, tuple(student.parameters()))
    # The minibatch is shuffled, so its prefix is a subsample of the same labeled batch.
    selected = slice(snapshot_batch_size)
    if labelled_kl_cap is None:
        aux = weighted_auxiliary_loss(snapshot(x[selected]), teacher[selected], temperature, weights[selected])
    else:
        if not bool((weights == 1).all()):
            raise ValueError("The labelled KL cap is implemented for unit weights only.")
        aux = capped_auxiliary_loss(snapshot(x[selected]), teacher[selected], temperature, labelled_kl_cap)
    hs = torch.autograd.grad(aux, tuple(snapshot.parameters()))
    direction = [g.detach() - beta * (h.detach() - a) for g, h, a in zip(gs, hs, anchor)]
    return direction, float(sup.detach())


@torch.no_grad()
def last_layer_moments(snapshot, visible_x, visible_y, teacher, weights, temperature,
                       batch_size, device, ridge=0.05):
    """Exact empirical trace moments of per-example FINAL-LAYER gradients.

    Optional power-tuning heuristic: fit a scalar to weighted gradient covariance.
    This is inspired by control-variate/power tuning; it is NOT a reproduction
    of formal PPI++ inference or a guarantee about full-network/test variance.
    Coefficient is fitted on visible labels, frozen during the next epoch.
    """
    snapshot.eval()
    head = snapshot[-1]
    dimension = head.out_features * (head.in_features + 1)
    mean_g = torch.zeros(dimension, dtype=torch.float64, device=device)
    mean_h = torch.zeros_like(mean_g)
    gg, hh, gh = (torch.zeros((), dtype=torch.float64, device=device) for _ in range(3))
    n = len(visible_y)
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        x = visible_x[start:stop].to(device=device, dtype=head.weight.dtype) / 255.0
        # StudentMLP subclasses Sequential with a zero-argument constructor;
        # slicing Sequential would try to reconstruct that subclass.
        features = x
        for layer in list(snapshot.children())[:-1]:
            features = layer(features)
        logits = head(features)
        y = visible_y[start:stop].to(device)
        w = weights[start:stop].to(device=device, dtype=torch.float64)
        q = F.softmax(teacher[start:stop].to(device) / temperature, -1)
        g = (F.softmax(logits, -1) - F.one_hot(y, 10)).double() * w[:, None]
        h = (temperature * (F.softmax(logits / temperature, -1) - q)).double() * w[:, None]
        f = torch.cat([features.double(), torch.ones(len(features), 1, device=device)], 1)
        factor = f.square().sum(-1)
        mean_g.add_((g.T @ f).reshape(-1) / n)
        mean_h.add_((h.T @ f).reshape(-1) / n)
        gg.add_((factor * g.square().sum(-1)).sum() / n)
        hh.add_((factor * h.square().sum(-1)).sum() / n)
        gh.add_((factor * (g * h).sum(-1)).sum() / n)
    var_g = max(0.0, float(gg - mean_g.square().sum()))
    var_h = max(0.0, float(hh - mean_h.square().sum()))
    cov = float(gh - (mean_g * mean_h).sum())
    coefficient = float(np.clip(cov / ((1 + ridge) * var_h), 0, 1)) if var_h > 1e-14 else 0.0
    return {"head_var_supervised": var_g, "head_var_control": var_h,
            "head_covariance": cov, "head_correlation": float(cov / max(1e-14, np.sqrt(var_g * var_h))),
            "tuned_total_beta": coefficient, "tuning_ridge": ridge}


def confusion_metrics(confusion):
    cm = np.asarray(confusion, dtype=float)
    tp = cm.diagonal()
    recall = np.divide(tp, cm.sum(1), out=np.zeros(10), where=cm.sum(1) > 0)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(10), where=cm.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(10), where=precision + recall > 0)
    return {"accuracy_pct": float(100 * tp.sum() / cm.sum()),
            "macro_f1": float(f1.mean()), "balanced_accuracy_pct": float(100 * recall.mean()),
            "low_group_recall_pct": float(100 * recall[:5].mean()),
            "high_group_recall_pct": float(100 * recall[5:].mean())}, [
        {"digit": i, "precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(f1[i]), "test_count": int(cm[i].sum())} for i in range(10)]
