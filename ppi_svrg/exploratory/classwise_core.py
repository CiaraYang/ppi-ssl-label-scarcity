"""Bounded and class-stratified gradient controls for the MNIST add-on.

Strata use TEACHER-predicted classes, available on every X. Hidden true Y may
only be used by the mask simulator; no training/anchor function accepts them.
"""

from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

METHODS = (
    "ppi_original",
    "stable_soft",
    "bounded_unweighted",
    "bounded_weighted",
    "classwise_bounded",
    "distill_only",
    "hard_unbounded",
    "quantile_bounded",
    "classwise_quantile",
)


def make_class_mask(y, budget, ratio, focus_digits, mask_seed, original_visible=None):
    """Keep B and the 10-class test population fixed; alter LABEL availability.

    ratio = P(label|focus)/P(label|other). At 1 use fixed-size uniform MCAR.
    Otherwise Bernoulli sampling has explicit inclusion probabilities. Defaults
    reproduce the previous mild/severe masks exactly; masks are never retried.
    """
    y = np.asarray(y, dtype=np.int64)
    focus = np.asarray(sorted(focus_digits), dtype=np.int64)
    if not 0 < ratio <= 1 or not 0 < budget < len(y):
        raise ValueError("Need 0 < ratio <= 1 and 0 < label budget < pool size")
    if (
        len(focus) == 0
        or len(focus) >= 10
        or len(set(focus.tolist())) != len(focus)
        or np.any((focus < 0) | (focus > 9))
    ):
        raise ValueError("Focus digits must be a nonempty proper subset of digits 0..9")
    rng = np.random.default_rng(np.random.SeedSequence([mask_seed, 7730]))
    if ratio == 1:
        pi = np.full(len(y), budget / len(y))
        visible = (
            np.asarray(original_visible).copy()
            if original_visible is not None
            and len(original_visible) == budget
            and mask_seed == 0
            else rng.choice(len(y), budget, replace=False)
        )
    else:
        score = np.where(np.isin(y, focus), ratio, 1.0)
        pi = budget * score / score.sum()
        if pi.max() >= 1:
            raise ValueError(
                "Budget and ratio imply probability >=1; reduce the label budget"
            )
        visible = rng.permutation(np.flatnonzero(rng.random(len(y)) < pi))
    if len(visible) == 0:
        raise ValueError(
            "Zero revealed labels; increase budget. No mask resampling is performed."
        )
    return (
        visible.astype(np.int64),
        pi[visible],
        {
            "focus_digits": focus.tolist(),
            "label_probability_ratio": float(ratio),
            "expected_labels": float(pi.sum()),
            "realized_labels": len(visible),
            "visible_class_counts": np.bincount(y[visible], minlength=10).tolist(),
            "pi_min": float(pi.min()),
            "pi_max": float(pi.max()),
            "mask_seed": mask_seed,
            "test_policy": "all original 10 classes; no class filtering or test-set rebalance",
        },
    )


def hard_auxiliary(logits, teacher_logits, cap):
    target = teacher_logits.detach().argmax(-1)
    losses = F.cross_entropy(logits, target, reduction="none")
    maximum = cap[target] if isinstance(cap, torch.Tensor) else cap
    return losses if maximum is None else losses.clamp(max=maximum)


@torch.no_grad()
def fit_class_caps(
    snapshot, images, teacher, quantile, lower_cap, upper_cap, batch_size, device
):
    """Teacher-class loss quantiles on B: X and predictions only, NO true labels.

    Keep more difficult examples in a hard/underrepresented predicted class
    instead of applying the same absolute confidence cutoff to every class.
    Caps are detached/fixed within the epoch and uniformly bounded above.
    """
    snapshot.eval()
    losses = []
    strata = []
    for start in range(0, len(images), batch_size):
        x = (
            images[start : start + batch_size].to(
                device=device, dtype=next(snapshot.parameters()).dtype
            )
            / 255
        )
        target = teacher[start : start + batch_size].argmax(-1).to(device)
        losses.append(
            F.cross_entropy(snapshot(x), target, reduction="none").cpu().numpy()
        )
        strata.append(target.cpu().numpy())
    loss = np.concatenate(losses)
    group = np.concatenate(strata)
    caps = np.full(10, lower_cap, dtype=np.float32)
    rows = []
    for s in range(10):
        value = loss[group == s]
        raw = float(np.quantile(value, quantile)) if len(value) else lower_cap
        caps[s] = min(upper_cap, max(lower_cap, raw))
        rows.append(
            {
                "teacher_stratum": s,
                "pool_count": len(value),
                "loss_quantile": raw,
                "cap": float(caps[s]),
                "clipped_fraction": (
                    float(np.mean(value > caps[s])) if len(value) else None
                ),
            }
        )
    return torch.from_numpy(caps).to(device), rows


def auxiliary_mean(logits, teacher_logits, weights, coefficients, cap):
    strata = teacher_logits.detach().argmax(-1)
    return (
        hard_auxiliary(logits, teacher_logits, cap) * weights * coefficients[strata]
    ).mean()


def class_anchor(
    snapshot, images, teacher_logits, coefficients, cap, batch_size, device
):
    """Full B mean of c_S grad g. SAME c_S is used on labeled minibatches."""
    snapshot.eval()
    params = tuple(snapshot.parameters())
    average = [torch.zeros_like(p) for p in params]
    n = len(images)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        x = images[start:stop].to(device=device, dtype=params[0].dtype) / 255
        teacher = teacher_logits[start:stop].to(device)
        loss = auxiliary_mean(
            snapshot(x),
            teacher,
            torch.ones(stop - start, device=device),
            coefficients,
            cap,
        )
        gradients = torch.autograd.grad(loss, params)
        for a, g in zip(average, gradients):
            a.add_(g.detach(), alpha=(stop - start) / n)
    return average


def bounded_direction(
    student, snapshot, x, labels, teacher, weights, coefficients, cap, anchor, ramp
):
    from ppi_svrg.mnar_core import weighted_supervised_loss

    loss = weighted_supervised_loss(student(x), labels, weights)
    gs = torch.autograd.grad(loss, tuple(student.parameters()))
    auxiliary = auxiliary_mean(snapshot(x), teacher, weights, coefficients, cap)
    hs = torch.autograd.grad(auxiliary, tuple(snapshot.parameters()))
    return [
        g.detach() - ramp * (h.detach() - a) for g, h, a in zip(gs, hs, anchor)
    ], float(loss.detach())


def solve_class_controls(
    covariance,
    cross_covariance,
    effective_counts,
    ridge=0.25,
    pseudocount=32.0,
    prior=1.0,
):
    """Box-constrained ridge trace-variance fit, with a fixed prior for sparse strata.

    Minimize c'Cov(H)c - 2 c'Cov(H,G) + sum lambda_s*(c_s-prior)^2.
    Cross-stratum covariance is retained. Coordinate descent, no scipy required.
    This is a training-only heuristic, not a transferred StratPPI theorem.
    """
    covariance = np.asarray(covariance, dtype=float)
    covariance = (covariance + covariance.T) / 2
    cross = np.asarray(cross_covariance, dtype=float)
    count = np.asarray(effective_counts, dtype=float)
    diagonal = np.maximum(np.diag(covariance), 0)
    epsilon = max(1e-14, float(diagonal.max()) * 1e-10)
    penalty = ridge * diagonal * pseudocount / (count + pseudocount) + epsilon
    matrix = covariance + np.diag(penalty)
    rhs = cross + penalty * prior
    c = np.full(len(cross), np.clip(prior, 0, 1), dtype=float)
    iterations = 0
    for iterations in range(1000):
        previous = c.copy()
        for s in range(len(c)):
            partial = float(matrix[s] @ c - matrix[s, s] * c[s])
            c[s] = np.clip((rhs[s] - partial) / max(epsilon, matrix[s, s]), 0, 1)
        if np.max(np.abs(c - previous)) < 1e-8:
            break

    def objective(a):
        return float(
            a @ covariance @ a - 2 * cross @ a + np.sum(penalty * (a - prior) ** 2)
        )

    return c, {
        "fit_iterations": iterations + 1,
        "objective_at_prior": objective(np.full(len(c), prior)),
        "objective_fitted": objective(c),
        "ridge_penalties": penalty.tolist(),
    }


@torch.no_grad()
def fit_class_controls(
    snapshot,
    visible_x,
    labels,
    teacher,
    weights,
    cap,
    batch_size,
    device,
    ridge=0.25,
    pseudocount=32.0,
):
    """Analytic final-layer trace covariance for teacher-class control functions.

    All labels here are OBSERVED. The full 10x10 covariance includes negative
    cross-stratum mean products; fitting ten unrelated scalar ratios would omit
    this component. Accumulation is CPU float64 for numerical reliability.
    """
    snapshot.eval()
    head = snapshot[-1]
    d = head.out_features * (head.in_features + 1)
    mean_g = torch.zeros(d, dtype=torch.float64)
    means_h = torch.zeros(10, d, dtype=torch.float64)
    raw_hh = torch.zeros(10, dtype=torch.float64)
    raw_gh = torch.zeros(10, dtype=torch.float64)
    raw_gg = 0.0
    n_class = np.zeros(10, dtype=int)
    agree = np.zeros(10, dtype=int)
    sum_w, sum_w2 = np.zeros(10), np.zeros(10)
    n = len(labels)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        x = visible_x[start:stop].to(device=device, dtype=head.weight.dtype) / 255
        features = x
        for layer in list(snapshot.children())[:-1]:
            features = layer(features)
        logits = head(features).detach().cpu()
        features = features.detach().cpu().double()
        target = teacher[start:stop].argmax(-1).cpu()
        y = labels[start:stop].cpu()
        w = weights[start:stop].cpu().double()
        probs = logits.softmax(-1).double()
        g = (probs - F.one_hot(y, 10)) * w[:, None]
        h = (probs - F.one_hot(target, 10)) * w[:, None]
        if cap is not None:
            maximum = (
                cap.detach().cpu()[target] if isinstance(cap, torch.Tensor) else cap
            )
            active = F.cross_entropy(logits, target, reduction="none") <= maximum
            h *= active[:, None]
        f = torch.cat([features, torch.ones(len(features), 1, dtype=torch.float64)], 1)
        norm_f = f.square().sum(-1)
        mean_g += (g.T @ f).reshape(-1) / n
        raw_gg += float((norm_f * g.square().sum(-1)).sum() / n)
        for s in range(10):
            index = target == s
            if not index.any():
                continue
            means_h[s] += (h[index].T @ f[index]).reshape(-1) / n
            raw_hh[s] += (norm_f[index] * h[index].square().sum(-1)).sum() / n
            raw_gh[s] += (norm_f[index] * (g[index] * h[index]).sum(-1)).sum() / n
            n_class[s] += int(index.sum())
            agree[s] += int((y[index] == s).sum())
            sum_w[s] += float(w[index].sum())
            sum_w2[s] += float(w[index].square().sum())
    covariance = torch.diag(raw_hh) - means_h @ means_h.T
    cross = raw_gh - means_h @ mean_g
    effective = np.divide(sum_w**2, sum_w2, out=np.zeros(10), where=sum_w2 > 0)
    c, fit = solve_class_controls(
        covariance.numpy(), cross.numpy(), effective, ridge, pseudocount
    )
    var_g = max(0, raw_gg - float(mean_g.square().sum()))
    var_v = var_g - 2 * float(c @ cross.numpy()) + float(c @ covariance.numpy() @ c)
    by_class = [
        {
            "teacher_stratum": s,
            "observed_count": int(n_class[s]),
            "effective_count": float(effective[s]),
            "teacher_agreement_on_visible": (
                float(agree[s] / n_class[s]) if n_class[s] else None
            ),
            "coefficient": float(c[s]),
        }
        for s in range(10)
    ]
    return (
        c.astype(np.float32),
        {
            **fit,
            "head_var_supervised": var_g,
            "head_fitted_variance_ratio": var_v / max(1e-14, var_g),
        },
        by_class,
    )
