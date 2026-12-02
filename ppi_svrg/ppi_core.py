"""Equations (25) and Appendix C.2.3--C.2.6 of PPI-SVRG (2026)."""
from __future__ import annotations

import torch
from torch.nn import functional as F

PPI_CONFIG = {
    "adam": {"temperature": 1.5, "alpha": 0.6, "u_max": 0.7, "ramp_u": 0.10},
    "momentum": {"temperature": 1.2, "alpha": 0.92, "u_max": 0.95, "ramp_u": 0.02},
}


def auxiliary_loss(student_logits, teacher_logits, temperature: float):
    """T^2 CE(softmax(teacher/T), softmax(student/T)); teacher is detached."""
    q = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    return -(q * F.log_softmax(student_logits / temperature, dim=-1)).sum(-1).mean() * temperature**2


def capped_auxiliary_loss(student_logits, teacher_logits, temperature: float, cap: float):
    """auxiliary_loss with each image's KL(q || p_T) capped at `cap` (bounded-PPI labelled term).

    Below the cap the gradient equals auxiliary_loss's; above it the image contributes no gradient.
    """
    q = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    log_p = F.log_softmax(student_logits / temperature, dim=-1)
    entropy = -(q * torch.log(q.clamp_min(1e-12))).sum(-1)
    kl = -(q * log_p).sum(-1) - entropy
    return ((kl.clamp_max(cap) + entropy) * temperature**2).mean()


def ramp_strength(step: int, total_steps: int, config: dict, rho: float) -> float:
    progress = step / max(1, total_steps)
    return config["alpha"] * config["u_max"] * min(1.0, progress / config["ramp_u"]) * rho


def anchor_gradient(snapshot, images, teacher_logits, temperature, batch_size, device):
    """Exact mean auxiliary gradient over ALL B, including its final short batch.

    images: CPU uint8 tensor (n,1,28,28); teacher_logits: CPU float tensor (n,10).
    Neither B labels nor true unlabeled labels are arguments to this function.
    """
    snapshot.eval()
    params = tuple(snapshot.parameters())
    average = [torch.zeros_like(p) for p in params]
    n = len(images)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        x = images[start:stop].to(device=device, dtype=params[0].dtype) / 255.0
        teacher = teacher_logits[start:stop].to(device)
        loss = auxiliary_loss(snapshot(x), teacher, temperature)
        gradients = torch.autograd.grad(loss, params)
        for accum, grad in zip(average, gradients):
            accum.add_(grad.detach(), alpha=(stop - start) / n)
    return average


def corrected_gradients(student, snapshot, x, y, teacher_logits, anchor, temperature, strength):
    """v = grad CE(current) - strength * (grad g(snapshot) - anchor).

    The auxiliary minibatch gradient MUST be evaluated at the frozen snapshot.
    Replacing snapshot(x) by student(x) implements a different algorithm.
    """
    loss = F.cross_entropy(student(x), y)
    supervised = torch.autograd.grad(loss, tuple(student.parameters()))
    aux = auxiliary_loss(snapshot(x), teacher_logits, temperature)
    control = torch.autograd.grad(aux, tuple(snapshot.parameters()))
    direction = [g.detach() - strength * (h.detach() - a)
                 for g, h, a in zip(supervised, control, anchor)]
    return direction, float(loss.detach())


def make_optimizer(model, name: str, lr: float):
    """Vanilla torch optimizers implement the displayed Appendix C.2.6 updates.

    No clipping, L2 penalty, AdamW, lr scheduling, or additional pseudo-label loss.
    Baseline and PPI use identical optimizer settings.
    """
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98),
                                eps=1e-8, weight_decay=0, foreach=False)
    if name == "momentum":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.92,
                               dampening=0, weight_decay=0, nesterov=True,
                               foreach=False)
    raise ValueError(name)
