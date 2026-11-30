"""True-label control variates for mini-batch SVRG."""

import torch
from torch.nn import functional as F


SNAPSHOT_INTERVALS = {"ppi_svrg": 1, "svrg": 1, "svrg_2epoch": 2}


def labeled_anchor_gradient(snapshot, images, labels, batch_size, device):
    """Mean gradient over the visible labels, including the final short batch."""
    parameters = tuple(snapshot.parameters())
    average = [torch.zeros_like(parameter) for parameter in parameters]
    n_labels = len(labels)
    for start in range(0, n_labels, batch_size):
        stop = min(start + batch_size, n_labels)
        x = images[start:stop].to(device=device, dtype=parameters[0].dtype) / 255.0
        y = labels[start:stop].to(device)
        loss = F.cross_entropy(snapshot(x), y)
        gradients = torch.autograd.grad(loss, parameters)
        for mean_gradient, batch_gradient in zip(average, gradients):
            mean_gradient.add_(batch_gradient, alpha=(stop - start) / n_labels)
    return average


def labeled_svrg_direction(student, snapshot, x, y, anchor):
    """Subtract the snapshot batch gradient and add the full labeled anchor."""
    current_loss = F.cross_entropy(student(x), y)
    snapshot_loss = F.cross_entropy(snapshot(x), y)
    current_gradient = torch.autograd.grad(current_loss, tuple(student.parameters()))
    snapshot_gradient = torch.autograd.grad(snapshot_loss, tuple(snapshot.parameters()))
    direction = [current - previous + mean for current, previous, mean in
                 zip(current_gradient, snapshot_gradient, anchor)]
    return direction, float(current_loss.detach())
