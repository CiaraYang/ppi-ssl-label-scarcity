"""DeepOBS model structures, implemented independently with current PyTorch.

Source: fsschneider/DeepOBS, develop/deepobs/pytorch/testproblems/
testproblems_modules.py (net_mnist_2c2d and net_mlp).
Same truncated-normal distributions, but PyTorch RNG rather than DeepOBS's
SciPy-based RNG: a matching integer seed does not imply matching weights.
"""
from torch import nn


def _initialize(model: nn.Module, std: float, bias: float) -> None:
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(layer.weight, mean=0, std=std, a=-2 * std, b=2 * std)
            nn.init.constant_(layer.bias, bias)


class Teacher2C2D(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(7 * 7 * 64, 1024), nn.ReLU(), nn.Linear(1024, 10))
        _initialize(self, std=0.05, bias=0.05)


class StudentMLP(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Flatten(), nn.Linear(784, 1000), nn.ReLU(),
            nn.Linear(1000, 500), nn.ReLU(), nn.Linear(500, 100), nn.ReLU(),
            nn.Linear(100, 10))
        _initialize(self, std=0.03, bias=0.0)
