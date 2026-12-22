"""Model definitions.

ResNet-18 uses GroupNorm instead of BatchNorm: GroupNorm is stateless, so it
avoids aggregating running statistics across federated clients. The CIFAR stem
(3x3 stride-1 conv, no max-pool) keeps the spatial resolution of small images.
A small CNN is provided for 28x28 MNIST images.
"""

import torch.nn as nn
import torch.nn.functional as F
import torchvision


def build_model(architecture: str, num_classes: int, in_channels: int = 3) -> nn.Module:
    arch = architecture.lower()
    if arch == "resnet18":
        model = torchvision.models.resnet18(
            num_classes=num_classes,
            norm_layer=lambda c: nn.GroupNorm(32, c),
        )
        # CIFAR-style stem: keep spatial resolution on small images.
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model
    if arch == "simplecnn":
        return SimpleCNN(num_classes=num_classes, in_channels=in_channels)
    raise ValueError(f"Unknown architecture '{architecture}'. Use 'resnet18' or 'simplecnn'.")


class SimpleCNN(nn.Module):
    """Two conv blocks + two linear layers with GroupNorm (28x28 inputs only)."""

    def __init__(self, num_classes: int = 10, in_channels: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3)
        self.bn1 = nn.GroupNorm(32, 32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.bn2 = nn.GroupNorm(32, 64)
        self.fc1 = nn.Linear(64 * 24 * 24, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
