"""Client-side context and benign local training.

``Context`` carries the settings shared by benign training and the attack.
Benign clients run plain SGD for ``local_epochs``.
"""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn, optim
from torch.utils.data import DataLoader


@dataclass
class Context:
    device: str
    learning_rate: float
    batch_size: int
    local_epochs: int
    attacker_epochs: int
    gamma: float
    momentum: float
    weight_decay: float
    target_label: int
    input_size: int
    image_channels: int
    num_workers: int = 0


def make_optimizer(model: nn.Module, ctx: Context, round_index: int) -> optim.Optimizer:
    """SGD with learning rate ``lr * gamma ** round``."""
    lr = ctx.learning_rate * (ctx.gamma ** round_index)
    return optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=ctx.momentum,
        weight_decay=ctx.weight_decay,
    )


def make_loader(dataset, ctx: Context, shuffle: bool = True, batch_size: Optional[int] = None) -> DataLoader:
    use_cuda = str(ctx.device).startswith("cuda")
    # Keep persistent_workers=False: there is one loader per client, and keeping
    # all their workers alive exhausts file descriptors over a long run.
    return DataLoader(
        dataset,
        batch_size=batch_size or ctx.batch_size,
        shuffle=shuffle,
        num_workers=ctx.num_workers,
        pin_memory=use_cuda,
        persistent_workers=False,
        drop_last=False,
    )


def train_benign(model: nn.Module, loader: DataLoader, ctx: Context, round_index: int):
    """Standard supervised local training; returns the updated state-dict."""
    model.train()
    optimizer = make_optimizer(model, ctx, round_index)
    criterion = nn.CrossEntropyLoss()
    device = ctx.device
    for _ in range(ctx.local_epochs):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
    return model.state_dict()
