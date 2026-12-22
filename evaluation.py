"""Evaluation of the global model on the held-out test set.

- CDA:  clean data accuracy (main task), in %.
- ASR:  attack success rate (backdoor task), in %: share of triggered test
        images whose true label is not the target that are classified as the target.
- PSNR: mean peak signal-to-noise ratio, in dB, between each of those clean test
        images and its triggered version. Higher means a less visible trigger.
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class EvalResult:
    cda: float
    asr: float
    psnr: Optional[float] = None  # None when it was not requested


def psnr_per_image(clean, triggered, max_value=1.0):
    """PSNR in dB of every image of a (N, C, H, W) batch with pixels in [0, max_value]."""
    mse = ((clean - triggered) ** 2).flatten(start_dim=1).mean(dim=1)
    # The floor caps identical images at 100 dB instead of infinity.
    return 10.0 * torch.log10(max_value ** 2 / mse.clamp_min(1e-10 * max_value ** 2))


@torch.no_grad()
def evaluate(model, test_loader, attack, device, with_psnr=False):
    model.eval()
    correct = total = hits = triggered_total = 0
    psnr_sum = 0.0
    target = attack.target_label

    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        correct += (model(images).argmax(dim=1) == labels).sum().item()
        total += len(labels)

        clean = images[labels != target]
        if len(clean):
            triggered = attack.apply_trigger(clean)
            hits += (model(triggered).argmax(dim=1) == target).sum().item()
            triggered_total += len(clean)
            if with_psnr:
                psnr_sum += psnr_per_image(clean, triggered).double().sum().item()

    return EvalResult(
        cda=100.0 * correct / max(total, 1),
        asr=100.0 * hits / max(triggered_total, 1),
        psnr=psnr_sum / triggered_total if with_psnr and triggered_total else None,
    )
