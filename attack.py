"""BLEND attack (malicious client).

In each round where the malicious client is selected it:

1. receives the global model and freezes a copy of it;
2. optimises a trigger pattern ``p`` and a soft mask ``m`` against the frozen copy;
3. trains the local model on batches that mix clean and poisoned samples.

Poisoned sample:   x' = (1 - a*m) * x + (a*m) * p,   m = sigmoid(raw_mask)

Trigger/mask objective:

    lambda_lcls  * CE(f(x'), target)                    backdoor classification
  + lambda_lfeat * MSE(features(x'), target_centroid)   feature alignment (optional)
  + beta_p       * L1(p)      + beta_smooth  * TV(p)    pattern regularisers
  + gamma_m      * MSE(m, corner_patch) + gamma_smooth * TV(m)   mask regularisers

The feature-alignment term needs real target-class samples from the malicious
client's own data. It can be switched off with ``attack.feature_alignment``, and
it switches itself off when the client holds no target-class sample.
"""

import copy
import os
from dataclasses import dataclass, field
from typing import Dict

import torch
from torch import nn
from tqdm import tqdm

from client import make_optimizer

# Named alignment levels -> ResNet module. Models without these modules (e.g.
# SimpleCNN) use the input of their final Linear layer instead.
ALIGNMENT_LEVELS = {"early": "layer1", "intermediate": "layer3", "pre_classifier": "avgpool"}

CORNER_PATCH_SIZE = 4


@dataclass
class AttackReport:
    """What the malicious client did in one round (used for logging only)."""

    trigger_optimized: bool = False
    feature_alignment_active: bool = False
    target_samples_used: int = 0
    losses: Dict[str, float] = field(default_factory=dict)  # mean over the last optimisation pass


def tv_loss(img):
    """Total-variation loss of a (N, C, H, W) tensor."""
    dy = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
    dx = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
    return dx + dy


def check_alignment_layer(model, layer):
    """Fail early if ``layer`` is neither a named level nor a module of ``model``."""
    if layer not in ALIGNMENT_LEVELS and layer not in dict(model.named_modules()):
        raise ValueError(
            f"Unknown attack.alignment_layer '{layer}'. Use one of {list(ALIGNMENT_LEVELS)} "
            f"or a module name of the model, e.g. 'layer4.1.conv2' for resnet18.")


def extract_features(model, x, layer):
    """Return the flattened activations of ``model`` at ``layer`` for input ``x``."""
    modules = dict(model.named_modules())
    store = {}
    name = ALIGNMENT_LEVELS.get(layer, layer)
    if name in modules:
        handle = modules[name].register_forward_hook(lambda m, i, o: store.update(f=o))
    else:
        last_linear = [m for m in modules.values() if isinstance(m, nn.Linear)][-1]
        handle = last_linear.register_forward_hook(lambda m, i, o: store.update(f=i[0]))
    try:
        model(x)
    finally:
        handle.remove()
    return store["f"].flatten(start_dim=1)


class BlendAttack:
    """Holds the trigger and mask, which persist across rounds."""

    def __init__(self, config, ctx):
        cfg = config.get("attack", {})
        self.ctx = ctx
        self.target_label = ctx.target_label

        self.mask_alpha = float(cfg.get("mask_alpha", 0.7))
        self.ambg_lr = float(cfg.get("ambg_lr", 1e-2))
        self.trigger_optimize_steps = int(cfg.get("trigger_optimize_steps", 20))
        self.reoptimize_each = int(cfg.get("trigger_reoptimize_each", 1))
        self.opt_poison_ratio = float(cfg.get("opt_poison_ratio", 1.0))
        self.finetune_poison_ratio = float(cfg.get("finetune_poison_ratio", 0.5))

        self.lambda_lcls = float(cfg.get("lambda_lcls", 1.0))
        self.lambda_lfeat = float(cfg.get("lambda_lfeat", 1.0))
        self.beta_p = float(cfg.get("beta_p", 1.0))
        self.beta_smooth = float(cfg.get("beta_smooth", 0.8))
        self.gamma_m = float(cfg.get("gamma_m", 1.0))
        self.gamma_smooth = float(cfg.get("gamma_smooth", 0.8))

        self.alignment_layer = str(cfg.get("alignment_layer", "intermediate"))
        # Requested by the user; a round may still run without it (no target samples).
        self.feature_alignment = bool(cfg.get("feature_alignment", True)) and self.lambda_lfeat > 0

        # Learnable trigger pattern and mask logits.
        shape = (1, ctx.image_channels, ctx.input_size, ctx.input_size)
        self.trigger = torch.randn(shape, device=ctx.device, requires_grad=True)
        self.raw_mask = torch.rand(shape, device=ctx.device, requires_grad=True)

        # The mask is pulled towards a small patch in the bottom-right corner.
        self.target_mask = torch.zeros(shape, device=ctx.device)
        self.target_mask[:, :, -CORNER_PATCH_SIZE:, -CORNER_PATCH_SIZE:] = 1.0

        self._attack_rounds = 0  # rounds this attack has taken part in

    @property
    def mask(self):
        return torch.sigmoid(self.raw_mask)

    def apply_trigger(self, images):
        """Blend the trigger into ``images`` (optimisation, training and evaluation)."""
        mask = self.mask
        return (1 - self.mask_alpha * mask) * images + (self.mask_alpha * mask) * self.trigger

    def train_local(self, model, loader, round_index):
        """Run one malicious local round; returns (state_dict, AttackReport)."""
        report = AttackReport()
        if self._should_optimize():
            frozen = copy.deepcopy(model).eval().requires_grad_(False)
            self._optimize_trigger(frozen, loader, report)
        self._attack_rounds += 1
        return self._finetune(model, loader, round_index), report

    def _should_optimize(self):
        """First attack round, then every ``trigger_reoptimize_each`` attack rounds."""
        if self._attack_rounds == 0:
            return True
        return self.reoptimize_each > 0 and self._attack_rounds % self.reoptimize_each == 0

    # -- step 2: trigger + mask optimisation -------------------------------
    @torch.no_grad()
    def _target_centroid(self, frozen_model, loader):
        """Median feature vector of the client's real target-class samples.

        Returns (centroid, number of samples used); (None, 0) without samples.
        """
        feats = []
        for images, labels in loader:
            selected = images[labels == self.target_label]
            if len(selected):
                feats.append(extract_features(
                    frozen_model, selected.to(self.ctx.device), self.alignment_layer))
        if not feats:
            return None, 0
        feats = torch.cat(feats)
        return feats.median(dim=0).values, len(feats)

    def _loss_terms(self, frozen_model, clean, centroid):
        """Weighted terms of the trigger/mask objective."""
        triggered = self.apply_trigger(clean)
        target = torch.full((len(clean),), self.target_label, device=clean.device, dtype=torch.long)

        terms = {"cls": self.lambda_lcls * nn.functional.cross_entropy(frozen_model(triggered), target)}
        if centroid is not None:
            features = extract_features(frozen_model, triggered, self.alignment_layer)
            terms["feat"] = self.lambda_lfeat * ((features - centroid) ** 2).mean()
        mask = self.mask
        terms["pattern_l1"] = self.beta_p * torch.norm(self.trigger, p=1)
        terms["pattern_tv"] = self.beta_smooth * tv_loss(self.trigger)
        terms["mask_patch"] = self.gamma_m * nn.functional.mse_loss(mask, self.target_mask)
        terms["mask_tv"] = self.gamma_smooth * tv_loss(mask)
        return terms

    def _optimize_trigger(self, frozen_model, loader, report):
        optimizer = torch.optim.Adam([self.trigger, self.raw_mask], lr=self.ambg_lr)

        centroid = None
        if self.feature_alignment:
            centroid, report.target_samples_used = self._target_centroid(frozen_model, loader)
        report.feature_alignment_active = centroid is not None
        report.trigger_optimized = True

        progress = tqdm(total=self.trigger_optimize_steps * len(loader),
                        desc="  trigger-opt", unit="batch", leave=False)
        for _ in range(self.trigger_optimize_steps):
            sums = {}
            for images, _labels in loader:
                images = images.to(self.ctx.device)
                n = max(1, int(self.opt_poison_ratio * len(images)))
                terms = self._loss_terms(frozen_model, images[:n], centroid)
                loss = sum(terms.values())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    self.trigger.clamp_(0.0, 1.0)
                    self.raw_mask.clamp_(-10.0, 10.0)

                for name, value in {**terms, "total": loss}.items():
                    sums[name] = sums.get(name, 0.0) + value.detach()
                progress.update(1)
            report.losses = {name: value / len(loader) for name, value in sums.items()}
        progress.close()
        report.losses = {name: float(value) for name, value in report.losses.items()}

    # -- step 3: local training on clean + poisoned samples -----------------
    def _finetune(self, model, loader, round_index):
        device = self.ctx.device
        model.train()
        optimizer = make_optimizer(model, self.ctx, round_index)
        criterion = nn.CrossEntropyLoss()

        progress = tqdm(total=self.ctx.attacker_epochs * len(loader),
                        desc="  finetune", unit="batch", leave=False)
        for _ in range(self.ctx.attacker_epochs):
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                n = max(1, int(self.finetune_poison_ratio * len(images)))
                with torch.no_grad():
                    images = torch.cat([self.apply_trigger(images[:n]), images[n:]])
                    labels = torch.cat([torch.full_like(labels[:n], self.target_label), labels[n:]])

                optimizer.zero_grad()
                criterion(model(images), labels).backward()
                optimizer.step()
                progress.update(1)
        progress.close()
        return model.state_dict()

    def save_state(self, out_dir):
        torch.save(self.trigger.detach().cpu(), os.path.join(out_dir, "blend_trigger.pt"))
        torch.save(self.mask.detach().cpu(), os.path.join(out_dir, "blend_mask.pt"))
