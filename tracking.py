"""Result logging: metrics.csv and TensorBoard."""

import csv
import os
from datetime import datetime

import torch

CSV_COLUMNS = ["round", "asr", "cda", "attacker_participated",
               "psnr", "feature_alignment_active", "target_samples_used"]


class Tracker:
    def __init__(self, out_dir, config_text, use_tensorboard=True):
        self._file = open(os.path.join(out_dir, "metrics.csv"), "w", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(CSV_COLUMNS)
        self.tb = None
        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            # One folder per run, so re-running an experiment does not mix curves.
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.tb = SummaryWriter(os.path.join(out_dir, "tensorboard", stamp))
            self.tb.add_text("config", f"```yaml\n{config_text}\n```")

    def log_attack(self, round_index, report, attack, sample_images):
        """Log a round in which the malicious client took part."""
        if self.tb is None:
            return
        self.tb.add_scalar("attack/feature_alignment_active",
                           int(report.feature_alignment_active), round_index)
        self.tb.add_scalar("attack/target_samples_used", report.target_samples_used, round_index)
        for name, value in report.losses.items():
            self.tb.add_scalar(f"trigger_loss/{name}", value, round_index)
        if report.trigger_optimized:
            with torch.no_grad():
                pairs = torch.cat([sample_images, attack.apply_trigger(sample_images)])
                self.tb.add_image("trigger/pattern", attack.trigger[0].clamp(0, 1), round_index)
                self.tb.add_image("trigger/mask", attack.mask[0], round_index)
                self.tb.add_images("trigger/clean_then_poisoned", pairs.clamp(0, 1), round_index)

    def log_evaluation(self, round_index, result, attacker_in, report=None):
        """Log one evaluated round. ``report`` is None when the attacker did not act."""
        self._csv.writerow([
            round_index, f"{result.asr:.4f}", f"{result.cda:.4f}", int(attacker_in),
            "" if result.psnr is None else f"{result.psnr:.4f}",
            "" if report is None else int(report.feature_alignment_active),
            "" if report is None else report.target_samples_used,
        ])
        self._file.flush()
        if self.tb is not None:
            self.tb.add_scalar("performance/main_task_accuracy", result.cda, round_index)
            self.tb.add_scalar("performance/attack_success_rate", result.asr, round_index)
            self.tb.add_scalar("attack/participated", int(attacker_in), round_index)
            if result.psnr is not None:
                self.tb.add_scalar("stealth/psnr_db", result.psnr, round_index)

    def close(self):
        self._file.close()
        if self.tb is not None:
            self.tb.close()
