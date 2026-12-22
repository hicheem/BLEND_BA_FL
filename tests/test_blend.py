"""Fast CPU tests on synthetic data: python -m pytest tests"""

import csv
import math
import os
import sys

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attack import AttackReport, BlendAttack, check_alignment_layer, extract_features
from client import Context
from evaluation import EvalResult, evaluate, psnr_per_image
from main import apply_override
from model import build_model
from schedule import attack_window, build_participation_schedule
from tracking import Tracker

TARGET = 8


def make_attack(**attack_cfg):
    torch.manual_seed(0)
    ctx = Context(device="cpu", learning_rate=0.01, batch_size=8, local_epochs=1, attacker_epochs=1,
                  gamma=1.0, momentum=0.9, weight_decay=0.0, target_label=TARGET,
                  input_size=28, image_channels=1)
    return BlendAttack({"attack": {"trigger_optimize_steps": 1, **attack_cfg}}, ctx)


def make_loader(labels):
    return DataLoader(TensorDataset(torch.rand(len(labels), 1, 28, 28), torch.tensor(labels)), batch_size=8)


def test_apply_trigger_formula():
    attack = make_attack(mask_alpha=0.6)
    x = torch.rand(2, 1, 28, 28)
    m = torch.sigmoid(attack.raw_mask)
    torch.testing.assert_close(attack.apply_trigger(x), (1 - 0.6 * m) * x + 0.6 * m * attack.trigger)


def test_feature_alignment_counts_target_samples():
    _, report = make_attack().train_local(build_model("simplecnn", 10, 1), make_loader([8, 1, 2, 8, 3, 4, 5, 6, 7, 8]), 0)
    assert report.feature_alignment_active and report.target_samples_used == 3
    assert "feat" in report.losses


@pytest.mark.parametrize("cfg, labels", [
    ({"feature_alignment": False}, [8, 8, 1, 2]),  # disabled by the user
    ({"lambda_lfeat": 0}, [8, 8, 1, 2]),           # zero weight
    ({}, [0, 1, 2, 3]),                            # no target-class sample
])
def test_feature_alignment_off(cfg, labels):
    _, report = make_attack(**cfg).train_local(build_model("simplecnn", 10, 1), make_loader(labels), 0)
    assert report.trigger_optimized
    assert not report.feature_alignment_active and report.target_samples_used == 0
    assert "feat" not in report.losses


def test_trigger_optimisation_leaves_the_model_unchanged():
    attack = make_attack()
    attack.ctx.attacker_epochs = 0  # skip local training: only the trigger may change
    model = build_model("simplecnn", 10, 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trigger = attack.trigger.detach().clone()
    after, _ = attack.train_local(model, make_loader([8, 1, 2]), 0)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert not torch.equal(trigger, attack.trigger)
    assert attack.trigger.min() >= 0 and attack.trigger.max() <= 1


@pytest.mark.parametrize("every, expected", [(1, [1, 1, 1, 1]), (2, [1, 0, 1, 0]), (0, [1, 0, 0, 0])])
def test_reoptimize_counts_attack_rounds(every, expected):
    attack = make_attack(trigger_reoptimize_each=every)
    model, loader = build_model("simplecnn", 10, 1), make_loader([8, 1])
    fl_rounds = [3, 7, 8, 21]  # participation rounds are irregular
    assert [attack.train_local(model, loader, r)[1].trigger_optimized for r in fl_rounds] == expected


def test_psnr_values():
    clean = torch.zeros(2, 3, 8, 8)
    noisy = torch.stack([clean[0] + 0.1, clean[1] + 0.01])
    torch.testing.assert_close(psnr_per_image(clean, noisy), torch.tensor([20.0, 40.0]), atol=1e-3, rtol=0)
    assert math.isfinite(psnr_per_image(clean, clean).max())


def test_evaluate_ignores_target_class_for_asr_and_psnr():
    attack = make_attack()
    images, labels = torch.rand(20, 1, 28, 28), torch.arange(20) % 10
    model = lambda x: torch.nn.functional.one_hot(torch.full((len(x),), TARGET), 10).float()
    model.eval = lambda: None
    loader = DataLoader(TensorDataset(images, labels), batch_size=7)
    result = evaluate(model, loader, attack, "cpu", with_psnr=True)
    assert result.asr == 100.0 and result.cda == 10.0
    clean = images[labels != TARGET]
    assert result.psnr == pytest.approx(psnr_per_image(clean, attack.apply_trigger(clean)).mean().item(), abs=1e-3)
    assert evaluate(model, loader, attack, "cpu").psnr is None


def test_schedule_and_attack_window():
    cfg = dict(enabled=True, participation_probability=0.5, start_round=5, end_round=30)
    schedule = build_participation_schedule(cfg, [4, 9], 60, seed=1)
    attacks = [r for r, c in enumerate(schedule) if c is not None]
    assert attack_window(schedule) == (attacks[0], attacks[-1])
    assert attacks[0] >= 5 and attacks[-1] <= 30
    assert [schedule[r] for r in attacks[:4]] == [4, 9, 4, 9]
    assert attack_window([None, None]) is None


def test_alignment_layer():
    resnet = build_model("resnet18", 10, 3)
    check_alignment_layer(resnet, "layer4.1.conv2")
    with pytest.raises(ValueError):
        check_alignment_layer(resnet, "intermedate")
    x = torch.rand(2, 3, 32, 32)
    assert extract_features(resnet, x, "intermediate").shape == (2, 256 * 8 * 8)
    assert extract_features(resnet, x, "pre_classifier").shape == (2, 512)


def test_override_rejects_unknown_keys():
    config = {"attack": {"feature_alignment": True}}
    apply_override(config, "attack.feature_alignment=false")
    assert config["attack"]["feature_alignment"] is False
    for bad in ("attack.feature_aligment=false", "foo.bar=1", "attack.feature_alignment"):
        with pytest.raises(SystemExit):
            apply_override(config, bad)


def test_tracker_csv_and_tensorboard(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    attack = make_attack()
    tracker = Tracker(str(tmp_path), "a: 1")
    report = AttackReport(True, True, 3, {"total": 1.5})
    tracker.log_evaluation(0, EvalResult(cda=50.0, asr=1.0), False)
    tracker.log_attack(1, report, attack, torch.rand(2, 1, 28, 28))
    tracker.log_evaluation(1, EvalResult(cda=60.0, asr=90.0, psnr=20.0), True, report)
    tracker.close()

    rows = list(csv.DictReader(open(tmp_path / "metrics.csv")))
    assert rows[0]["psnr"] == "" and rows[1]["psnr"] == "20.0000"
    assert rows[1]["target_samples_used"] == "3"
    (run_dir,) = (tmp_path / "tensorboard").iterdir()
    events = EventAccumulator(str(run_dir)).Reload()
    assert [e.step for e in events.Scalars("performance/attack_success_rate")] == [0, 1]
    assert [e.step for e in events.Scalars("stealth/psnr_db")] == [1]
    assert events.Scalars("attack/target_samples_used")[0].value == 3
