"""Run the BLEND backdoor attack in a simulated federated-learning setup.

Usage:
    python main.py --config config.yaml
    python main.py --config config.yaml --set data.dirichlet_alpha=0.1
    python main.py --config config.yaml --set attack.feature_alignment=false
"""

import argparse
import copy
import json
import os
import random

import numpy as np
import torch
import yaml
from tqdm import tqdm

from attack import BlendAttack, check_alignment_layer
from client import Context, make_loader, train_benign
from data import build_datasets, client_subsets, count_label, partition_indices
from evaluation import evaluate
from model import build_model
from schedule import attack_window, build_participation_schedule, choose_malicious_clients
from server import fedavg
from tracking import Tracker


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def apply_override(config, override):
    """Apply one 'a.b.c=value' override. The key must already exist in the config."""
    dotted_key, separator, raw_value = override.partition("=")
    *parents, leaf = dotted_key.strip().split(".")
    node = config
    for key in parents:
        node = node.get(key) if isinstance(node, dict) else None
    if not separator or not isinstance(node, dict) or leaf not in node:
        raise SystemExit(f"--set {override}: expected key.path=value with a key from the config file")
    node[leaf] = yaml.safe_load(raw_value)  # infers int/float/bool/str


def parse_config():
    parser = argparse.ArgumentParser(description="BLEND federated-learning backdoor experiment")
    parser.add_argument("--config", required=True, help="Path to the YAML config file")
    parser.add_argument("--set", action="append", default=[], metavar="key.path=value",
                        help="Override a config value; can be repeated")
    args = parser.parse_args()
    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    for override in args.set:
        apply_override(config, override)
    return config


def setup_device(exp):
    device = exp.get("device", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but not available; falling back to CPU.")
        device = "cpu"
    # Faster GPU math at the cost of exact run-to-run reproducibility.
    if device.startswith("cuda") and bool(exp.get("cudnn_benchmark", True)):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_context(config, meta, device):
    model_cfg = config["model"]
    return Context(
        device=device,
        learning_rate=float(model_cfg["learning_rate"]),
        batch_size=int(model_cfg["batch_size"]),
        local_epochs=int(model_cfg["local_epochs"]),
        attacker_epochs=int(config.get("attack", {}).get("attacker_epochs", model_cfg["local_epochs"])),
        gamma=float(model_cfg.get("lr_gamma", 1.0)),
        momentum=float(model_cfg.get("momentum", 0.9)),
        weight_decay=float(model_cfg.get("weight_decay", 5e-4)),
        target_label=int(config["attacker"].get("target_label", 8)),
        input_size=meta["size"],
        image_channels=meta["channels"],
        num_workers=int(config["experiment"].get("num_workers", 0)),
    )


# ---------------------------------------------------------------------------
# Federated training
# ---------------------------------------------------------------------------

def run_round(global_model, chosen, active_malicious, attack, loaders, ctx, round_index):
    """Train the chosen clients and aggregate them into ``global_model``.

    Returns the AttackReport of the malicious client, or None if none took part.
    """
    updates, report = [], None
    progress = tqdm(chosen, desc=f"round {round_index}", unit="client", leave=False)
    for client_id in progress:
        malicious = client_id == active_malicious
        progress.set_postfix(client=client_id, role="malicious" if malicious else "benign")
        local_model = copy.deepcopy(global_model)
        if malicious:
            update, report = attack.train_local(local_model, loaders[client_id], round_index)
        else:
            update = train_benign(local_model, loaders[client_id], ctx, round_index)
        updates.append(update)
    global_model.load_state_dict(fedavg(updates))
    return report


def describe_report(report):
    if not report.trigger_optimized:
        return "trigger reused"
    if report.feature_alignment_active:
        return f"L_feat on, {report.target_samples_used} target samples"
    return "L_feat off"


def main():
    config = parse_config()
    exp, fl = config["experiment"], config["federated_learning"]
    data_cfg, model_cfg, attacker_cfg = config["data"], config["model"], config["attacker"]
    eval_cfg = config.get("evaluation", {})

    seed = int(exp["seed"])
    num_clients = int(fl["num_clients"])
    clients_per_round = int(fl["clients_per_round"])
    num_rounds = int(fl["num_rounds"])
    device = setup_device(exp)
    seed_everything(seed)

    # ---- data -------------------------------------------------------------
    train_dataset, test_dataset, meta = build_datasets(data_cfg["dataset"], exp["data_path"])
    iid = bool(data_cfg.get("iid", False))
    alpha = None if iid else float(data_cfg["dirichlet_alpha"])
    print(f"[data] dataset={data_cfg['dataset']} iid={iid} dirichlet_alpha={alpha}")
    index_lists = partition_indices(train_dataset, num_clients, iid, alpha, meta["num_classes"], seed)

    ctx = build_context(config, meta, device)
    if not 0 <= ctx.target_label < meta["num_classes"]:
        raise ValueError(f"target_label={ctx.target_label} must be in [0, {meta['num_classes'] - 1}].")
    client_loaders = [make_loader(s, ctx) for s in client_subsets(train_dataset, index_lists)]
    test_loader = make_loader(test_dataset, ctx, shuffle=False,
                              batch_size=int(eval_cfg.get("eval_batch_size", ctx.batch_size)))

    # ---- model + attack ---------------------------------------------------
    global_model = build_model(model_cfg["architecture"], meta["num_classes"], meta["channels"]).to(device)
    attack = BlendAttack(config, ctx)
    if attack.feature_alignment:
        check_alignment_layer(global_model, attack.alignment_layer)

    malicious_ids = choose_malicious_clients(
        num_clients, int(attacker_cfg.get("num_malicious_clients", 1)), clients_per_round, seed)
    benign_ids = [i for i in range(num_clients) if i not in malicious_ids]
    participation = build_participation_schedule(attacker_cfg, malicious_ids, num_rounds, seed)
    window = attack_window(participation)
    select_rng = random.Random(seed + 777)

    print(f"[run] rounds={num_rounds} clients_per_round={clients_per_round} "
          f"malicious_clients={malicious_ids} target_label={ctx.target_label}")
    print(f"[attack] feature alignment {'enabled' if attack.feature_alignment else 'disabled'}")
    for client_id in malicious_ids:
        indices = index_lists[client_id]
        n_target = count_label(train_dataset, indices, ctx.target_label)
        note = " -> L_feat cannot be used" if attack.feature_alignment and n_target == 0 else ""
        print(f"[attack] client {client_id}: {len(indices)} samples, "
              f"{n_target} of target class {ctx.target_label}{note}")
    print("[attack] no attack round scheduled" if window is None else
          f"[attack] first participation: round {window[0]}, last: round {window[1]} (PSNR tracked in between)")

    # ---- outputs ----------------------------------------------------------
    out_dir = os.path.join(exp.get("results_root", "results"), exp["name"])
    os.makedirs(out_dir, exist_ok=True)
    config_text = yaml.safe_dump(config, sort_keys=False)
    with open(os.path.join(out_dir, "config.yaml"), "w") as handle:
        handle.write(config_text)
    tracker = Tracker(out_dir, config_text, bool(exp.get("tensorboard", True)))
    # Read from the dataset, not the loader: iterating a loader would advance the
    # random state and make results depend on whether TensorBoard is on.
    sample_images = torch.stack([test_dataset[i][0] for i in range(8)]).to(device)

    # ---- federated rounds -------------------------------------------------
    eval_every = int(eval_cfg.get("evaluate_every", 1))
    history = []
    for round_index in range(num_rounds):
        active = participation[round_index]  # id of the attacking client, or None
        attacker_in = active is not None
        if attacker_in:
            chosen = select_rng.sample(benign_ids, clients_per_round - 1) + [active]
        else:
            chosen = select_rng.sample(benign_ids, clients_per_round)

        report = run_round(global_model, chosen, active, attack, client_loaders, ctx, round_index)
        history.append({"round": round_index, "attacker_participated": attacker_in,
                        "malicious_client": active, "selected_clients": chosen})
        if attacker_in:
            tracker.log_attack(round_index, report, attack, sample_images)

        # The first and last attack rounds are always evaluated, so that the PSNR
        # curve covers the whole window whatever evaluate_every is.
        in_window = window is not None and window[0] <= round_index <= window[1]
        if (round_index % eval_every == 0 or round_index == num_rounds - 1
                or (in_window and round_index in window)):
            result = evaluate(global_model, test_loader, attack, device, with_psnr=in_window)
            tracker.log_evaluation(round_index, result, attacker_in, report)
            psnr = "   -  " if result.psnr is None else f"{result.psnr:6.2f}"
            tag = f"{active} ({describe_report(report)})" if attacker_in else "-"
            print(f"round {round_index:4d} | ASR {result.asr:6.2f} | CDA {result.cda:6.2f} "
                  f"| PSNR {psnr} | attacker {tag}", flush=True)
    tracker.close()

    # ---- final artefacts --------------------------------------------------
    with open(os.path.join(out_dir, "participation_history.json"), "w") as handle:
        json.dump(history, handle, indent=2)
    torch.save(global_model.state_dict(), os.path.join(out_dir, "final_model.pt"))
    attack.save_state(out_dir)
    print(f"[done] results written to {out_dir}")


if __name__ == "__main__":
    main()
