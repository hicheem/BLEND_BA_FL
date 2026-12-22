# BLEND: Backdoor Learning via Ambiguity-DrivEN Triggers with Durable Persistence in Federated Learning

Research code for BLEND, a backdoor attack on federated learning (FL). A malicious
client learns a trigger pattern and a soft mask against the current global model, then
trains its local model on both the clean task and the backdoor task.

![BLEND pipeline](assets/blend_figure.png)

> **Responsible use.** This code is released for research on the security of federated
> learning. It runs only a local simulation on public datasets. Do not use it against
> systems you do not own or have permission to test.

## Method

In every round where the malicious client is selected, it does the following:

1. **Receive and freeze.** It receives the global model from the server and freezes a copy of it.
2. **Optimise the trigger.** Against the frozen copy, it optimises a pattern $p$ and a mask
   $m = \sigma(\hat m) \in (0,1)$. Both persist across rounds and are refined each time.
3. **Generate poisoned data.** Clean images are blended with the trigger:

$$\tilde{x} = (1 - \alpha\, m) \odot x + \alpha\, m \odot p$$

4. **Train locally.** Starting from the global model, it trains on batches that mix clean
   samples (true labels) with poisoned samples (target label $y_t$).
5. **Send the update.** The server averages it with the benign updates (uniform FedAvg).

### Trigger objective

$$
\min_{p,\,\hat m}\;
\lambda_{cls}\,\mathcal{L}_{cls}
+ \lambda_{feat}\,\mathcal{L}_{feat}
+ \beta_p \lVert p \rVert_1 + \beta_{s}\, TV(p)
+ \gamma_m\, MSE(m, m_{patch}) + \gamma_{s}\, TV(m)
$$

| Term | Role | Config key (`attack.`) |
|---|---|---|
| $\mathcal{L}_{cls}$ | Cross-entropy of $f(\tilde x)$ towards the target class | `lambda_lcls` |
| $\mathcal{L}_{feat}$ | Mean squared distance between the features of $\tilde x$ and the target-class centroid | `feature_alignment`, `lambda_lfeat`, `alignment_layer` |
| $\lVert p \rVert_1$, $TV(p)$ | Keep the pattern small and smooth | `beta_p`, `beta_smooth` |
| $MSE(m, m_{patch})$, $TV(m)$ | Pull the mask towards a 4x4 bottom-right patch and keep it smooth | `gamma_m`, `gamma_smooth` |

### Feature alignment and target-class samples

$\mathcal{L}_{feat}$ uses **real target-class samples from the malicious client's own data**.
Their features under the frozen model are reduced to a centroid (element-wise median).

- Turn the term off with `--set attack.feature_alignment=false`.
- If the client has no target-class sample, the term is turned off automatically.
- The number of samples used is printed for each attack round, written to `metrics.csv`
  and logged to TensorBoard.

## Installation

The code was tested with Python 3.11 on Linux with an NVIDIA GPU. The pinned NumPy version
needs Python 3.11 or later. It also runs on CPU, but ResNet-18 is then very slow.

```bash
cd BLEND
conda create -n blend python=3.11 -y
conda activate blend
pip install -r requirements.txt
```

If you need another CUDA version, install the matching `torch` build from
[pytorch.org](https://pytorch.org/get-started/locally/) first.
CIFAR-10 and MNIST are downloaded to `.data/` on the first run.

## Usage

Run all commands from this folder.

```bash
# CIFAR-10, ResNet-18
python main.py --config config.yaml

# MNIST, small CNN
python main.py --config config_mnist.yaml

# Without the feature-alignment loss
python main.py --config config.yaml \
    --set attack.feature_alignment=false --set experiment.name=blend_no_lfeat

# No attack (clean baseline)
python main.py --config config.yaml \
    --set attacker.enabled=false --set experiment.name=clean

# Short run to check the installation
python main.py --config config.yaml --set federated_learning.num_rounds=5 \
    --set attacker.participation_probability=0.5 --set experiment.name=quick_check
```

`--set section.key=value` overrides any key of the config file and can be repeated.
Give each experiment its own `experiment.name`: running the same name again overwrites its
results (except the TensorBoard logs, which get a new folder for each run).

Example output:

```text
[attack] feature alignment enabled
[attack] client 56: 289 samples, 74 of target class 8
[attack] first participation: round 1, last: round 4 (PSNR tracked in between)
round    0 | ASR   0.00 | CDA  13.74 | PSNR    -   | attacker -
round    1 | ASR  21.56 | CDA  12.03 | PSNR  13.81 | attacker 56 (L_feat on, 74 target samples)
```

### Main parameters

All parameters are described in [config.yaml](config.yaml). The ones you are most likely to change:

| Key | Default | Meaning |
|---|---|---|
| `federated_learning.num_rounds` | 1000 | FL rounds |
| `federated_learning.num_clients` / `clients_per_round` | 100 / 10 | Clients in total / per round |
| `data.dirichlet_alpha` | 0.5 | Heterogeneity; smaller is more non-IID |
| `attacker.num_malicious_clients` | 1 | Malicious clients (at most one acts per round) |
| `attacker.target_label` | 8 | Backdoor target class |
| `attacker.participation_probability` | 0.2 | Chance that the attacker takes part in a round |
| `attacker.start_round` / `end_round` | 0 / 500 | Attack window |
| `attack.feature_alignment` | true | Use $\mathcal{L}_{feat}$ |
| `attack.alignment_layer` | intermediate | `early`, `intermediate`, `pre_classifier`, or a module name such as `layer4.1.conv2` |
| `attack.mask_alpha` | 0.7 | Blending strength $\alpha$ |
| `attack.trigger_optimize_steps` | 20 | Passes over the local data per trigger optimisation |
| `attack.trigger_reoptimize_each` | 1 | Re-optimise every N attack rounds (0: only the first time) |

## Metrics

The global model is evaluated on the test set after each round, including after the attacker
has stopped, so that backdoor durability can be measured.

- **CDA** (main task): accuracy on clean test images.
- **ASR** (backdoor task): share of triggered test images, target class excluded, that are
  classified as the target. Before the first attack round the trigger is still random, so
  these values are only a reference.
- **PSNR** (stealth): mean PSNR in dB between the same clean test images and their triggered
  versions. Pixels are in [0, 1]; higher means less visible. It is reported **from the first
  to the last round in which the attacker participates**, because the trigger no longer
  changes after that.

### TensorBoard

```bash
tensorboard --logdir results
```

| Tag | Content |
|---|---|
| `performance/main_task_accuracy` | CDA (%) |
| `performance/attack_success_rate` | ASR (%) |
| `stealth/psnr_db` | PSNR (dB), first to last attack round |
| `attack/participated` | 1 if the attacker took part in the round |
| `attack/feature_alignment_active` | 1 if $\mathcal{L}_{feat}$ was used (attack rounds) |
| `attack/target_samples_used` | Real target-class samples used by $\mathcal{L}_{feat}$ (attack rounds) |
| `trigger_loss/*` | Weighted loss terms, averaged over the last optimisation pass |
| `trigger/*` | Images: pattern, mask, and clean images followed by their poisoned versions |

### Output files

Each run writes to `results/<experiment.name>/`:

| File | Content |
|---|---|
| `metrics.csv` | ASR, CDA, PSNR, participation, and target samples used, per evaluated round |
| `tensorboard/<date-time>/` | TensorBoard logs |
| `config.yaml` | Config of the run, overrides included |
| `participation_history.json` | Clients selected in each round |
| `blend_trigger.pt`, `blend_mask.pt` | Final trigger pattern and mask |
| `final_model.pt` | Final global model weights |

## Code structure

```text
main.py         experiment setup and FL loop
attack.py       BLEND: trigger/mask optimisation and malicious local training
client.py       benign local training, optimiser and data loaders
server.py       uniform FedAvg
schedule.py     malicious clients and attack rounds
evaluation.py   CDA, ASR and PSNR
tracking.py     metrics.csv and TensorBoard
data.py         datasets and IID / Dirichlet partitioning
model.py        ResNet-18 (GroupNorm) and a small CNN
tests/          fast CPU tests
```

Run the tests with `pip install pytest && python -m pytest tests`.

## Reproducibility

Client sampling, data partitioning, attack rounds and initialisation are controlled by
`experiment.seed`. GPU kernels are not fully deterministic, so two runs with the same seed can
differ slightly. `--set experiment.cudnn_benchmark=false` reduces this at some cost in speed.

## Citation

<!-- TODO before release: authors, venue, year and link of the accepted paper -->
```bibtex
@article{blend,
  title  = {BLEND: Backdoor Learning via Ambiguity-DrivEN Triggers with Durable Persistence in Federated Learning},
  author = {TODO},
  year   = {TODO}
}
```

## Acknowledgement

This is a compact version of our original research code, which was built on
[Backdoors101](https://github.com/ebagdasa/backdoors101).
