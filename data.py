"""Dataset loading and client partitioning (IID and Dirichlet non-IID).

Non-IID splits are controlled directly by ``data.dirichlet_alpha`` in the
config: a smaller alpha gives a more heterogeneous (more non-IID) split, a
larger alpha approaches the IID case.
"""

import random

import numpy as np
import torchvision
from torch.utils.data import Subset
from torchvision import transforms

# Images stay in ToTensor's [0, 1] range (no mean/std normalisation). The trigger
# is clamped to the same range, and PSNR is computed with a peak value of 1.
DATASETS = {
    "cifar10": dict(
        cls=torchvision.datasets.CIFAR10, channels=3, size=32, num_classes=10,
    ),
    "mnist": dict(
        cls=torchvision.datasets.MNIST, channels=1, size=28, num_classes=10,
    ),
}


def dataset_meta(name: str) -> dict:
    key = name.lower()
    if key not in DATASETS:
        raise ValueError(f"Unsupported dataset '{name}'. Available: {list(DATASETS)}")
    return DATASETS[key]


def build_datasets(name: str, data_path: str):
    """Return (train_dataset, test_dataset, meta)."""
    meta = dataset_meta(name)

    if name.lower() == "cifar10":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
    else:
        train_tf = transforms.ToTensor()
    test_tf = transforms.ToTensor()

    cls = meta["cls"]
    train = cls(root=data_path, train=True, download=True, transform=train_tf)
    test = cls(root=data_path, train=False, download=True, transform=test_tf)
    return train, test, meta


def _labels(dataset) -> np.ndarray:
    """Fast label access without decoding images."""
    targets = getattr(dataset, "targets", None)
    if targets is None:
        return np.array([int(y) for _, y in dataset])
    return np.array([int(t) for t in targets])


def count_label(dataset, indices, label) -> int:
    """Number of samples among ``indices`` that belong to class ``label``."""
    return int((_labels(dataset)[indices] == label).sum())


def partition_indices(train_dataset, num_clients, iid, alpha, num_classes, seed):
    """Split sample indices across clients.

    IID: a near-uniform random split. Non-IID: a per-class Dirichlet split.
    """
    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    labels = _labels(train_dataset)

    if iid:
        idx = list(range(len(labels)))
        py_rng.shuffle(idx)
        return [idx[i::num_clients] for i in range(num_clients)]

    class_indices = {c: list(np.where(labels == c)[0]) for c in range(num_classes)}
    per_client = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        py_rng.shuffle(class_indices[c])
        pool = class_indices[c]
        class_size = len(pool)
        proportions = class_size * np_rng.dirichlet([alpha] * num_clients)
        start = 0
        for client_id in range(num_clients):
            take = int(round(proportions[client_id]))
            take = min(take, len(pool) - start)
            per_client[client_id].extend(pool[start:start + take])
            start += take
    empty = [i for i, indices in enumerate(per_client) if not indices]
    if empty:
        raise ValueError(f"Clients {empty} received no data; increase data.dirichlet_alpha, "
                         f"reduce the number of clients or change the seed.")
    return per_client


def client_subsets(train_dataset, index_lists):
    return [Subset(train_dataset, idx) for idx in index_lists]
