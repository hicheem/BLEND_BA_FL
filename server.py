"""Server-side aggregation: uniform FedAvg.

Each participating client contributes equally (weight 1/N), independent of its
local dataset size. This is a plain average of the client model state-dicts.
"""

import copy
import torch


def fedavg(state_dicts):
    """Uniformly average a list of model state-dicts (equal 1/N weighting)."""
    if not state_dicts:
        raise ValueError("fedavg received no client updates.")
    averaged = copy.deepcopy(state_dicts[0])
    for key in averaged:
        first = state_dicts[0][key]
        if torch.is_floating_point(first):
            stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
            averaged[key] = stacked.mean(dim=0).to(first.dtype)
        else:
            # Integer buffers (if any) are not averaged; GroupNorm keeps none.
            averaged[key] = first.clone()
    return averaged
