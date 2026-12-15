from __future__ import annotations

import torch
import torch.nn.functional as F


def group_balanced_mean(values: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    """Average sample losses within perturbation, then weight groups equally."""
    unique_groups = torch.unique(group_ids)
    group_means = [values[group_ids == group].mean() for group in unique_groups]
    return torch.stack(group_means).mean()


def perturbation_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    group_ids: torch.Tensor,
    aux: dict,
    cosine_weight: float = 0.1,
    response_l1_weight: float = 1e-5,
    transition_weight: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    per_sample_mse = (prediction - target).pow(2).mean(dim=-1)
    mse = group_balanced_mean(per_sample_mse, group_ids)
    per_sample_cosine = 1.0 - F.cosine_similarity(prediction, target, dim=-1)
    cosine = group_balanced_mean(per_sample_cosine, group_ids)

    response_l1 = aux["response_l1"]
    transition_l2 = aux["transition_l2"]
    total = (
        mse
        + cosine_weight * cosine
        + response_l1_weight * response_l1
        + transition_weight * transition_l2
    )
    return total, {
        "loss": total.detach(),
        "mse": mse.detach(),
        "cosine": cosine.detach(),
        "response_l1": response_l1.detach(),
        "transition_l2": transition_l2.detach(),
    }
