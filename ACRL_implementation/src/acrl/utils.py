"""Tensor operations shared by training and future actor-critic implementations."""

import random

import numpy as np
import torch
from torch import Tensor


def seed_everything(seed: int) -> None:
    """Seed global generators; environments and independent generators need their own seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augmented_observation(observations: Tensor, multipliers: Tensor) -> Tensor:
    """Append multipliers, broadcasting a single vector across observation batches."""
    if observations.ndim < 1 or multipliers.ndim < 1:
        raise ValueError("Observations and multipliers must have a feature dimension.")
    multipliers = multipliers.to(device=observations.device, dtype=observations.dtype)
    multipliers = torch.broadcast_to(multipliers, (*observations.shape[:-1], multipliers.shape[-1]))
    return torch.cat((observations, multipliers), dim=-1)


def lagrangian_rewards(objective: Tensor, constraints: Tensor, multipliers: Tensor, targets: Tensor) -> Tensor:
    """Constraints are reward lower bounds: r_0 + lambda . (r_constraints - targets)."""
    if constraints.ndim < 1 or constraints.shape[:-1] != objective.shape:
        raise ValueError("Constraint rewards must have shape (*objective.shape, num_constraints).")
    if targets.shape != constraints.shape[-1:]:
        raise ValueError("Targets must contain one value per constraint.")
    if multipliers.shape not in (targets.shape, constraints.shape):
        raise ValueError("Multipliers must be a vector or match constraint rewards.")
    return objective + ((constraints - targets) * multipliers).sum(dim=-1)


def discounted_returns(rewards: Tensor, terminated: Tensor, discount: float = 1.0,
                       bootstrap_value: float | Tensor = 0.0) -> Tensor:
    """Reward-to-go for an ordered trajectory. Truncations do not imply zero continuation.

    A zero bootstrap gives a finite-rollout estimate, including for continuing tasks.
    A future value critic can supply continuation at a rollout or time-limit boundary.
    """
    if rewards.ndim != 1 or terminated.shape != rewards.shape or terminated.dtype != torch.bool:
        raise ValueError("Expected reward and boolean termination vectors of equal length.")
    if not 0.0 <= discount <= 1.0:
        raise ValueError("Discount must lie in [0, 1].")
    continuation = torch.as_tensor(bootstrap_value, device=rewards.device, dtype=rewards.dtype)
    if continuation.ndim != 0:
        raise ValueError("Bootstrap value must be scalar.")
    values = torch.empty_like(rewards)
    for index in reversed(range(len(rewards))):
        continuation = rewards[index] + discount * continuation * (~terminated[index])
        values[index] = continuation
    return values
