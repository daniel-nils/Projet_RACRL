"""Fixed-multiplier sampling for ACRL training."""

from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from .data import Environment, Trajectory
from .policies import MultiplierPolicy


class UniformMultiplierSampler:
    """Sample a finite training box; the paper does not prescribe its bounds.

    Execution multipliers are not clipped to this box. Monitor coverage separately.
    """

    def __init__(self, lower: Sequence[float], upper: Sequence[float], seed: int = 0):
        self.lower = torch.as_tensor(lower, dtype=torch.float32).clone()
        self.upper = torch.as_tensor(upper, dtype=torch.float32).clone()
        if self.lower.ndim != 1 or not self.lower.numel() or self.lower.shape != self.upper.shape:
            raise ValueError("Bounds must be nonempty vectors of equal shape.")
        if (not torch.isfinite(self.lower).all() or not torch.isfinite(self.upper).all()
                or (self.lower < 0).any() or (self.upper <= self.lower).any()):
            raise ValueError("Bounds must satisfy 0 <= lower < upper and be finite.")
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(self) -> Tensor:
        return self.lower + (self.upper - self.lower) * torch.rand(
            self.lower.shape, generator=self.generator)


@torch.no_grad()
def collect_trajectory(env: Environment, policy: MultiplierPolicy, initial_observation: np.ndarray,
                       multipliers: Tensor, horizon: int) -> Trajectory:
    """Collect without resetting the environment or updating multipliers.

    Call env.reset() beforehand, or provide its actual current observation. Initial
    states and multiplier sampling distributions are experiment-level decisions.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon must be a positive integer.")
    weights = torch.as_tensor(multipliers, device=policy.device, dtype=policy.dtype).detach().clone()
    if weights.shape != (policy.num_constraints,) or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid multiplier vector.")

    def observation_tensor(value: np.ndarray) -> Tensor:
        tensor = torch.as_tensor(value, device=policy.device, dtype=policy.dtype).clone()
        if tensor.shape != (policy.observation_dim,) or not torch.isfinite(tensor).all():
            raise ValueError("Invalid environment observation.")
        return tensor

    observations = [observation_tensor(initial_observation)]
    actions, objective, constraints, terminated, truncated = [], [], [], [], []
    for _ in range(horizon):
        action = policy.distribution(observations[-1], weights).sample()
        result = env.step(action.cpu().numpy().copy())
        actions.append(action.detach().clone())
        objective.append(result.objective_reward)
        constraints.append(np.asarray(result.constraint_rewards).copy())
        terminated.append(result.terminated)
        truncated.append(result.truncated)
        observations.append(observation_tensor(result.observation))
        if result.terminated or result.truncated:
            break
    return Trajectory(
        observations=torch.stack(observations), actions=torch.stack(actions),
        objective_rewards=torch.as_tensor(objective, device=policy.device, dtype=policy.dtype),
        constraint_rewards=torch.as_tensor(np.asarray(constraints), device=policy.device, dtype=policy.dtype),
        terminated=torch.as_tensor(terminated, device=policy.device, dtype=torch.bool),
        truncated=torch.as_tensor(truncated, device=policy.device, dtype=torch.bool),
        multipliers=weights,
    )
