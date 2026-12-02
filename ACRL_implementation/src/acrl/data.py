"""Environment and trajectory contracts independent of Gym and TensorFlow."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor


@dataclass(frozen=True)
class StepResult:
    observation: NDArray[np.floating]
    objective_reward: float
    constraint_rewards: NDArray[np.floating]
    terminated: bool = False
    truncated: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)


class Environment(Protocol):
    """Rewards describe the transition just taken; room rewards should use the pre-action state."""

    def reset(self, *, seed: int | None = None) -> tuple[NDArray[np.floating], Mapping[str, Any]]: ...

    def step(self, action: NDArray[np.floating]) -> StepResult: ...


@dataclass(frozen=True)
class Trajectory:
    """One ordered rollout with fixed multipliers and uncombined reward signals.

    observations includes the final successor state. A rollout length limit is not
    an environment termination. Future critics can reuse these raw transitions.
    """

    observations: Tensor
    actions: Tensor
    objective_rewards: Tensor
    constraint_rewards: Tensor
    terminated: Tensor
    truncated: Tensor
    multipliers: Tensor

    def __post_init__(self) -> None:
        length = self.objective_rewards.numel()
        if length < 1 or self.objective_rewards.shape != (length,):
            raise ValueError("A trajectory must contain a nonempty reward vector.")
        if self.observations.ndim != 2 or self.observations.shape[0] != length + 1:
            raise ValueError("Observations must have shape (length + 1, observation_dim).")
        if self.actions.ndim < 1 or self.actions.shape[0] != length:
            raise ValueError("Actions must have one entry per transition.")
        if self.multipliers.ndim != 1 or self.multipliers.numel() == 0:
            raise ValueError("Multipliers must be a nonempty vector.")
        if self.constraint_rewards.shape != (length, self.multipliers.numel()):
            raise ValueError("Constraint rewards must have shape (length, num_constraints).")
        for flags in (self.terminated, self.truncated):
            if flags.shape != (length,) or flags.dtype != torch.bool:
                raise ValueError("Termination and truncation must be boolean vectors.")
            if flags[:-1].any():
                raise ValueError("A trajectory cannot cross an episode boundary.")
        tensors = (self.observations, self.actions, self.objective_rewards,
                   self.constraint_rewards, self.terminated, self.truncated, self.multipliers)
        if len({value.device for value in tensors}) != 1:
            raise ValueError("All trajectory tensors must share a device.")
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("Trajectory values must be finite.")
        if (self.multipliers < 0).any():
            raise ValueError("Multipliers must be nonnegative.")

    def __len__(self) -> int:
        return self.objective_rewards.numel()

    @property
    def states(self) -> Tensor:
        return self.observations[:-1]

    @property
    def next_states(self) -> Tensor:
        return self.observations[1:]
