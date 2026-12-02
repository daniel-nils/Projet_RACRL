"""Online execution with fixed policy parameters and evolving dual state."""

from typing import Sequence

import numpy as np
import torch

from .dual import DualController
from .policies import MultiplierPolicy


class ACRLController:
    """Call act(state), env.step(action), then observe(result.constraint_rewards).

    No optimizer is involved. Dual state survives environment resets unless reset()
    is explicitly requested; experiments must choose their reset semantics.
    """

    def __init__(self, policy: MultiplierPolicy, dual: DualController):
        if policy.num_constraints != dual.targets.size:
            raise ValueError("Policy and dual controller constraint dimensions differ.")
        self.policy = policy
        self.dual = dual

    @torch.no_grad()
    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        state = torch.as_tensor(observation, device=self.policy.device, dtype=self.policy.dtype)
        if state.shape != (self.policy.observation_dim,) or not torch.isfinite(state).all():
            raise ValueError("Invalid observation.")
        multipliers = torch.as_tensor(self.dual.multipliers, device=self.policy.device, dtype=self.policy.dtype)
        action = (self.policy.deterministic_action(state, multipliers) if deterministic
                  else self.policy.distribution(state, multipliers).sample())
        return action.cpu().numpy().copy()

    def observe(self, constraint_rewards: Sequence[float]) -> bool:
        return self.dual.observe(constraint_rewards)

    def reset(self, multipliers: Sequence[float] | None = None) -> None:
        self.dual.reset(multipliers)
