"""Finite-rollout policy-gradient optimizer for the fixed-multiplier subproblem."""

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from .data import Trajectory
from .policies import MultiplierPolicy
from .utils import discounted_returns, lagrangian_rewards


@dataclass(frozen=True)
class ReinforceConfig:
    discount: float = 1.0
    entropy_weight: float = 0.0
    max_grad_norm: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.discount <= 1:
            raise ValueError("Discount must lie in [0, 1].")
        if not math.isfinite(self.entropy_weight) or self.entropy_weight < 0:
            raise ValueError("Entropy weight must be finite and nonnegative.")
        if self.max_grad_norm is not None and (not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise ValueError("Gradient norm bound must be finite and positive.")


class ReinforceTrainer:
    """On-policy REINFORCE; each trajectory must come from the current policy.

    discount=1 and entropy_weight=0 avoid introducing discounting or an entropy
    objective. Finite rollouts still approximate the paper's long-run objective.
    This class never updates the execution-time dual controller.
    """

    def __init__(self, policy: MultiplierPolicy, optimizer: torch.optim.Optimizer,
                 targets: Sequence[float], config: ReinforceConfig | None = None):
        self.policy = policy
        self.optimizer = optimizer
        self.config = config if config is not None else ReinforceConfig()
        self.targets = torch.as_tensor(targets, device=policy.device, dtype=policy.dtype).clone()
        if self.targets.shape != (policy.num_constraints,) or not torch.isfinite(self.targets).all():
            raise ValueError("Targets must be finite and match the policy constraints.")
        expected = {id(parameter) for parameter in policy.parameters() if parameter.requires_grad}
        actual = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        if actual != expected:
            raise ValueError("Optimizer must own exactly the trainable policy parameters.")
        self.updates = 0

    def update(self, trajectory: Trajectory, *, log_metrics: bool = True) -> dict[str, float]:
        if trajectory.observations.device != self.policy.device:
            raise ValueError("Trajectory and policy must share a device.")
        targets = self.targets.to(device=self.policy.device, dtype=self.policy.dtype)
        rewards = lagrangian_rewards(trajectory.objective_rewards, trajectory.constraint_rewards,
                                     trajectory.multipliers, targets).detach()
        returns = discounted_returns(rewards, trajectory.terminated, self.config.discount).detach()
        # The outer discount is required for the finite-horizon discounted objective.
        time_weights = self.config.discount ** torch.arange(len(trajectory), device=rewards.device,
                                                            dtype=rewards.dtype)
        return self._update(trajectory.states, trajectory.actions, trajectory.multipliers,
                            trajectory.objective_rewards, trajectory.constraint_rewards, rewards, returns,
                            time_weights=time_weights, log_metrics=log_metrics)

    def update_batch(self, states: torch.Tensor, actions: torch.Tensor, multipliers: torch.Tensor,
                     objective: torch.Tensor, constraints: torch.Tensor, *, log_metrics: bool = True,
                     persistence_baseline: bool = False) -> dict[str, float]:
        """Update on equal-length, undiscounted rollouts of a continuing task.

        Leading axes are (time, batch), except for multipliers which are fixed
        over time and have shape (batch, num_constraints). The persistence
        baseline requires rewards that depend only on the pre-action state.
        """
        if self.config.discount != 1.0:
            raise ValueError("This batch update requires undiscounted rollouts.")
        batch_shape = states.shape[:2]
        if (states.ndim != 3 or not all(batch_shape) or actions.ndim != 3 or actions.shape[:2] != batch_shape
                or objective.shape != batch_shape or constraints.shape != (*batch_shape, self.policy.num_constraints)
                or multipliers.shape != (batch_shape[1], self.policy.num_constraints)):
            raise ValueError("Invalid shapes for a batch of rollouts.")
        targets = self.targets.to(device=self.policy.device, dtype=self.policy.dtype)
        rewards = lagrangian_rewards(objective, constraints, multipliers.expand_as(constraints), targets).detach()
        returns = rewards.flip(0).cumsum(0).flip(0)
        if persistence_baseline:
            remaining = torch.arange(batch_shape[0], 0, -1, device=rewards.device, dtype=rewards.dtype)
            # Freezing the current occupancy makes this term independent of the sampled action.
            returns.sub_(remaining[:, None] * rewards)
        return self._update(states, actions, multipliers, objective, constraints, rewards, returns,
                            log_metrics=log_metrics)

    def _update(self, states, actions, multipliers, objective, constraints, rewards, returns, *,
                log_metrics, time_weights=None):
        distribution = self.policy.distribution(states.detach(), multipliers.detach())
        log_probs = distribution.log_prob(actions.detach())
        if log_probs.shape != rewards.shape:
            raise ValueError("Policy must return one log probability per transition.")
        if time_weights is not None:
            log_probs = time_weights * log_probs
        policy_loss = -(log_probs * returns).mean()
        entropy = distribution.entropy().mean() if log_metrics or self.config.entropy_weight else None
        loss = policy_loss - self.config.entropy_weight * entropy if self.config.entropy_weight else policy_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        limit = self.config.max_grad_norm if self.config.max_grad_norm is not None else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), limit)
        if not (loss.detach().isfinite() & grad_norm.isfinite()).item():
            raise FloatingPointError("Policy loss or gradient norm is not finite.")
        self.optimizer.step()
        self.updates += 1
        if not log_metrics:
            return {}

        with torch.no_grad():
            means = constraints.mean(dim=tuple(range(rewards.ndim)))
            scalars = torch.stack((loss, policy_loss, entropy, grad_norm, rewards.mean(), objective.mean()))
            values = torch.cat((scalars, torch.stack((means, self.targets.to(means) - means), dim=1).flatten())).tolist()
        names = ("loss", "policy_loss", "entropy", "gradient_norm", "mean_lagrangian_reward", "mean_objective_reward")
        metrics = dict(zip(names, values[:len(names)]))
        metrics.update(trajectory_length=float(rewards.shape[0]), updates=float(self.updates))
        for index, (reward, deficit) in enumerate(zip(values[len(names)::2], values[len(names) + 1::2])):
            metrics[f"constraint_reward/{index}"] = reward
            metrics[f"constraint_deficit/{index}"] = deficit
        return metrics
