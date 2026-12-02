"""Projected dual dynamics used during execution, not policy training."""

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray


class DualController:
    def __init__(self, targets: Sequence[float], learning_rate: float = 0.01,
                 epoch_length: int = 1, initial_multipliers: Sequence[float] | None = None):
        self._targets = np.asarray(targets, dtype=np.float64).copy()
        if self._targets.ndim != 1 or not self._targets.size or not np.isfinite(self._targets).all():
            raise ValueError("Targets must be a nonempty finite vector.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        if isinstance(epoch_length, bool) or not isinstance(epoch_length, int) or epoch_length < 1:
            raise ValueError("Epoch length must be a positive integer.")
        self.learning_rate = float(learning_rate)
        self.epoch_length = epoch_length
        self.reset(initial_multipliers)

    def _vector(self, values: Sequence[float], name: str) -> NDArray[np.float64]:
        vector = np.asarray(values, dtype=np.float64).copy()
        if vector.shape != self._targets.shape or not np.isfinite(vector).all():
            raise ValueError(f"{name} must be finite and match targets.")
        return vector

    @property
    def targets(self) -> NDArray[np.float64]:
        return self._targets.copy()

    @property
    def multipliers(self) -> NDArray[np.float64]:
        return self._multipliers.copy()

    @property
    def pending_steps(self) -> int:
        return self._steps

    def reset(self, multipliers: Sequence[float] | None = None) -> None:
        initial = np.zeros_like(self._targets) if multipliers is None else self._vector(multipliers, "Multipliers")
        if (initial < 0).any():
            raise ValueError("Multipliers must be nonnegative.")
        self._multipliers = initial
        self._reward_sum = np.zeros_like(self._targets)
        self._steps = 0

    def observe(self, constraint_rewards: Sequence[float]) -> bool:
        """Accumulate one transition; return whether a complete epoch triggered an update."""
        rewards = self._vector(constraint_rewards, "Constraint rewards")
        reward_sum = self._reward_sum + rewards
        if not np.isfinite(reward_sum).all():
            raise FloatingPointError("Dual reward accumulation overflowed.")
        steps = self._steps + 1
        if steps < self.epoch_length:
            self._reward_sum = reward_sum
            self._steps = steps
            return False
        candidate = np.maximum(0.0, self._multipliers + self.learning_rate *
                               (self._targets - reward_sum / self.epoch_length))
        if not np.isfinite(candidate).all():
            raise FloatingPointError("Dual multipliers overflowed.")
        self._multipliers = candidate
        self._reward_sum.fill(0.0)
        self._steps = 0
        return True

    def state_dict(self) -> dict[str, Any]:
        return {"targets": self.targets.tolist(), "learning_rate": self.learning_rate,
                "epoch_length": self.epoch_length, "multipliers": self.multipliers.tolist(),
                "reward_sum": self._reward_sum.tolist(), "pending_steps": self._steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (not np.array_equal(state["targets"], self._targets)
                or state["learning_rate"] != self.learning_rate
                or state["epoch_length"] != self.epoch_length):
            raise ValueError("Saved dual configuration does not match this controller.")
        multipliers = self._vector(state["multipliers"], "Multipliers")
        reward_sum = self._vector(state["reward_sum"], "Reward sum")
        steps = state["pending_steps"]
        if isinstance(steps, bool) or not isinstance(steps, int) or not 0 <= steps < self.epoch_length:
            raise ValueError("Invalid pending epoch length.")
        if (multipliers < 0).any() or (steps == 0 and np.any(reward_sum != 0)):
            raise ValueError("Invalid saved dual state.")
        self._multipliers, self._reward_sum, self._steps = multipliers, reward_sum, steps
