"""Continuous four-region monitoring from ACRL, Section IV."""

from dataclasses import dataclass

import numpy as np
import torch

from ..data import StepResult


@dataclass(frozen=True)
class MonitoringGeometry:
    size: float = 10.0
    time_step: float = 0.05
    centers: tuple[tuple[float, float], ...] = ((2.5, 7.5), (7.5, 7.5), (2.5, 2.5), (7.5, 2.5))
    radius: float = 2.0

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in (self.size, self.time_step, self.radius)):
            raise ValueError("Domain size, time step and radius must be positive and finite.")
        centers = np.asarray(self.centers)
        if centers.shape != (4, 2) or not np.isfinite(centers).all():
            raise ValueError("Exactly four finite 2D centers are required.")
        if ((centers - self.radius < 0) | (centers + self.radius > self.size)).any():
            raise ValueError("Regions must fit inside the domain.")
        distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
        if (distances[np.triu_indices(4, 1)] <= 2 * self.radius).any():
            raise ValueError("Monitoring regions must be disjoint.")


class FourRegionEnvironment:
    """Unbounded velocity actions and position projection at the square boundary.

    Circle coordinates/radius are inferred from Fig. 5. Projection and uniform
    reset sampling are explicit implementation choices, unspecified in the paper.
    There are no walls between regions, termination conditions, or deadlines.
    """

    def __init__(self, geometry: MonitoringGeometry | None = None, seed: int = 0):
        self.geometry = geometry or MonitoringGeometry()
        self.rng = np.random.default_rng(seed)
        self._state: np.ndarray | None = None

    def _positions(self, positions):
        values = np.asarray(positions, dtype=np.float64)
        if values.ndim < 1 or values.shape[-1] != 2 or not np.isfinite(values).all():
            raise ValueError("Positions must be finite with final dimension 2.")
        if ((values < 0) | (values > self.geometry.size)).any():
            raise ValueError("Positions lie outside the domain.")
        return values

    def occupancy(self, positions):
        positions = self._positions(positions)
        distances = (positions[..., None, :] - np.asarray(self.geometry.centers)) ** 2
        return (distances.sum(axis=-1) <= self.geometry.radius ** 2).astype(np.float64)

    def transition(self, positions, actions):
        """Pure vectorized transition; occupancy is measured BEFORE moving."""
        positions = self._positions(positions)
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != positions.shape or not np.isfinite(actions).all():
            raise ValueError("Actions must be finite and match the positions' shape.")
        proposal = positions + self.geometry.time_step * actions
        if not np.isfinite(proposal).all():
            raise FloatingPointError("Position update overflowed.")
        next_positions = np.clip(proposal, 0, self.geometry.size)
        clipped = np.any(proposal != next_positions, axis=-1)
        return next_positions, self.occupancy(positions), clipped

    def reset(self, *, seed=None, position=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if position is None:
            position = self.rng.uniform(0, self.geometry.size, size=2)
        position = self._positions(position)
        if position.shape != (2,):
            raise ValueError("Reset requires one 2D position.")
        self._state = position.copy()
        return self._state.copy(), {}

    def step(self, action):
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        self._state, rewards, clipped = self.transition(self._state, action)
        return StepResult(self._state.copy(), 0.0, rewards, info={"boundary_clipped": bool(clipped)})


class TensorFourRegionDynamics:
    """Batched four-region dynamics for states and actions already on the device."""

    def __init__(self, geometry: MonitoringGeometry, device: torch.device):
        self.geometry = geometry
        self.centers = torch.tensor(geometry.centers, dtype=torch.float64, device=device)

    def occupancy(self, positions):
        squared_distances = (positions[..., None, :] - self.centers).square().sum(dim=-1)
        return squared_distances <= self.geometry.radius ** 2

    def propose(self, positions, actions):
        # Match the reference environment's float64 physical dynamics.
        return positions + self.geometry.time_step * actions.to(positions.dtype)

    def project(self, positions):
        return positions.clamp(0, self.geometry.size)
