"""Rollouts for the continuing four-region experiment."""

import numpy as np
import torch

from ..environments.four_region import TensorFourRegionDynamics
from .four_region_config import RBF_POLICY_KINDS


def sample_priorities(multipliers, fraction, generator):
    """For a fraction of draws, keep only one uniformly selected component."""
    if fraction == 0:
        return multipliers
    device = multipliers.device
    shape = multipliers.shape[:-1]
    width = multipliers.shape[-1]
    use_priority = torch.rand(shape, device=device, generator=generator) < fraction
    index = torch.randint(width, shape, device=device, generator=generator)
    keep = torch.arange(width, device=device) == index.unsqueeze(-1)
    return multipliers * (~use_priority.unsqueeze(-1) | keep)


class BatchedRollouts:
    def __init__(self, policy, config, seed):
        self.policy = policy
        self.config = config
        self.dynamics = TensorFourRegionDynamics(config.geometry, policy.device)
        self.generator = torch.Generator(device=policy.device).manual_seed(seed)
        self.objective = torch.zeros((config.horizon, config.batch_size), device=policy.device, dtype=policy.dtype)

    def _draw_inputs(self):
        policy, config = self.policy, self.config
        options = {"device": policy.device, "generator": self.generator}
        positions = torch.rand((config.batch_size, 2), dtype=torch.float64, **options) * config.geometry.size
        multipliers = torch.rand((config.batch_size, 4), dtype=policy.dtype, **options) * config.multiplier_upper
        multipliers = sample_priorities(multipliers, config.priority_sampling_fraction, self.generator)
        noise = torch.randn((config.horizon, config.batch_size, 2), dtype=policy.dtype, **options)
        return positions, multipliers, noise

    @torch.no_grad()
    def collect(self):
        policy = self.policy
        positions, multipliers, noise = self._draw_inputs()
        std = policy.log_std.exp()
        states, actions, proposals = [], [], []
        for step_noise in noise.unbind(0):
            action = policy(positions.to(policy.dtype), multipliers) + std * step_noise
            proposal = self.dynamics.propose(positions, action)
            states.append(positions)
            actions.append(action)
            proposals.append(proposal)
            positions = self.dynamics.project(proposal)
        if not torch.stack(proposals).isfinite().all().item():
            raise FloatingPointError("Nonfinite position proposal during training.")
        states = torch.stack(states)
        constraints = self.dynamics.occupancy(states).to(policy.dtype)
        return states.to(policy.dtype), torch.stack(actions), multipliers, self.objective, constraints


class SingleRbfCpuRollout(BatchedRollouts):
    """Avoid tensor dispatch inside a single sequential CPU rollout."""

    def __init__(self, policy, config, seed):
        if policy.device.type != "cpu" or config.batch_size != 1 or config.policy_kind not in RBF_POLICY_KINDS:
            raise ValueError("The NumPy collector requires an RBF policy, CPU and batch size 1.")
        super().__init__(policy, config, seed)
        mean = policy.mean_network
        self.centers = mean.centers.numpy()
        self.bandwidth = mean.bandwidth.item()
        # The optimizer updates this storage in place. Recombine the live weights each rollout.
        self.weights = mean.linear.weight.detach().numpy().reshape(policy.action_dim, -1, len(self.centers))
        self.std = policy.log_std.detach().exp().numpy()

    @torch.no_grad()
    def collect(self):
        initial, multipliers, noise = self._draw_inputs()
        geometry = self.config.geometry
        position = initial.numpy()[0]
        noise = noise.numpy()[:, 0] * self.std
        coefficients = self.policy.mean_network.conditioning(multipliers).numpy()[0]
        spatial_weights = np.einsum("ack,c->ka", self.weights, coefficients)

        states = np.empty((len(noise), 1, self.policy.observation_dim), dtype=np.float64)
        actions = np.empty(noise.shape, dtype=noise.dtype)
        proposals = np.empty_like(states[:, 0])
        for step, action_noise in enumerate(noise):
            states[step, 0] = position
            displacement = (position.astype(self.centers.dtype) - self.centers) / self.bandwidth
            kernels = np.exp(-0.5 * np.einsum("ki,ki->k", displacement, displacement))
            actions[step] = kernels @ spatial_weights + action_noise
            proposals[step] = position + geometry.time_step * actions[step].astype(np.float64)
            position = proposals[step].clip(0, geometry.size)
        if not np.isfinite(proposals).all():
            raise FloatingPointError("Nonfinite position proposal during training.")

        physical_states = torch.from_numpy(states)
        constraints = self.dynamics.occupancy(physical_states).to(self.policy.dtype)
        return (physical_states.to(self.policy.dtype), torch.from_numpy(actions[:, None]),
                multipliers, self.objective, constraints)
