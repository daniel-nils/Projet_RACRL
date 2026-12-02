"""Policies conditioned on physical observations and ACRL multipliers."""

from abc import ABC, abstractmethod
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Distribution, Independent, Normal

from .utils import augmented_observation


class MultiplierPolicy(nn.Module, ABC):
    observation_dim: int
    num_constraints: int

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @abstractmethod
    def distribution(self, observations: Tensor, multipliers: Tensor) -> Distribution:
        """Return a distribution with one scalar log probability per observation."""
        raise NotImplementedError

    @abstractmethod
    def deterministic_action(self, observations: Tensor, multipliers: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, observations: Tensor, multipliers: Tensor) -> Tensor:
        return self.deterministic_action(observations, multipliers)


def make_mlp(input_dim: int, output_dim: int, hidden_sizes: Sequence[int] = (64, 64)) -> nn.Sequential:
    widths = (input_dim, *hidden_sizes, output_dim)
    if any(isinstance(width, bool) or not isinstance(width, int) or width <= 0 for width in widths):
        raise ValueError("Network dimensions must be positive integers.")
    layers: list[nn.Module] = []
    for index, (source, target) in enumerate(zip(widths[:-1], widths[1:])):
        layers.append(nn.Linear(source, target))
        if index < len(widths) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class GaussianRBF(nn.Module):
    """Weighted Gaussian kernels with explicit centers and scalar or per-axis bandwidth.

    Centers cover the full input, including multipliers when used as a policy mean.
    No automatic Cartesian grid is constructed: its size grows exponentially.
    """

    def __init__(self, centers: Tensor, output_dim: int, bandwidth: float | Tensor = 1.0):
        super().__init__()
        centers = torch.as_tensor(centers, dtype=torch.float32).detach().clone()
        bandwidth = torch.as_tensor(bandwidth, dtype=centers.dtype, device=centers.device).detach().clone()
        if centers.ndim != 2 or min(centers.shape) < 1 or not torch.isfinite(centers).all():
            raise ValueError("Centers must be a finite nonempty matrix.")
        if bandwidth.shape not in (torch.Size([]), centers.shape[1:]):
            raise ValueError("Bandwidth must be scalar or contain one value per input dimension.")
        if not torch.isfinite(bandwidth).all() or (bandwidth <= 0).any():
            raise ValueError("Bandwidth must be finite and positive.")
        if not isinstance(output_dim, int) or isinstance(output_dim, bool) or output_dim < 1:
            raise ValueError("Output dimension must be a positive integer.")
        self.register_buffer("centers", centers)
        self.register_buffer("bandwidth", bandwidth)
        self.linear = nn.Linear(centers.shape[0], output_dim, bias=False,
                                device=centers.device, dtype=centers.dtype)

    def features(self, inputs: Tensor) -> Tensor:
        displacement = (inputs.unsqueeze(-2) - self.centers) / self.bandwidth
        return torch.exp(-0.5 * displacement.square().sum(dim=-1))

    def forward(self, inputs: Tensor) -> Tensor:
        return self.linear(self.features(inputs))


class GaussianPolicy(MultiplierPolicy):
    """Unsquashed diagonal Gaussian. Action transformations belong in explicit variants.

    Environment-side clipping is allowed as part of the dynamics, but trajectories
    must retain the sampled action used to compute its log probability.
    """

    def __init__(self, observation_dim: int, num_constraints: int, action_dim: int,
                 mean_network: nn.Module | None = None, hidden_sizes: Sequence[int] = (64, 64),
                 initial_std: float = 0.2, learn_std: bool = False, *, validate_args: bool | None = None):
        super().__init__()
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
               for n in (observation_dim, num_constraints, action_dim)):
            raise ValueError("Policy dimensions must be positive integers.")
        if not torch.isfinite(torch.tensor(initial_std)) or initial_std <= 0:
            raise ValueError("Initial standard deviation must be finite and positive.")
        self.observation_dim = observation_dim
        self.num_constraints = num_constraints
        self.action_dim = action_dim
        self.validate_args = validate_args
        self.mean_network = mean_network if mean_network is not None else make_mlp(
            observation_dim + num_constraints, action_dim, hidden_sizes)
        parameter = next(self.mean_network.parameters())
        log_std = torch.full((action_dim,), float(torch.log(torch.tensor(initial_std))),
                             device=parameter.device, dtype=parameter.dtype)
        if learn_std:
            self.log_std = nn.Parameter(log_std)
        else:
            self.register_buffer("log_std", log_std)

    def deterministic_action(self, observations: Tensor, multipliers: Tensor) -> Tensor:
        if observations.shape[-1] != self.observation_dim or multipliers.shape[-1] != self.num_constraints:
            raise ValueError("Policy input dimensions do not match its configuration.")
        mean = self.mean_network(augmented_observation(observations, multipliers))
        if mean.shape != (*observations.shape[:-1], self.action_dim):
            raise ValueError("Mean network returned an invalid action shape.")
        return mean

    def distribution(self, observations: Tensor, multipliers: Tensor) -> Independent:
        mean = self.deterministic_action(observations, multipliers)
        normal = Normal(mean, self.log_std.exp().expand_as(mean), validate_args=self.validate_args)
        return Independent(normal, 1, validate_args=self.validate_args)
