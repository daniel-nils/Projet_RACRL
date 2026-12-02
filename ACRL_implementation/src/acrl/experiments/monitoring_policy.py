"""Explicit policy reconstruction for the four-region experiment."""

import torch
from torch import nn
from torch.nn.functional import linear

from ..policies import GaussianPolicy, make_mlp
from .four_region_config import FourRegionConfig


def relative_priorities(multipliers):
    peak = multipliers.amax(dim=-1, keepdim=True)
    return multipliers / torch.where(peak > 0, peak, 1.0)


class ConditionedSpatialRBF(nn.Module):
    """Spatial Gaussian kernels with coefficients affine in normalized multipliers."""

    def __init__(self, config: FourRegionConfig):
        super().__init__()
        axis = torch.linspace(0, config.geometry.size, round(config.geometry.size / config.kernel_spacing) + 1)
        self.register_buffer("centers", torch.cartesian_prod(axis, axis))
        self.register_buffer("bandwidth", torch.tensor(config.kernel_bandwidth))
        self.register_buffer("multiplier_scale", torch.tensor(config.multiplier_upper))
        self.relative_multipliers = config.relative_multipliers
        self.linear = nn.Linear(len(self.centers) * 5, 2, bias=False)
        nn.init.normal_(self.linear.weight, std=0.01)

    def spatial_kernels(self, positions):
        displacement = (positions.unsqueeze(-2) - self.centers) / self.bandwidth
        return torch.exp(-0.5 * displacement.square().sum(-1))

    def _multiplier_inputs(self, multipliers, *, bounded=False):
        if self.relative_multipliers:
            return relative_priorities(multipliers)
        scale = self.multiplier_scale
        if bounded:
            scale = torch.maximum(multipliers.amax(dim=-1, keepdim=True), scale)
        return multipliers / scale

    def conditioning(self, multipliers):
        inputs = self._multiplier_inputs(multipliers)
        return torch.cat((torch.ones_like(inputs[..., :1]), inputs), dim=-1)

    def forward(self, augmented):
        kernels = self.spatial_kernels(augmented[..., :2])
        conditioning = self.conditioning(augmented[..., 2:])
        features = (conditioning.unsqueeze(-1) * kernels.unsqueeze(-2)).flatten(start_dim=-2)
        return self.linear(features)


class NonlinearConditionedSpatialRBF(ConditionedSpatialRBF):
    """Add products of spatial RBFs and normalized Gaussian multiplier features."""

    def __init__(self, config: FourRegionConfig):
        super().__init__(config)
        axis = self.centers.new_tensor([0.0, 1.0])
        centers = torch.cartesian_prod(axis, axis, axis, axis)
        self.register_buffer("multiplier_centers", centers)
        self.register_buffer("multiplier_center_bias", -0.5 * centers.square().sum(dim=-1))
        self.multiplier_bandwidth = 0.5

        affine = self.linear
        self.linear = nn.Linear(affine.in_features + len(self.centers) * len(centers), affine.out_features, bias=False)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.weight[:, :affine.in_features].copy_(affine.weight)

    def conditioning(self, multipliers):
        inputs = self._multiplier_inputs(multipliers, bounded=True)
        # The input-dependent term in the squared distance cancels in softmax.
        logits = linear(inputs, self.multiplier_centers, self.multiplier_center_bias)
        gaussian_features = (logits / self.multiplier_bandwidth ** 2).softmax(dim=-1)
        return torch.cat((torch.ones_like(inputs[..., :1]), inputs, gaussian_features), dim=-1)

    def forward(self, augmented):
        kernels = self.spatial_kernels(augmented[..., :2])
        conditioning = self.conditioning(augmented[..., 2:])
        # Project spatial kernels first to avoid materializing every feature product.
        fields = linear(kernels, self.linear.weight.reshape(-1, len(self.centers)))
        fields = fields.unflatten(-1, (self.linear.out_features, -1))
        return (fields * conditioning.unsqueeze(-2)).sum(dim=-1)


class NormalizedMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("scale", torch.tensor([config.geometry.size] * 2 + [config.multiplier_upper] * 4))
        self.relative_multipliers = config.relative_multipliers
        self.network = make_mlp(6, 2, config.hidden_sizes)

    def forward(self, augmented):
        if not self.relative_multipliers:
            return self.network(augmented / self.scale)
        positions = augmented[..., :2] / self.scale[:2]
        priorities = relative_priorities(augmented[..., 2:])
        return self.network(torch.cat((positions, priorities), dim=-1))


def make_policy(config: FourRegionConfig, *, validate_args: bool | None = None) -> GaussianPolicy:
    means = {"conditioned_rbf": ConditionedSpatialRBF, "nonlinear_rbf": NonlinearConditionedSpatialRBF,
             "mlp": NormalizedMLP}
    mean = means[config.policy_kind](config)
    return GaussianPolicy(2, 4, 2, mean_network=mean, initial_std=config.action_std, validate_args=validate_args)
