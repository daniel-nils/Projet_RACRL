"""Experiment settings with published values and declared reconstruction choices."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import numpy as np

from ..environments import MonitoringGeometry

RBF_POLICY_KINDS = ("conditioned_rbf", "nonlinear_rbf")
POLICY_KINDS = (*RBF_POLICY_KINDS, "mlp")


@dataclass(frozen=True)
class FourRegionConfig:
    geometry: MonitoringGeometry = field(default_factory=MonitoringGeometry)
    targets: tuple[float, ...] = (0.20, 0.15, 0.10, 0.05)
    seed: int = 7
    iterations: int = 1_000_000
    horizon: int = 20
    learning_rate: float = 0.001
    dual_learning_rate: float = 0.01
    dual_epoch_length: int = 1
    policy_kind: str = "nonlinear_rbf"
    kernel_spacing: float = 1.0
    kernel_bandwidth: float = 1.0
    multiplier_upper: float = 5.0
    action_std: float = 1.0
    hidden_sizes: tuple[int, ...] = (64, 64)
    optimizer: str = "sgd"
    checkpoint_every: int = 10_000
    log_every: int = 1_000
    eval_steps: int = 200_000
    eval_runs: int = 100
    eval_seed: int = 10_007
    record_every: int = 100
    histogram_bins: int = 50
    threads: int = 1
    batch_size: int = 1
    priority_sampling_fraction: float = 0.0
    persistence_baseline: bool = True
    relative_multipliers: bool = True

    def __post_init__(self):
        for name in ("iterations", "horizon", "dual_epoch_length", "checkpoint_every", "log_every",
                     "eval_steps", "eval_runs", "record_every", "histogram_bins", "threads", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("seed", "eval_seed"):
            if not isinstance(getattr(self, name), int) or not 0 <= getattr(self, name) < 2**32:
                raise ValueError(f"{name} must be an integer in [0, 2**32).")
        for name in ("learning_rate", "dual_learning_rate", "kernel_spacing", "kernel_bandwidth",
                     "multiplier_upper", "action_std"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not 0 <= self.priority_sampling_fraction <= 1:
            raise ValueError("priority_sampling_fraction must lie in [0, 1].")
        if not isinstance(self.persistence_baseline, bool):
            raise ValueError("persistence_baseline must be a boolean.")
        if not isinstance(self.relative_multipliers, bool):
            raise ValueError("relative_multipliers must be a boolean.")
        targets = np.asarray(self.targets)
        if targets.shape != (4,) or not np.isfinite(targets).all() or (targets < 0).any() or targets.sum() >= 1:
            raise ValueError("Four nonnegative targets with sum below one are required.")
        if self.policy_kind not in POLICY_KINDS or self.optimizer not in ("sgd", "adam"):
            raise ValueError("Unsupported policy or optimizer.")
        if not self.hidden_sizes or any(not isinstance(n, int) or n < 1 for n in self.hidden_sizes):
            raise ValueError("Hidden sizes must be positive integers.")
        grid_intervals = self.geometry.size / self.kernel_spacing
        if not np.isclose(grid_intervals, round(grid_intervals)) or grid_intervals > 100:
            raise ValueError("Kernel spacing must divide the domain with at most 100 intervals.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        geometry = dict(values.pop("geometry", {}))
        if "centers" in geometry:
            geometry["centers"] = tuple(tuple(center) for center in geometry["centers"])
        values["geometry"] = MonitoringGeometry(**geometry)
        for name in ("targets", "hidden_sizes"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
