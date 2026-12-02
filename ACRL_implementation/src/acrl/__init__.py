"""State-augmented constrained reinforcement learning."""

from .data import Environment, StepResult, Trajectory
from .dual import DualController
from .execution import ACRLController
from .policies import GaussianPolicy, GaussianRBF, MultiplierPolicy, make_mlp
from .sampling import UniformMultiplierSampler, collect_trajectory
from .training import ReinforceConfig, ReinforceTrainer
from .utils import augmented_observation, discounted_returns, lagrangian_rewards, seed_everything

__all__ = [
    "ACRLController", "DualController", "Environment", "GaussianPolicy",
    "GaussianRBF", "MultiplierPolicy", "ReinforceConfig", "ReinforceTrainer",
    "StepResult", "Trajectory", "UniformMultiplierSampler", "augmented_observation",
    "collect_trajectory", "discounted_returns", "lagrangian_rewards", "make_mlp",
    "seed_everything",
]
