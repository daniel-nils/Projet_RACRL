"""Future reproduction of Example 1, with optimum objective value 1/3."""

from ..data import Environment
from ..policies import MultiplierPolicy


def build_environment() -> Environment:
    """R0 -> {R1,R2}; Ri -> {R0,Ri}. Reward is occupancy of the pre-action state."""
    raise NotImplementedError("The three-state monitoring environment is reserved for the reproduction phase.")


def build_policy() -> MultiplierPolicy:
    """Provide a categorical policy with state-dependent valid actions.

    The current Gaussian policy is for continuous actions and must not be rounded
    to create a discrete policy. Extend the environment action annotation accordingly.
    """
    raise NotImplementedError("A categorical policy and action mapping will be added with this experiment.")


def run() -> None:
    raise NotImplementedError("Training and evaluation are intentionally deferred.")
