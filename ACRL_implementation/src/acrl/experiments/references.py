"""Published settings, kept separate from implementation choices."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceSpec:
    name: str
    targets: tuple[float, ...]
    action_kind: str
    rollout_horizon: int | None = None
    training_iterations: int | None = None
    policy_learning_rate: float | None = None
    dual_learning_rate: float | None = None
    dual_epoch_length: int | None = None
    simulation_time_step: float | None = None


THREE_STATE_REFERENCE = ReferenceSpec(
    name="three_state_monitoring", targets=(1 / 3, 1 / 3), action_kind="discrete",
)

FOUR_REGION_REFERENCE = ReferenceSpec(
    name="four_region_monitoring", targets=(0.20, 0.15, 0.10, 0.05), action_kind="continuous",
    rollout_horizon=20, training_iterations=1_000_000, policy_learning_rate=0.001,
    dual_learning_rate=0.01, dual_epoch_length=1, simulation_time_step=0.05,
)
