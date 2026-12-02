"""Core checks with synthetic transitions, not reproductions of the paper experiments."""

import unittest

import numpy as np
import torch
from torch import nn

from acrl import (
    ACRLController, DualController, GaussianPolicy, GaussianRBF, ReinforceConfig,
    ReinforceTrainer, StepResult, Trajectory, UniformMultiplierSampler,
    augmented_observation, collect_trajectory, discounted_returns, lagrangian_rewards,
)
from acrl.experiments import FOUR_REGION_REFERENCE
from acrl.experiments.three_state import build_environment


class SyntheticEnvironment:
    def __init__(self, stop_at=None, truncate=False):
        self.stop_at = stop_at
        self.truncate = truncate
        self.observation = np.zeros(1, dtype=np.float32)
        self.steps = 0

    def reset(self, *, seed=None):
        self.observation.fill(0)
        self.steps = 0
        return self.observation, {}

    def step(self, action):
        self.steps += 1
        self.observation[:] = self.steps
        stopped = self.steps == self.stop_at
        return StepResult(self.observation, float(self.steps), np.array([1.0]),
                          terminated=stopped and not self.truncate,
                          truncated=stopped and self.truncate)


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_lagrangian_sign_and_broadcasting(self):
        rewards = lagrangian_rewards(torch.tensor([1.0, 2.0]),
                                     torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
                                     torch.tensor([2.0, 3.0]), torch.tensor([0.2, 0.4]))
        torch.testing.assert_close(rewards, torch.tensor([2.4, 2.4]))
        states = augmented_observation(torch.zeros(2, 1), torch.tensor([2.0, 3.0]))
        torch.testing.assert_close(states, torch.tensor([[0.0, 2.0, 3.0]]).expand(2, -1))

    def test_dual_epoch_average_projection_and_resume(self):
        dual = DualController([0.5, 0.25], learning_rate=0.2, epoch_length=2)
        self.assertFalse(dual.observe([0.0, 1.0]))
        np.testing.assert_array_equal(dual.multipliers, [0.0, 0.0])
        resumed = DualController([0.5, 0.25], learning_rate=0.2, epoch_length=2)
        resumed.load_state_dict(dual.state_dict())
        self.assertTrue(dual.observe([0.0, 0.0]))
        self.assertTrue(resumed.observe([0.0, 0.0]))
        np.testing.assert_allclose(dual.multipliers, [0.1, 0.0])
        np.testing.assert_array_equal(resumed.multipliers, dual.multipliers)
        self.assertEqual(dual.pending_steps, 0)
        dual.observe([1.0, 0.0])
        dual.observe([1.0, 0.0])
        np.testing.assert_allclose(dual.multipliers, [0.0, 0.05])

    def test_dual_rejects_invalid_input_without_mutation(self):
        dual = DualController([0.5], epoch_length=2)
        state = dual.state_dict()
        with self.assertRaises(ValueError):
            dual.observe([float("nan")])
        self.assertEqual(state, dual.state_dict())
        copy = dual.multipliers
        copy[:] = 10
        np.testing.assert_array_equal(dual.multipliers, [0.0])
        with self.assertRaises(ValueError):
            DualController([0.5], epoch_length=1.5)

    def test_returns_terminal_and_continuation(self):
        rewards = torch.tensor([1.0, 2.0])
        terminal = discounted_returns(rewards, torch.tensor([False, True]), 0.5, bootstrap_value=10)
        continuing = discounted_returns(rewards, torch.tensor([False, False]), 0.5, bootstrap_value=10)
        torch.testing.assert_close(terminal, torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(continuing, torch.tensor([4.5, 7.0]))

    def test_gaussian_shapes_and_multiplier_conditioning(self):
        mean = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            mean.weight.copy_(torch.tensor([[0.0, 2.0, 3.0]]))
        policy = GaussianPolicy(1, 2, 1, mean_network=mean, initial_std=0.5)
        distribution = policy.distribution(torch.zeros(4, 1), torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(distribution.mean, torch.full((4, 1), 8.0))
        self.assertEqual(distribution.log_prob(distribution.sample()).shape, (4,))
        self.assertEqual(distribution.entropy().shape, (4,))

    def test_rbf_features_and_gradient(self):
        rbf = GaussianRBF(torch.tensor([[0.0, 0.0], [1.0, 0.0]]), 1, bandwidth=1.0)
        features = rbf.features(torch.tensor([[0.0, 0.0]]))
        torch.testing.assert_close(features, torch.tensor([[1.0, np.exp(-0.5)]], dtype=torch.float32))
        rbf(torch.tensor([[0.0, 0.0]])).sum().backward()
        torch.testing.assert_close(rbf.linear.weight.grad, features)

    def test_sampler_is_reproducible_and_bounded(self):
        first = UniformMultiplierSampler([0.0, 1.0], [2.0, 3.0], seed=5)
        second = UniformMultiplierSampler([0.0, 1.0], [2.0, 3.0], seed=5)
        for _ in range(5):
            values = first.sample()
            torch.testing.assert_close(values, second.sample())
            self.assertTrue((values >= first.lower).all() and (values < first.upper).all())

    def test_collector_stops_and_copies_mutable_observations(self):
        env = SyntheticEnvironment(stop_at=2)
        policy = GaussianPolicy(1, 1, 1)
        initial, _ = env.reset()
        trajectory = collect_trajectory(env, policy, initial, torch.tensor([3.0]), horizon=5)
        self.assertEqual(len(trajectory), 2)
        torch.testing.assert_close(trajectory.observations[:, 0], torch.tensor([0.0, 1.0, 2.0]))
        torch.testing.assert_close(trajectory.multipliers, torch.tensor([3.0]))
        self.assertEqual(trajectory.terminated.tolist(), [False, True])
        self.assertFalse(trajectory.truncated.any())
        self.assertFalse(trajectory.actions.requires_grad)

    def test_time_limit_and_collection_limit_are_distinct(self):
        policy = GaussianPolicy(1, 1, 1)
        env = SyntheticEnvironment(stop_at=2, truncate=True)
        initial, _ = env.reset()
        trajectory = collect_trajectory(env, policy, initial, torch.zeros(1), horizon=5)
        self.assertFalse(trajectory.terminated.any())
        self.assertEqual(trajectory.truncated.tolist(), [False, True])
        env = SyntheticEnvironment()
        initial, _ = env.reset()
        trajectory = collect_trajectory(env, policy, initial, torch.zeros(1), horizon=2)
        self.assertFalse(trajectory.terminated.any() or trajectory.truncated.any())

    def test_reinforce_matches_analytic_one_step_gradient(self):
        mean = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(mean.weight)
        policy = GaussianPolicy(1, 1, 1, mean_network=mean, initial_std=1.0)
        trainer = ReinforceTrainer(policy, torch.optim.SGD(policy.parameters(), lr=0.1), [0.5])
        trajectory = Trajectory(
            observations=torch.tensor([[2.0], [0.0]]), actions=torch.tensor([[1.0]]),
            objective_rewards=torch.tensor([2.0]), constraint_rewards=torch.tensor([[1.0]]),
            terminated=torch.tensor([True]), truncated=torch.tensor([False]), multipliers=torch.tensor([3.0]),
        )
        metrics = trainer.update(trajectory)
        # Reward = 2 + 3*(1 - .5) = 3.5; grad E[r] = 3.5 * action * [state, lambda].
        torch.testing.assert_close(mean.weight, torch.tensor([[0.7, 1.05]]))
        self.assertEqual(metrics["mean_lagrangian_reward"], 3.5)
        self.assertEqual(trainer.updates, 1)

    def test_discounted_gradient_includes_outer_time_weights(self):
        mean = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(mean.weight)
        policy = GaussianPolicy(1, 1, 1, mean_network=mean, initial_std=1.0)
        trainer = ReinforceTrainer(policy, torch.optim.SGD(policy.parameters(), lr=0.1), [0.0],
                                   ReinforceConfig(discount=0.5))
        trajectory = Trajectory(
            observations=torch.ones(3, 1), actions=torch.ones(2, 1),
            objective_rewards=torch.tensor([1.0, 2.0]), constraint_rewards=torch.zeros(2, 1),
            terminated=torch.tensor([False, True]), truncated=torch.zeros(2, dtype=torch.bool),
            multipliers=torch.zeros(1),
        )
        trainer.update(trajectory)
        torch.testing.assert_close(mean.weight, torch.tensor([[0.15, 0.0]]))

    def test_execution_updates_duals_without_updating_policy(self):
        mean = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            mean.weight.copy_(torch.tensor([[0.0, 1.0]]))
        policy = GaussianPolicy(1, 1, 1, mean_network=mean)
        controller = ACRLController(policy, DualController([0.5], learning_rate=0.2))
        before = {key: value.clone() for key, value in policy.state_dict().items()}
        np.testing.assert_allclose(controller.act(np.zeros(1), deterministic=True), [0.0])
        controller.observe([0.0])
        np.testing.assert_allclose(controller.act(np.zeros(1), deterministic=True), [0.1])
        for key, value in policy.state_dict().items():
            torch.testing.assert_close(value, before[key])
        self.assertTrue(all(parameter.grad is None for parameter in policy.parameters()))

    def test_trajectory_cannot_cross_an_episode_boundary(self):
        with self.assertRaises(ValueError):
            Trajectory(torch.zeros(3, 1), torch.zeros(2, 1), torch.zeros(2), torch.zeros(2, 1),
                       torch.tensor([True, False]), torch.tensor([False, False]), torch.zeros(1))

    def test_reference_experiments_are_explicit_placeholders(self):
        self.assertEqual(FOUR_REGION_REFERENCE.rollout_horizon, 20)
        with self.assertRaises(NotImplementedError):
            build_environment()


if __name__ == "__main__":
    unittest.main()
