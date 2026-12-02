"""Physical conventions, evaluation accounting and exact training resumption."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from acrl import DualController, ReinforceTrainer, Trajectory, UniformMultiplierSampler
from acrl.environments import FourRegionEnvironment, MonitoringGeometry
from acrl.experiments.four_region import build_policy
from acrl.experiments.four_region_config import POLICY_KINDS, RBF_POLICY_KINDS, FourRegionConfig
from acrl.experiments.monitoring_probe import probe_policy
from acrl.experiments.monitoring_rollouts import BatchedRollouts, SingleRbfCpuRollout, sample_priorities
from acrl.experiments.monitoring_runner import evaluate, evaluate_policy, load_checkpoint, train


class FourRegionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2)

    def test_geometry_order_and_boundary_membership(self):
        env = FourRegionEnvironment()
        np.testing.assert_array_equal(env.occupancy(env.geometry.centers), np.eye(4))
        np.testing.assert_array_equal(env.occupancy([5, 5]), np.zeros(4))
        np.testing.assert_array_equal(env.occupancy([4.5, 7.5]), [1, 0, 0, 0])

    def test_reward_uses_pre_action_state_and_boundary_projection(self):
        env = FourRegionEnvironment()
        env.reset(position=[2.5, 7.5])
        transition = env.step([1000, -1000])
        np.testing.assert_array_equal(transition.observation, [10, 0])
        np.testing.assert_array_equal(transition.constraint_rewards, [1, 0, 0, 0])
        self.assertEqual(transition.objective_reward, 0)
        self.assertTrue(transition.info["boundary_clipped"])
        self.assertFalse(transition.terminated or transition.truncated)

    def test_vectorized_transition_matches_individual_transitions(self):
        env = FourRegionEnvironment()
        states = np.array([[0, 0], [2.5, 7.5], [7.5, 2.5]])
        actions = np.array([[-1, 2], [3, -5], [4, 6]])
        next_states, rewards, clipped = env.transition(states, actions)
        for i in range(3):
            env.reset(position=states[i])
            step = env.step(actions[i])
            np.testing.assert_allclose(next_states[i], step.observation)
            np.testing.assert_array_equal(rewards[i], step.constraint_rewards)
            self.assertEqual(clipped[i], step.info["boundary_clipped"])

    def test_reset_is_reproducible_and_returns_copies(self):
        first, _ = FourRegionEnvironment().reset(seed=3)
        env = FourRegionEnvironment()
        second, _ = env.reset(seed=3)
        np.testing.assert_array_equal(first, second)
        second[:] = 0
        np.testing.assert_array_equal(env.step([0, 0]).observation, first)

    def test_invalid_geometry_and_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            MonitoringGeometry(radius=4)
        with self.assertRaises(ValueError):
            FourRegionConfig(targets=(0.5, 0.5, 0.2, 0.1))
        with self.assertRaises(ValueError):
            FourRegionConfig(horizon=0)
        with self.assertRaises(ValueError):
            FourRegionEnvironment().transition([2, 2], [float("nan"), 0])

    def test_config_roundtrip_and_policy_variants(self):
        config = FourRegionConfig()
        self.assertEqual(config, FourRegionConfig.from_dict(config.to_dict()))
        self.assertEqual(config.policy_kind, "nonlinear_rbf")
        self.assertTrue(config.relative_multipliers)
        self.assertTrue(config.persistence_baseline)
        for kind in POLICY_KINDS:
            policy = build_policy(replace(config, policy_kind=kind))
            distribution = policy.distribution(torch.tensor([[5.0, 5.0]]), torch.ones(4))
            self.assertEqual(distribution.sample().shape, (1, 2))
            distribution.log_prob(torch.zeros(1, 2)).sum().backward()
            self.assertTrue(any(p.grad is not None for p in policy.parameters()))

    def test_relative_multipliers_make_policy_invariant_to_scale(self):
        states = torch.tensor([[2.5, 2.5], [7.5, 7.5], [5., 5.]])
        multipliers = torch.tensor([[1., 2., 0., 0.], [0.01, 0., 0.03, 0.02], [0., 0., 0., 0.]])
        scaled = multipliers * torch.tensor([[10.], [0.25], [2.]])
        for kind in POLICY_KINDS:
            config = FourRegionConfig(policy_kind=kind)
            relative = build_policy(config)
            absolute = build_policy(replace(config, relative_multipliers=False))
            absolute.load_state_dict(relative.state_dict())
            torch.testing.assert_close(relative(states, multipliers), relative(states, scaled))
            self.assertFalse(torch.allclose(absolute(states, multipliers), absolute(states, scaled)))

    def test_nonlinear_rbf_adds_gaussian_features_and_scales_large_multipliers(self):
        config = FourRegionConfig(relative_multipliers=False)
        torch.manual_seed(7)
        policy = build_policy(config)
        torch.manual_seed(7)
        affine = build_policy(replace(config, policy_kind="conditioned_rbf"))
        states = torch.tensor([[2.5, 2.5], [7.5, 7.5]])
        multipliers = torch.tensor([[0., 5., 5., 0.], [1., 3., 0., 5.]])
        torch.testing.assert_close(policy(states, multipliers), affine(states, multipliers))
        torch.testing.assert_close(policy(states, multipliers * 100), policy(states, multipliers))

        model = policy.mean_network
        corners = torch.eye(4) * config.multiplier_upper
        features = [model.conditioning(value)[:, 5:] for value in (corners * 0, corners * 0.25, corners)]
        for value in features:
            torch.testing.assert_close(value.sum(dim=-1), torch.ones(4))
        self.assertFalse(torch.allclose(features[1], 0.75 * features[0] + 0.25 * features[2]))
        with torch.no_grad():
            model.linear.weight[:, :affine.mean_network.linear.in_features].zero_()
            model.linear.weight[:, affine.mean_network.linear.in_features:].normal_()
        outputs = [policy(states, multipliers * factor) for factor in (0, 0.25, 1)]
        self.assertFalse(torch.allclose(outputs[1], 0.75 * outputs[0] + 0.25 * outputs[2]))

    def test_evaluation_matches_controller_and_counts_every_step(self):
        config = FourRegionConfig(dual_epoch_length=3)
        policy = build_policy(config)
        weights = {name: value.clone() for name, value in policy.state_dict().items()}
        summary, arrays = evaluate_policy(policy, config, steps=17, runs=1, seed=40, record_every=5)
        env = FourRegionEnvironment(config.geometry)
        rewards = env.occupancy(arrays["first_positions"][:-1])
        dual = DualController(config.targets, config.dual_learning_rate, config.dual_epoch_length)
        for index, reward in enumerate(rewards):
            dual.observe(reward)
            np.testing.assert_allclose(dual.multipliers, arrays["first_duals"][index + 1])
        np.testing.assert_allclose(rewards.mean(axis=0), summary["final_occupancy_per_run"][0])
        self.assertEqual(arrays["record_steps"].tolist(), [1, 5, 10, 15, 17])
        for index, step in enumerate(arrays["record_steps"]):
            np.testing.assert_allclose(arrays["occupancy"][0, index], rewards[:step].mean(axis=0))
            np.testing.assert_allclose(arrays["first_dual_mean"][index], arrays["first_duals"][:step].mean(axis=0))
        self.assertEqual(arrays["occupancy_histogram"].sum(), 17)
        self.assertEqual(summary["pending_dual_steps"], 2)
        for name, value in policy.state_dict().items():
            torch.testing.assert_close(value, weights[name])

    def test_evaluation_reproducibility_and_no_recording_bias(self):
        config = FourRegionConfig()
        policy = build_policy(config)
        a, first = evaluate_policy(policy, config, steps=12, runs=3, seed=5, record_every=1)
        b, second = evaluate_policy(policy, config, steps=12, runs=3, seed=5, record_every=10)
        np.testing.assert_array_equal(first["first_positions"], second["first_positions"])
        self.assertEqual(a["final_occupancy_per_run"], b["final_occupancy_per_run"])
        self.assertEqual(first["occupancy_histogram"].sum(), 36)

    def test_fixed_multiplier_probe_pairs_initial_states_and_action_noise(self):
        config = FourRegionConfig(policy_kind="mlp")
        policy = build_policy(config)
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.zero_()
        result = probe_policy(policy, config, steps=30, runs=24, seed=3)
        cases = result["cases"]
        self.assertEqual(cases["red"]["multipliers"], [5, 0, 0, 0])
        self.assertEqual(cases["blue_green"]["multipliers"], [0, 5, 5, 0])
        for case in cases.values():
            self.assertEqual(case["mean_occupancy"], cases["zero"]["mean_occupancy"])
            self.assertEqual(case["fraction_visiting"], cases["zero"]["fraction_visiting"])

    def test_priority_sampling_preserves_values_and_reference_rng(self):
        multipliers = torch.arange(1, 5, dtype=torch.float32).expand(64, -1)
        generator = torch.Generator().manual_seed(7)
        before = generator.get_state()
        torch.testing.assert_close(sample_priorities(multipliers, 0.0, generator), multipliers)
        torch.testing.assert_close(generator.get_state(), before)
        priorities = sample_priorities(multipliers, 1.0, generator)
        self.assertTrue(((priorities == multipliers) | (priorities == 0)).all())
        self.assertTrue((priorities.count_nonzero(dim=-1) == 1).all())

    def test_fast_collector_matches_tensor_path_after_weight_update(self):
        for kind in RBF_POLICY_KINDS:
            config = FourRegionConfig(policy_kind=kind, priority_sampling_fraction=0.5)
            policy = build_policy(config)
            tensor = BatchedRollouts(policy, config, seed=7)
            fast = SingleRbfCpuRollout(policy, config, seed=7)
            optimizer = torch.optim.SGD(policy.parameters(), lr=0.001)
            trainer = ReinforceTrainer(policy, optimizer, config.targets)
            for index in range(8):
                expected, actual = tensor.collect(), fast.collect()
                torch.testing.assert_close(actual[:2], expected[:2], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(actual[2:], expected[2:], rtol=0, atol=0)
                trainer.update_batch(*actual, persistence_baseline=bool(index % 2))
            torch.testing.assert_close(fast.generator.get_state(), tensor.generator.get_state())

    def test_training_resume_is_exact_and_outputs_are_usable(self):
        config = FourRegionConfig(iterations=5, horizon=4, checkpoint_every=2, log_every=5,
                                  persistence_baseline=True)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            full = train(config, root / "full", device="cpu")
            partial = train(replace(config, iterations=3), root / "partial", device="cpu")
            resumed = train(config, root / "resumed", resume=partial, device="cpu")
            expected, actual = load_checkpoint(full), load_checkpoint(resumed)
            self.assertEqual(actual["updates"], 5)
            self.assertEqual(actual["collector"], "numpy_rbf")
            self.assertTrue(actual["config"]["relative_multipliers"])
            self.assertTrue(actual["config"]["persistence_baseline"])
            for key, value in expected["policy"].items():
                torch.testing.assert_close(value, actual["policy"][key], rtol=0, atol=0)
            for key in ("torch_rng", "rollout_rng"):
                torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
            summary = evaluate(resumed, root / "eval", steps=8, runs=2, plots=False, device="cpu")
            self.assertEqual(summary["runs"], 2)
            self.assertTrue((root / "eval" / "evaluation.npz").exists())
            with self.assertRaises(FileExistsError):
                train(config, root / "full", device="cpu")
            with self.assertRaises(ValueError):
                train(replace(config, action_std=2), root / "invalid", resume=partial, device="cpu")

    def test_batch_gradient_averages_independent_rollouts(self):
        config = FourRegionConfig(policy_kind="mlp")
        policy = build_policy(config)
        reference = deepcopy(policy)
        trainer = ReinforceTrainer(policy, torch.optim.SGD(policy.parameters(), lr=0), config.targets)
        single = ReinforceTrainer(reference, torch.optim.SGD(reference.parameters(), lr=0), config.targets)
        observations = torch.rand(4, 2, 2) * 10
        actions = torch.randn(3, 2, 2)
        multipliers = torch.tensor([[3., 0., 0., 0.], [0., 5., 0., 0.]])
        constraints = torch.zeros(3, 2, 4)
        constraints[:2, 0, 0] = 1
        constraints[1:, 1, 1] = 1
        objective = torch.zeros(3, 2)
        flags = torch.zeros(3, dtype=torch.bool)
        gradients = [torch.zeros_like(parameter) for parameter in reference.parameters()]
        for index in range(2):
            single.update(Trajectory(observations[:, index], actions[:, index], objective[:, index],
                                     constraints[:, index], flags, flags, multipliers[index]))
            for gradient, parameter in zip(gradients, reference.parameters()):
                gradient.add_(parameter.grad / 2)
        trainer.update_batch(observations[:-1], actions, multipliers, objective, constraints)
        for parameter, gradient in zip(policy.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, gradient)

    def test_persistence_baseline_subtracts_reward_for_each_remaining_step(self):
        config = FourRegionConfig()
        policy = build_policy(config)
        reference = deepcopy(policy)
        trainer = ReinforceTrainer(policy, torch.optim.SGD(policy.parameters(), lr=0), config.targets)
        observations = torch.rand(3, 1, 2) * 10
        actions = torch.randn(3, 1, 2)
        multipliers = torch.tensor([[2., 0., 0., 0.]])
        constraints = torch.zeros(3, 1, 4)
        constraints[::2, 0, 0] = 1
        objective = torch.zeros(3, 1)
        advantages = torch.tensor([[-2.], [2.], [0.]])
        log_probs = reference.distribution(observations, multipliers).log_prob(actions)
        (-(log_probs * advantages).mean()).backward()

        trainer.update_batch(observations, actions, multipliers, objective, constraints, persistence_baseline=True)
        for parameter, expected in zip(policy.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, expected.grad)

    def test_batched_resume_and_legacy_checkpoint_transition_count(self):
        config = FourRegionConfig(iterations=3, horizon=5, batch_size=4, optimizer="adam",
                                  policy_kind="conditioned_rbf", relative_multipliers=False, persistence_baseline=False)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            full = load_checkpoint(train(config, root / "full", device="cpu"))
            first = train(replace(config, iterations=2), root / "first", device="cpu")
            resumed = load_checkpoint(train(config, root / "resumed", resume=first, device="cpu"))
            self.assertEqual(resumed["environment_steps"], 60)
            torch.testing.assert_close(resumed["policy"], full["policy"], rtol=0, atol=0)
            torch.testing.assert_close(resumed["optimizer"], full["optimizer"], rtol=0, atol=0)
            torch.testing.assert_close(resumed["rollout_rng"], full["rollout_rng"])

            legacy = load_checkpoint(train(replace(config, iterations=2, batch_size=1), root / "legacy", device="cpu"))
            legacy["format_version"] = 1
            legacy["config"].pop("batch_size")
            legacy["config"].pop("persistence_baseline")
            legacy["config"].pop("policy_kind")
            legacy["config"].pop("relative_multipliers")
            legacy.pop("environment_steps")
            legacy.pop("device")
            legacy.pop("collector")
            legacy.pop("rollout_rng")
            legacy["environment_rng"] = FourRegionEnvironment(config.geometry, seed=config.seed).rng.bit_generator.state
            legacy["multiplier_rng"] = UniformMultiplierSampler([0.] * 4, [5.] * 4, seed=8).generator.get_state()
            legacy_path = root / "legacy_v1.pt"
            torch.save(legacy, legacy_path)
            legacy_continuation = train(replace(config, batch_size=1), root / "legacy_continued",
                                        resume=legacy_path, device="cpu")
            continued = load_checkpoint(legacy_continuation)
            self.assertEqual(continued["collector"], "legacy_cpu")
            self.assertEqual(continued["config"]["policy_kind"], "conditioned_rbf")
            self.assertFalse(continued["config"]["relative_multipliers"])
            self.assertFalse(continued["config"]["persistence_baseline"])
            migrated = load_checkpoint(train(config, root / "migrated", resume=legacy_path, device="cpu"))
            self.assertEqual(migrated["updates"], 3)
            self.assertEqual(migrated["environment_steps"], 30)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_cuda_training_resume_and_evaluation(self):
        config = FourRegionConfig(iterations=2, horizon=5, batch_size=16, optimizer="adam", policy_kind="mlp",
                                  persistence_baseline=True)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cpu = train(replace(config, iterations=1, batch_size=1), root / "cpu", device="cpu")
            gpu = train(config, root / "gpu", resume=cpu)
            cfg = replace(config, iterations=3)
            resumed = train(cfg, root / "resumed", resume=gpu, device="cuda")
            self.assertEqual(load_checkpoint(resumed)["environment_steps"], 165)
            summary = evaluate(resumed, root / "evaluation", steps=17, runs=9, device="cuda", plots=False)
            self.assertTrue(summary["device"].startswith("cuda:"))
            with np.load(root / "evaluation" / "evaluation.npz") as arrays:
                self.assertEqual(arrays["occupancy_histogram"].sum(), 17 * 9)


if __name__ == "__main__":
    unittest.main()
