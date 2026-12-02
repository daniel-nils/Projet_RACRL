"""Training, resumable checkpoints, and independent execution-time evaluation."""

import csv
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from ..environments import FourRegionEnvironment
from ..environments.four_region import TensorFourRegionDynamics
from ..sampling import UniformMultiplierSampler, collect_trajectory
from ..training import ReinforceTrainer
from ..utils import seed_everything
from .four_region_config import RBF_POLICY_KINDS, FourRegionConfig
from .monitoring_policy import make_policy
from .monitoring_rollouts import BatchedRollouts, SingleRbfCpuRollout, sample_priorities

DEFAULT_DEVICE = "cuda"


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") not in (1, 2):
        raise ValueError("Unsupported checkpoint format.")
    checkpoint["config"].setdefault("policy_kind", "conditioned_rbf")
    checkpoint["config"].setdefault("persistence_baseline", False)
    checkpoint["config"].setdefault("relative_multipliers", False)
    return checkpoint


def _save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def resolve_device(name: str | torch.device) -> torch.device:
    try:
        device = torch.device(name)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"Invalid device {name!r}. Use cpu, cuda or cuda:N.") from error
    if device.type == "cpu" and device.index is None:
        return device
    if device.type != "cuda":
        raise ValueError("Use cpu, cuda or cuda:N.")
    if not torch.cuda.is_available():
        raise ValueError("CUDA requested, but PyTorch cannot access a CUDA GPU.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is outside the visible device range.")
    return torch.device("cuda", index)


def train(config: FourRegionConfig, output: str | Path, *, resume: str | Path | None = None,
          device: str | torch.device = DEFAULT_DEVICE) -> Path:
    """Run one optimizer update per batch of fixed-multiplier rollouts."""
    device = resolve_device(device)
    torch.set_num_threads(config.threads)
    seed_everything(config.seed)
    saved = load_checkpoint(resume) if resume is not None else None
    single_cpu_rbf = device.type == "cpu" and config.batch_size == 1 and config.policy_kind in RBF_POLICY_KINDS
    collector = "numpy_rbf" if single_cpu_rbf else "torch"
    restore_rollout_rng = False
    if saved is not None:
        previous_collector = saved.get("collector", "torch" if "rollout_rng" in saved else "legacy_cpu")
        same_device_type = torch.device(saved.get("device", "cpu")).type == device.type
        if same_device_type and config.batch_size == saved["config"].get("batch_size", 1):
            collector = previous_collector
        restore_rollout_rng = same_device_type and collector == previous_collector
    legacy_cpu = collector == "legacy_cpu"
    policy = make_policy(config, validate_args=None if legacy_cpu else False).to(device)
    optimizer_type = torch.optim.SGD if config.optimizer == "sgd" else torch.optim.Adam
    optimizer = optimizer_type(policy.parameters(), lr=config.learning_rate)
    trainer = ReinforceTrainer(policy, optimizer, config.targets)
    environment_steps = 0
    if saved is not None:
        previous_config = FourRegionConfig.from_dict(saved["config"])
        previous = previous_config.to_dict()
        current = config.to_dict()
        for name in ("iterations", "checkpoint_every", "log_every", "batch_size"):
            previous.pop(name)
            current.pop(name)
        if previous != current:
            raise ValueError("Resume may change only iterations, checkpoint_every, log_every and batch_size.")
        policy.load_state_dict(saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        trainer.updates = saved["updates"]
        environment_steps = saved.get("environment_steps", trainer.updates * previous_config.horizon)
        torch.set_rng_state(saved["torch_rng"])
    if config.iterations <= trainer.updates:
        raise ValueError("Requested total iterations must exceed the checkpoint iteration.")
    if legacy_cpu:
        env = FourRegionEnvironment(config.geometry, seed=config.seed)
        sampler = UniformMultiplierSampler([0.0] * 4, [config.multiplier_upper] * 4, seed=config.seed + 1)
        env.rng.bit_generator.state = saved["environment_rng"]
        sampler.generator.set_state(saved["multiplier_rng"])
    else:
        rollout_type = SingleRbfCpuRollout if collector == "numpy_rbf" else BatchedRollouts
        rollouts = rollout_type(policy, config, seed=config.seed + 2 + trainer.updates)
        if restore_rollout_rng:
            rollouts.generator.set_state(saved["rollout_rng"])

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config.to_dict())
    write_json(output / "provenance.json", {
        "paper": "https://arxiv.org/abs/2102.11941v2", "section": "IV, Figures 5 and 6",
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "resume_from": str(Path(resume).resolve()) if resume else None,
        "initial_updates": trainer.updates,
        "device": str(device), "batch_size": config.batch_size, "collector": collector,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "rollout_rng_restored": restore_rollout_rng if saved is not None else None,
        "persistence_baseline": config.persistence_baseline,
        "status": "reconstruction_with_declared_assumptions; not a validated reproduction",
        "assumptions": ["circle geometry inferred from Figure 5", "uniform initial positions",
                        "uniform multipliers with configured fraction of single-region priorities",
                        "position clipping at domain boundaries", "fixed diagonal Gaussian covariance",
                        "configured policy architecture recorded in config.json",
                        "finite-horizon REINFORCE with mean loss over rollout steps"],
    })
    checkpoint_path = output / "checkpoint.pt"
    started = time.perf_counter()
    initial_updates = trainer.updates
    initial_steps = environment_steps
    steps_per_update = config.batch_size * config.horizon
    policy.train()
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = None
        while trainer.updates < config.iterations:
            update = trainer.updates + 1
            log = update % config.log_every == 0 or update in (initial_updates + 1, config.iterations)
            if legacy_cpu:
                observation, _ = env.reset()
                multipliers = sample_priorities(sampler.sample(), config.priority_sampling_fraction, sampler.generator)
                trajectory = collect_trajectory(env, policy, observation, multipliers, config.horizon)
                metrics = trainer.update(trajectory, log_metrics=log)
            else:
                metrics = trainer.update_batch(*rollouts.collect(), log_metrics=log,
                                               persistence_baseline=config.persistence_baseline)
            environment_steps += steps_per_update
            if log:
                metrics["elapsed_seconds"] = time.perf_counter() - started
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(metrics))
                    writer.writeheader()
                writer.writerow(metrics)
                handle.flush()
                print(f"Training {trainer.updates}/{config.iterations}: "
                      f"reward={metrics['mean_lagrangian_reward']:.4f}, "
                      f"elapsed={metrics['elapsed_seconds']:.1f}s", flush=True)
            if trainer.updates % config.checkpoint_every == 0 or trainer.updates == config.iterations:
                rng = ({"environment_rng": env.rng.bit_generator.state, "multiplier_rng": sampler.generator.get_state()}
                       if legacy_cpu else {"rollout_rng": rollouts.generator.get_state()})
                _save_checkpoint(checkpoint_path, {
                    "format_version": 2, "config": config.to_dict(), "updates": trainer.updates,
                    "device": str(device), "collector": collector, "environment_steps": environment_steps,
                    "policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                    "torch_rng": torch.get_rng_state(), **rng,
                })
    elapsed = time.perf_counter() - started
    write_json(output / "training_summary.json", {
        "updates": trainer.updates, "new_updates": trainer.updates - initial_updates,
        "device": str(device), "batch_size": config.batch_size, "collector": collector,
        "persistence_baseline": config.persistence_baseline,
        "total_environment_steps": environment_steps, "new_environment_steps": environment_steps - initial_steps,
        "elapsed_seconds": elapsed, "environment_steps_per_second": (environment_steps - initial_steps) / elapsed,
    })
    return checkpoint_path


@torch.inference_mode()
def evaluate_policy(policy, config: FourRegionConfig, *, steps=None, runs=None, seed=None, record_every=None):
    """Vectorized independent trajectories with online dual updates, never policy updates.

    States and duals use float64. Quotas are counted on every transition,
    independently of the plot-recording interval.
    """
    steps = config.eval_steps if steps is None else steps
    runs = config.eval_runs if runs is None else runs
    seed = config.eval_seed if seed is None else seed
    record_every = config.record_every if record_every is None else record_every
    for value in (steps, runs, record_every):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Evaluation lengths, run count and recording interval must be positive integers.")
    torch.set_num_threads(config.threads)
    seed_everything(seed)
    policy.eval()
    device = policy.device
    dynamics = TensorFourRegionDynamics(config.geometry, device)
    real = {"device": device, "dtype": torch.float64}
    integer = {"device": device, "dtype": torch.int64}
    initial_positions = np.random.default_rng(seed).uniform(0, config.geometry.size, size=(runs, 2))
    positions = torch.as_tensor(initial_positions, **real)
    multipliers = torch.zeros((runs, 4), **real)
    targets = torch.tensor(config.targets, **real)
    cumulative_rewards = torch.zeros_like(multipliers)
    epoch_rewards = torch.zeros_like(multipliers)
    cumulative_multipliers = torch.zeros_like(multipliers)
    max_multipliers = torch.zeros_like(multipliers)
    clipped_steps = torch.zeros(runs, **integer)
    out_of_box_steps = torch.zeros_like(clipped_steps)
    distances = torch.zeros(runs, **real)
    record_steps = np.array(sorted({1, steps, *range(record_every, steps + 1, record_every)}))
    occupation = torch.empty((runs, len(record_steps), 4), **real)
    dual_mean = torch.empty((len(record_steps), 4), **real)
    first_positions = torch.empty((steps + 1, 2), **real)
    first_positions[0] = positions[0]
    first_duals = torch.empty((steps + 1, 4), **real)
    first_duals[0] = multipliers[0]
    bins_per_axis = config.histogram_bins
    histogram = torch.zeros((bins_per_axis, bins_per_axis), **integer)
    flat_histogram = histogram.view(-1)
    histogram_increments = torch.ones_like(clipped_steps)
    valid_positions = torch.ones((), dtype=torch.bool, device=device)
    cuda = device.type == "cuda"
    if cuda:
        std = policy.log_std.exp()
    record_index = 0
    started = time.perf_counter()
    for step in range(1, steps + 1):
        out_of_box_steps += (multipliers > config.multiplier_upper).any(dim=1)
        cumulative_multipliers += multipliers
        bins = (positions / config.geometry.size * bins_per_axis).long().clamp_(0, bins_per_axis - 1)
        flat_histogram.scatter_add_(0, bins[:, 0] * bins_per_axis + bins[:, 1], histogram_increments)
        inputs = positions.to(policy.dtype), multipliers.to(policy.dtype)
        if cuda:
            mean = policy(*inputs)
            actions = mean + std * torch.randn_like(mean)
        else:
            actions = policy.distribution(*inputs).sample()
        proposal = dynamics.propose(positions, actions)
        valid_positions &= proposal.isfinite().all()
        successors = dynamics.project(proposal)
        rewards = dynamics.occupancy(positions)
        cumulative_rewards += rewards
        epoch_rewards += rewards
        if step % config.dual_epoch_length == 0:
            multipliers = (multipliers + config.dual_learning_rate *
                           (targets - epoch_rewards / config.dual_epoch_length)).clamp_min_(0)
            epoch_rewards.zero_()
        max_multipliers = torch.maximum(max_multipliers, multipliers)
        distances += (successors - positions).square().sum(dim=-1).sqrt()
        clipped_steps += (proposal != successors).any(dim=-1)
        positions = successors
        first_positions[step] = positions[0]
        first_duals[step] = multipliers[0]
        if step == record_steps[record_index]:
            occupation[:, record_index] = cumulative_rewards / step
            dual_mean[record_index] = cumulative_multipliers[0] / step
            record_index += 1
        if step == steps or step % 10_000 == 0:
            if not (valid_positions & max_multipliers.isfinite().all() & distances.isfinite().all()).item():
                raise FloatingPointError("Nonfinite positions, multipliers or distances during evaluation.")
        if step % 10_000 == 0:
            print(f"Evaluation {step}/{steps} steps x {runs} runs", flush=True)
    final_rates = cumulative_rewards / steps
    satisfied = (final_rates >= targets - 1e-12).all(dim=1)
    summary = {
        "steps_per_run": steps, "runs": runs, "seed": seed, "stochastic_policy": True, "device": str(device),
        "targets": targets.tolist(), "final_occupancy_per_run": final_rates.tolist(),
        "mean_final_occupancy": final_rates.mean(dim=0).tolist(),
        "min_final_occupancy": final_rates.amin(dim=0).tolist(),
        "max_final_occupancy": final_rates.amax(dim=0).tolist(),
        "all_quotas_satisfied_fraction": satisfied.count_nonzero().item() / runs,
        "max_final_deficit_per_run": (targets - final_rates).clamp_min(0).amax(dim=1).tolist(),
        "outside_regions_fraction_per_run": (1 - final_rates.sum(dim=1)).tolist(),
        "distance_per_run": distances.tolist(),
        "boundary_clip_fraction_per_run": (clipped_steps.double() / steps).tolist(),
        "multiplier_out_of_training_box_fraction_per_run": (out_of_box_steps.double() / steps).tolist(),
        "max_multipliers_per_run": max_multipliers.tolist(),
        "pending_dual_steps": steps % config.dual_epoch_length,
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": "Finite-run empirical metrics; no asymptotic guarantee or confidence interval.",
    }
    tensors = {"occupancy": occupation, "first_dual_mean": dual_mean, "first_positions": first_positions,
               "first_duals": first_duals, "occupancy_histogram": histogram}
    arrays = {"record_steps": record_steps, **{name: value.cpu().numpy() for name, value in tensors.items()}}
    return summary, arrays


def evaluate(checkpoint: str | Path, output: str | Path, *, steps=None, runs=None, seed=None,
             record_every=None, plots=True, device: str | torch.device = DEFAULT_DEVICE):
    device = resolve_device(device)
    saved = load_checkpoint(checkpoint)
    config = FourRegionConfig.from_dict(saved["config"])
    policy = make_policy(config).to(device)
    policy.load_state_dict(saved["policy"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config.to_dict())
    write_json(output / "source.json", {"checkpoint": str(Path(checkpoint).resolve()),
                                      "training_updates": saved["updates"]})
    summary, arrays = evaluate_policy(policy, config, steps=steps, runs=runs, seed=seed,
                                     record_every=record_every)
    write_json(output / "summary.json", summary)
    np.savez_compressed(output / "evaluation.npz", **arrays)
    if plots:
        from .monitoring_plots import plot_evaluation
        plot_evaluation(policy, config, summary, arrays, output)
    print(f"Final mean occupancy: {summary['mean_final_occupancy']}; "
          f"all-quota success: {summary['all_quotas_satisfied_fraction']:.1%}", flush=True)
    return summary
