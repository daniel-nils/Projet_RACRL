"""Compare a learned policy at fixed multiplier vectors with paired trajectories."""

import json
from pathlib import Path

import torch

from ..environments.four_region import TensorFourRegionDynamics
from .four_region_config import FourRegionConfig
from .monitoring_policy import make_policy
from .monitoring_runner import DEFAULT_DEVICE, load_checkpoint, resolve_device


@torch.inference_mode()
def probe_policy(policy, config: FourRegionConfig, *, steps: int, runs: int, seed: int):
    if steps < 1 or runs < 1 or not 0 <= seed < 2**32:
        raise ValueError("Steps and runs must be positive and seed must lie in [0, 2**32).")
    device = policy.device
    generator = torch.Generator(device=device).manual_seed(seed)
    tensor_options = {"device": device, "dtype": policy.dtype}
    regions = ("red", "blue", "green", "orange")
    names = ("zero", *regions, "blue_green")
    basis = torch.eye(4, **tensor_options) * config.multiplier_upper
    weights = torch.cat((torch.zeros((1, 4), **tensor_options), basis, basis[1:3].sum(dim=0, keepdim=True)))
    multipliers = weights[:, None, :].expand(-1, runs, -1)
    dynamics = TensorFourRegionDynamics(config.geometry, device)
    positions = torch.rand((runs, 2), dtype=torch.float64, device=device, generator=generator)
    positions = (positions * config.geometry.size).expand(len(names), -1, -1)
    counts = torch.zeros((len(names), runs, 4), dtype=torch.int64, device=device)
    valid = torch.ones((), dtype=torch.bool, device=device)
    policy.eval()
    std = policy.log_std.exp()
    for _ in range(steps):
        counts += dynamics.occupancy(positions)
        noise = torch.randn((runs, 2), generator=generator, **tensor_options)
        actions = policy(positions.to(policy.dtype), multipliers) + std * noise
        proposal = dynamics.propose(positions, actions)
        valid &= proposal.isfinite().all()
        positions = dynamics.project(proposal)
    if not valid.item():
        raise FloatingPointError("Nonfinite position proposal during probe.")

    occupancy = (counts.sum(dim=1).double() / (runs * steps)).tolist()
    visited = ((counts > 0).sum(dim=1).double() / runs).tolist()
    return {"steps_per_run": steps, "runs_per_case": runs, "seed": seed, "device": str(device),
            "region_order": list(regions),
            "cases": {name: {"multipliers": vector, "mean_occupancy": rates, "fraction_visiting": hits}
                      for name, vector, rates, hits in zip(names, weights.tolist(), occupancy, visited)}}


def probe_checkpoint(checkpoint, output, *, steps: int, runs: int, seed=None, device=DEFAULT_DEVICE):
    device = resolve_device(device)
    saved = load_checkpoint(checkpoint)
    config = FourRegionConfig.from_dict(saved["config"])
    torch.set_num_threads(config.threads)
    policy = make_policy(config).to(device)
    policy.load_state_dict(saved["policy"])
    summary = probe_policy(policy, config, steps=steps, runs=runs, seed=config.eval_seed if seed is None else seed)
    summary.update(checkpoint=str(Path(checkpoint).resolve()), training_updates=saved["updates"])
    with Path(output).open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
