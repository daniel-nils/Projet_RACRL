"""Command-line entry point for the four-region ACRL reconstruction."""

import argparse
from dataclasses import replace
from pathlib import Path

from ..environments import FourRegionEnvironment
from .four_region_config import POLICY_KINDS, FourRegionConfig
from .monitoring_policy import make_policy
from .monitoring_probe import probe_checkpoint
from .monitoring_runner import DEFAULT_DEVICE, evaluate, load_checkpoint, train


def build_environment(config: FourRegionConfig | None = None) -> FourRegionEnvironment:
    config = config or FourRegionConfig()
    return FourRegionEnvironment(config.geometry, seed=config.seed)


def build_policy(config: FourRegionConfig | None = None):
    return make_policy(config or FourRegionConfig())


def run(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Four-region ACRL experiment.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "run"):
        command = commands.add_parser(name, help="Train" if name == "train" else "Train, then evaluate and plot")
        command.add_argument("--config", type=Path)
        command.add_argument("--output", type=Path, required=True, help="New output directory; existing directories are refused")
        command.add_argument("--iterations", type=int, help="Total training iterations, including resumed updates")
        command.add_argument("--batch-size", type=int, help="Independent training rollouts per optimizer update")
        command.add_argument("--horizon", type=int, help="Training rollout length")
        command.add_argument("--policy-kind", choices=POLICY_KINDS, help="Override the configured policy architecture")
        command.add_argument("--relative-multipliers", action=argparse.BooleanOptionalAction, default=None,
                             help="Normalize policy inputs by their largest multiplier (default for new runs)")
        command.add_argument("--seed", type=int, help="Training seed")
        command.add_argument("--checkpoint-every", type=int, help="Optimizer updates between checkpoints")
        command.add_argument("--log-every", type=int, help="Optimizer updates between log rows")
        command.add_argument("--priority-sampling-fraction", type=float,
                             help="Fraction of multiplier draws with a single active region")
        command.add_argument("--persistence-baseline", action=argparse.BooleanOptionalAction, default=None,
                             help="Subtract the return from keeping the current occupancy (enabled by default for new runs)")
        command.add_argument("--resume", type=Path, help="Checkpoint to resume into a NEW output directory")
        if name == "run":
            command.add_argument("--eval-steps", type=int)
            command.add_argument("--eval-runs", type=int)
            command.add_argument("--no-plots", action="store_true")
    command = commands.add_parser("evaluate", help="Evaluate an existing checkpoint without training")
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--steps", type=int)
    command.add_argument("--runs", type=int)
    command.add_argument("--seed", type=int)
    command.add_argument("--record-every", type=int)
    command.add_argument("--no-plots", action="store_true")
    command = commands.add_parser("probe", help="Measure policy response to fixed multipliers")
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True, help="New JSON file")
    command.add_argument("--steps", type=int, default=2000)
    command.add_argument("--runs", type=int, default=128, help="Independent trajectories per multiplier vector")
    command.add_argument("--seed", type=int, help="Defaults to the evaluation seed in the checkpoint")
    for command in commands.choices.values():
        command.add_argument("--device", default=DEFAULT_DEVICE,
                             help="Compute device (default: %(default)s). Accepts cpu, cuda or cuda:N.")
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            evaluate(args.checkpoint, args.output, steps=args.steps, runs=args.runs, seed=args.seed,
                     record_every=args.record_every, plots=not args.no_plots, device=args.device)
            return
        if args.command == "probe":
            probe_checkpoint(args.checkpoint, args.output, steps=args.steps, runs=args.runs,
                             seed=args.seed, device=args.device)
            return
        if args.config and args.resume:
            parser.error("Use --resume without --config; settings come from the checkpoint.")
        config = (FourRegionConfig.from_dict(load_checkpoint(args.resume)["config"]) if args.resume else
                  FourRegionConfig.load(args.config) if args.config else FourRegionConfig())
        overrides = {name: getattr(args, name) for name in
                     ("iterations", "batch_size", "horizon", "policy_kind", "relative_multipliers",
                      "seed", "checkpoint_every", "log_every",
                      "priority_sampling_fraction", "persistence_baseline")
                     if getattr(args, name) is not None}
        config = replace(config, **overrides)
        if args.command == "run":
            for value in (args.eval_steps, args.eval_runs):
                if value is not None and value < 1:
                    parser.error("Evaluation steps and runs must be positive.")
        checkpoint = train(config, args.output, resume=args.resume, device=args.device)
        if args.command == "run":
            evaluate(checkpoint, args.output / "evaluation", steps=args.eval_steps, runs=args.eval_runs,
                     plots=not args.no_plots, device=args.device)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    run()
