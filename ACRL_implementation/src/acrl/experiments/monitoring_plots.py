"""Standalone plots analogous to ACRL Figures 5 and 6."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import torch

COLORS = ("tab:red", "tab:blue", "tab:green", "tab:orange")
NAMES = ("Red", "Blue", "Green", "Orange")


def _regions(ax, config):
    for center, color in zip(config.geometry.centers, COLORS):
        ax.add_patch(Circle(center, config.geometry.radius, facecolor=color, alpha=0.2, edgecolor=color))
    ax.set(xlim=(0, config.geometry.size), ylim=(0, config.geometry.size), xlabel="x", ylabel="y")
    ax.set_aspect("equal")


def _save(fig, output, name):
    fig.savefig(Path(output) / f"{name}.png", dpi=160)
    fig.savefig(Path(output) / f"{name}.pdf")
    plt.close(fig)


@torch.inference_mode()
def plot_evaluation(policy, config, summary, arrays, output):
    policy.eval()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    axis = np.linspace(0, config.geometry.size, 21)
    x, y = np.meshgrid(axis, axis)
    options = {"dtype": policy.dtype, "device": policy.device}
    states = torch.tensor(np.column_stack((x.ravel(), y.ravel())), **options)
    for ax, multipliers in zip(axes[:2], ([5.0, 0, 0, 0], [0, 5.0, 5.0, 0])):
        actions = policy.deterministic_action(states, torch.tensor(multipliers, **options)).cpu().numpy()
        _regions(ax, config)
        ax.quiver(x, y, actions[:, 0].reshape(x.shape), actions[:, 1].reshape(y.shape),
                  angles="xy", color="0.35")
        ax.set_title(f"Mean policy, lambda = {multipliers}", fontsize=10)
    hist = arrays["occupancy_histogram"]
    size = config.geometry.size
    im = axes[2].imshow(hist.T / hist.sum(), origin="lower", extent=(0, size, 0, size), cmap="viridis")
    axes[2].set(xlabel="x", ylabel="y", title="Occupancy pooled across evaluation runs")
    fig.colorbar(im, ax=axes[2], label="Fraction per bin", shrink=0.8)
    _save(fig, output, "figure5_policy_occupancy")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=True)
    times = arrays["record_steps"]
    tail_start = max(0, summary["steps_per_run"] - 10_000)
    tail = arrays["first_duals"][tail_start:]
    occupancy = arrays["occupancy"]
    for index, (name, color) in enumerate(zip(NAMES, COLORS)):
        axes[0].plot(times, arrays["first_dual_mean"][:, index], color=color, label=name)
        axes[1].plot(np.arange(tail_start, tail_start + len(tail)), tail[:, index], color=color)
        values = occupancy[:, :, index]
        axes[2].plot(times, values.mean(axis=0), color=color, label=name)
        axes[2].fill_between(times, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15)
        axes[2].axhline(config.targets[index], color=color, linestyle="--", linewidth=1)
    axes[0].set(title="Time-average multipliers (first run)", ylabel="Mean lambda")
    axes[1].set(title="Instantaneous multipliers (first run, last 10,000 steps)", ylabel="Lambda")
    axes[2].set(title=f"Occupancy: mean and min-max across {summary['runs']} runs; dashed targets",
                ylabel="Cumulative fraction", ylim=(0, 1))
    for ax in axes:
        ax.set_xlabel("Environment step")
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=4)
    _save(fig, output, "figure6_duals_quotas")
