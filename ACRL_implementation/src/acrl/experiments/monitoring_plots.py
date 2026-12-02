"""Standalone plots analogous to ACRL Figures 5 and 6."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
from matplotlib.patches import Circle
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import torch

COLORS = ("tab:red", "tab:blue", "tab:green", "tab:orange")
NAMES = ("Red", "Blue", "Green", "Orange")


def _regions(ax, config):
    for center, color in zip(config.geometry.centers, ("red", "blue", "lime", "#ff8000")):
        rgb = np.asarray(to_rgb(color))
        ax.add_patch(Circle(center, config.geometry.radius, facecolor=(*(.25 + .75 * rgb), .5),
                            edgecolor=(*rgb, .5), linewidth=1.35, zorder=2))


def _save(fig, output, name):
    fig.savefig(Path(output) / f"{name}.png", dpi=160)
    fig.savefig(Path(output) / f"{name}.pdf")
    plt.close(fig)


@torch.inference_mode()
def plot_figure5(policy, config, arrays, output):
    policy.eval()
    size = config.geometry.size
    axis = np.linspace(0, size, 21)
    x, y = np.meshgrid(axis, axis)
    options = {"dtype": policy.dtype, "device": policy.device}
    states = torch.tensor(np.column_stack((x.ravel(), y.ravel())), **options)
    captions = (r"(a) Policy for $\lambda = [5, 0, 0, 0]$.", r"(b) Policy for $\lambda = [0, 5, 5, 0]$.",
                "(c) Occupation measure.")
    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix"}):
        fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.15))
        fig.subplots_adjust(left=.055, right=.985, bottom=.22, top=.94, wspace=.31)
        ticks = np.linspace(0, size, 6)
        for ax, caption in zip(axes, captions):
            ax.set(xlim=(0, size), ylim=(0, size), xticks=ticks, yticks=ticks, aspect="equal")
            ax.set_xlabel(caption, fontsize=12, labelpad=9)
            ax.tick_params(direction="in", top=True, right=True, length=8, width=.6,
                           color="0.4", labelsize=15, pad=5)
        for ax, multipliers in zip(axes[:2], ([5, 0, 0, 0], [0, 5, 5, 0])):
            actions = policy.deterministic_action(states, torch.tensor(multipliers, **options)).cpu().numpy()
            u, v = actions.T.reshape(2, *x.shape)
            # Use the same one-step displacement scale for both vector fields.
            ax.quiver(x, y, u, v, angles="xy", scale_units="xy",
                      scale=1 / config.geometry.time_step, color="0.625", width=.0035,
                      headwidth=5, headlength=6.5, headaxislength=5.2, minlength=0, zorder=1)
            _regions(ax, config)
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="minor", direction="in", top=True, right=True, length=4, color="0.4")
        hist = arrays["occupancy_histogram"]
        palette = LinearSegmentedColormap.from_list("occupation", ("white", "#0080ff", "magenta"))
        axes[2].imshow(hist.T / hist.sum(), origin="lower", extent=(0, size, 0, size),
                       cmap=palette, norm=PowerNorm(gamma=.6, vmin=0), interpolation="bicubic")
        _save(fig, output, "figure5_policy_occupancy")


def plot_evaluation(policy, config, summary, arrays, output):
    plot_figure5(policy, config, arrays, output)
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
