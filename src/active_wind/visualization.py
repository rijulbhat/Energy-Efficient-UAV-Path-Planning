from pathlib import Path
import os

_cache_dir = Path(__file__).resolve().parents[3] / ".matplotlib"
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_dir))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_run(save_path, domain_x, domain_y, buildings, wind_field, trajectory, observations, goal, title, metrics):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 8))
    _plot_wind(ax, domain_x, domain_y, buildings, wind_field)

    if trajectory:
        xs = [point[0] for point in trajectory]
        ys = [point[1] for point in trajectory]
        ax.plot(xs, ys, color="tab:orange", linewidth=3.0, label="trajectory", zorder=4)
        ax.scatter(xs[0], ys[0], color="tab:green", s=70, label="start", zorder=5)
        ax.scatter(xs[-1], ys[-1], color="tab:orange", s=60, label="end", zorder=5)

    if observations:
        ox = [point[0] for point in observations]
        oy = [point[1] for point in observations]
        ax.scatter(ox, oy, color="white", edgecolor="black", s=28, label="wind samples", zorder=6)

    for xmin, ymin, xmax, ymax in buildings:
        ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="gray", zorder=3))

    ax.scatter(goal[0], goal[1], color="red", s=85, label="goal", zorder=6)
    ax.text(
        0.02,
        0.98,
        metrics,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9, "edgecolor": "0.7"},
        zorder=10,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(domain_x[0], domain_x[1])
    ax.set_ylim(domain_y[0], domain_y[1])
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(save_path, active_metrics, greedy_metrics):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    labels = ["energy", "steps", "samples"]
    active_values = [active_metrics["energy"], active_metrics["steps"], active_metrics["samples"]]
    greedy_values = [greedy_metrics["energy"], greedy_metrics["steps"], greedy_metrics["samples"]]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, greedy_values, width, label="greedy mean planner", color="tab:green")
    ax.bar(x + width / 2, active_values, width, label="active belief planner", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Prototype Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_wind(ax, domain_x, domain_y, buildings, wind_field, grid_points=20):
    grid_x = np.linspace(domain_x[0], domain_x[1], grid_points)
    grid_y = np.linspace(domain_y[0], domain_y[1], grid_points)
    X, Y = np.meshgrid(grid_x, grid_y)
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    M = np.zeros_like(X)

    for row in range(X.shape[0]):
        for col in range(X.shape[1]):
            x = X[row, col]
            y = Y[row, col]
            if _inside_building((x, y), buildings):
                U[row, col] = np.nan
                V[row, col] = np.nan
                M[row, col] = np.nan
                continue
            wind = wind_field.velocity_at(x, y)
            U[row, col] = wind[0]
            V[row, col] = wind[1]
            M[row, col] = np.linalg.norm(wind)

    ax.contourf(X, Y, M, levels=12, cmap="Blues", alpha=0.18)
    ax.quiver(X, Y, U, V, color="tab:cyan", alpha=0.75, angles="xy", scale_units="xy", scale=1.5, width=0.004)


def _inside_building(pos, buildings):
    x, y = pos
    for xmin, ymin, xmax, ymax in buildings:
        if xmin <= x <= xmax and ymin <= y <= ymax:
            return True
    return False
