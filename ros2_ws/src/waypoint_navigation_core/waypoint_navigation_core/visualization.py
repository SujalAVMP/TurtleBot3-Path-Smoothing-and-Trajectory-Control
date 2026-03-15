"""Plot utilities for waypoint navigation runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .models import SimulationResult, Trajectory
from .obstacle_avoidance import CircularObstacle
from .path_smoothing import SmoothPath


def save_navigation_plots(
    waypoints: np.ndarray,
    smooth_path: SmoothPath,
    trajectory: Trajectory,
    simulation: SimulationResult,
    obstacles: list[CircularObstacle] | None = None,
    output_dir: str | Path = "outputs",
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    _, smooth_points = smooth_path.sample_by_parameter(num_samples=1200)
    traj_x = np.array([p.x for p in trajectory.points], dtype=float)
    traj_y = np.array([p.y for p in trajectory.points], dtype=float)
    traj_t = np.array([p.t for p in trajectory.points], dtype=float)
    traj_v = np.array([p.v for p in trajectory.points], dtype=float)
    traj_omega = np.array([p.omega for p in trajectory.points], dtype=float)

    files: dict[str, Path] = {}

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(waypoints[:, 0], waypoints[:, 1], "o--", label="Original waypoints", alpha=0.9)
    ax1.plot(smooth_points[:, 0], smooth_points[:, 1], "-", label="Smoothed path", linewidth=2.0)
    ax1.plot(traj_x, traj_y, ":", label="Sampled trajectory")
    ax1.plot(simulation.x, simulation.y, "-", label="Robot tracked path", linewidth=2.0)
    if obstacles:
        for obs in obstacles:
            circle = plt.Circle((obs.x, obs.y), obs.radius, color="tab:red", alpha=0.20)
            ax1.add_patch(circle)
        ax1.plot([], [], color="tab:red", linewidth=6, alpha=0.20, label="Obstacles")
    ax1.set_title("Path Smoothing and Trajectory Tracking")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.axis("equal")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    files["tracking_plot"] = output_path / "tracking_plot.png"
    fig1.tight_layout()
    fig1.savefig(files["tracking_plot"], dpi=180)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax2[0].plot(simulation.time, simulation.position_error, label="Position error [m]")
    ax2[0].set_ylabel("Position Error [m]")
    ax2[0].grid(True, alpha=0.3)
    ax2[0].legend()
    ax2[1].plot(simulation.time, simulation.heading_error, label="Heading error [rad]", color="tab:red")
    ax2[1].set_ylabel("Heading Error [rad]")
    ax2[1].set_xlabel("Time [s]")
    ax2[1].grid(True, alpha=0.3)
    ax2[1].legend()
    files["error_plot"] = output_path / "tracking_errors.png"
    fig2.tight_layout()
    fig2.savefig(files["error_plot"], dpi=180)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax3[0].plot(traj_t, traj_v, label="Reference linear velocity", linewidth=1.8)
    ax3[0].plot(simulation.time, simulation.cmd_v, label="Commanded linear velocity", alpha=0.8)
    ax3[0].set_ylabel("v [m/s]")
    ax3[0].grid(True, alpha=0.3)
    ax3[0].legend()
    ax3[1].plot(traj_t, traj_omega, label="Reference angular velocity", linewidth=1.8)
    ax3[1].plot(simulation.time, simulation.cmd_omega, label="Commanded angular velocity", alpha=0.8)
    ax3[1].set_ylabel("omega [rad/s]")
    ax3[1].set_xlabel("Time [s]")
    ax3[1].grid(True, alpha=0.3)
    ax3[1].legend()
    files["velocity_plot"] = output_path / "velocity_profiles.png"
    fig3.tight_layout()
    fig3.savefig(files["velocity_plot"], dpi=180)
    plt.close(fig3)

    return files
