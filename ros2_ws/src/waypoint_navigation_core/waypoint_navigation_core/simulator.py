"""Differential-drive simulation for trajectory tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .controller import ControllerConfig, TrajectoryTracker
from .geometry import wrap_angle
from .models import Pose2D, SimulationResult, Trajectory


@dataclass(frozen=True)
class SimulationConfig:
    """Simulation parameters."""

    dt: float = 0.02
    settle_time: float = 1.5


def _integrate_differential_drive(pose: Pose2D, v: float, omega: float, dt: float) -> Pose2D:
    # Midpoint integration is noticeably more stable than explicit Euler in tight turns.
    theta_mid = pose.theta + 0.5 * omega * dt
    x_next = pose.x + v * np.cos(theta_mid) * dt
    y_next = pose.y + v * np.sin(theta_mid) * dt
    theta_next = wrap_angle(pose.theta + omega * dt)
    return Pose2D(x=float(x_next), y=float(y_next), theta=float(theta_next))


def simulate_tracking(
    trajectory: Trajectory,
    initial_pose: Pose2D | None = None,
    controller: TrajectoryTracker | None = None,
    sim_config: SimulationConfig | None = None,
    controller_config: ControllerConfig | None = None,
) -> SimulationResult:
    """Simulate trajectory tracking and return logged states and metrics."""
    cfg = sim_config or SimulationConfig()
    if cfg.dt <= 0.0:
        raise ValueError("Simulation dt must be positive.")

    tracker = controller or TrajectoryTracker(config=controller_config)

    start = trajectory.points[0]
    pose = initial_pose or Pose2D(start.x, start.y, start.theta)

    sim_end_time = trajectory.duration + cfg.settle_time
    steps = int(np.ceil(sim_end_time / cfg.dt)) + 1

    time = np.zeros(steps, dtype=float)
    x = np.zeros(steps, dtype=float)
    y = np.zeros(steps, dtype=float)
    theta = np.zeros(steps, dtype=float)
    ref_x = np.zeros(steps, dtype=float)
    ref_y = np.zeros(steps, dtype=float)
    ref_theta = np.zeros(steps, dtype=float)
    cmd_v = np.zeros(steps, dtype=float)
    cmd_omega = np.zeros(steps, dtype=float)
    pos_error = np.zeros(steps, dtype=float)
    head_error = np.zeros(steps, dtype=float)

    for i in range(steps):
        t = i * cfg.dt
        ref = trajectory.sample(min(t, trajectory.duration))
        cmd, errors = tracker.compute_command(pose, ref)

        time[i] = t
        x[i] = pose.x
        y[i] = pose.y
        theta[i] = pose.theta
        ref_x[i] = ref.x
        ref_y[i] = ref.y
        ref_theta[i] = ref.theta
        cmd_v[i] = cmd.linear
        cmd_omega[i] = cmd.angular
        pos_error[i] = errors["position_error"]
        head_error[i] = abs(errors["e_theta"])

        pose = _integrate_differential_drive(pose, cmd.linear, cmd.angular, cfg.dt)

    metrics = {
        "rmse_position": float(np.sqrt(np.mean(pos_error**2))),
        "max_position_error": float(np.max(pos_error)),
        "final_position_error": float(pos_error[-1]),
        "mean_heading_error_rad": float(np.mean(head_error)),
        "max_heading_error_rad": float(np.max(head_error)),
    }

    return SimulationResult(
        time=time,
        x=x,
        y=y,
        theta=theta,
        ref_x=ref_x,
        ref_y=ref_y,
        ref_theta=ref_theta,
        cmd_v=cmd_v,
        cmd_omega=cmd_omega,
        position_error=pos_error,
        heading_error=head_error,
        metrics=metrics,
    )
