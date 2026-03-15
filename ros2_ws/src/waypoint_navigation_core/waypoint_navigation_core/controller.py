"""Trajectory tracking controller for a differential-drive robot.

Implements a *nonlinear pose-error feedback controller* with trajectory
feedforward, inspired by the Kanayama (1990) tracking law but modified so
that lateral and heading corrections remain active even when the reference
speed is zero (important for settling to the final pose).

Control Law
-----------
Given the pose error expressed in the **robot body frame**:

    e_x =  cos(theta) * dx + sin(theta) * dy      (longitudinal)
    e_y = -sin(theta) * dx + cos(theta) * dy       (lateral)
    e_theta = theta_ref - theta                     (heading)

where  dx = x_ref - x,  dy = y_ref - y.

The commanded velocities are:

    v_cmd     = v_ref * cos(e_theta)  +  kx * e_x
    omega_cmd = omega_ref  +  ky * e_y  +  ktheta * sin(e_theta)

This differs from the classical Kanayama law (which multiplies ky and
ktheta terms by v_ref) in that the feedback terms are *speed-independent*.
The advantage is stable convergence at low/zero reference speed (e.g. the
robot continues to correct lateral offset even when stopped).  The trade-off
is that gain tuning is slightly more sensitive at high speeds.

References
----------
- Kanayama, Y. et al., "A stable tracking control method for an autonomous
  mobile robot", Proc. IEEE ICRA, 1990.
- Siciliano, B. et al., "Robotics: Modelling, Planning and Control",
  Springer, 2009, Ch. 11.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import wrap_angle
from .models import Pose2D, TrajectoryPoint, VelocityCommand


@dataclass(frozen=True)
class ControllerConfig:
    """Tuning gains and command limits for nonlinear trajectory tracking.

    Attributes:
        kx: Longitudinal error gain (drives the robot forward/backward to
            close the along-track distance).
        ky: Lateral error gain (steers the robot sideways to close the
            cross-track distance).
        ktheta: Heading error gain (corrects orientation misalignment).
        max_linear_speed: Saturation limit for |v_cmd|  [m/s].
        max_angular_speed: Saturation limit for |omega_cmd|  [rad/s].
    """

    kx: float = 2.0
    ky: float = 5.0
    ktheta: float = 3.0
    max_linear_speed: float = 0.9
    max_angular_speed: float = 3.0

    def __post_init__(self) -> None:
        if self.kx < 0 or self.ky < 0 or self.ktheta < 0:
            raise ValueError("Controller gains must be non-negative.")
        if self.max_linear_speed <= 0 or self.max_angular_speed <= 0:
            raise ValueError("Speed limits must be positive.")


class TrajectoryTracker:
    """Nonlinear pose tracking controller with trajectory feedforward.

    Usage::

        tracker = TrajectoryTracker(ControllerConfig(kx=2.2, ky=5.5, ktheta=3.2))
        cmd, errors = tracker.compute_command(current_pose, reference_point)
        # cmd.linear  -> linear velocity  [m/s]
        # cmd.angular -> angular velocity [rad/s]
    """

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()

    def compute_command(
        self,
        current_pose: Pose2D,
        reference: TrajectoryPoint,
    ) -> tuple[VelocityCommand, dict[str, float]]:
        """Compute velocity command given current pose and reference.

        Returns:
            A tuple of (VelocityCommand, error_dict).  The error dict
            contains ``e_x``, ``e_y``, ``e_theta``, and ``position_error``
            for logging / debugging.
        """
        # --- Pose error in world frame ---
        dx = reference.x - current_pose.x
        dy = reference.y - current_pose.y

        # --- Transform to robot body frame ---
        c = np.cos(current_pose.theta)
        s = np.sin(current_pose.theta)
        e_x = c * dx + s * dy          # longitudinal (along robot heading)
        e_y = -s * dx + c * dy         # lateral (perpendicular to heading)
        e_theta = wrap_angle(reference.theta - current_pose.theta)

        # --- Control law (feedforward + feedback) ---
        v_cmd = reference.v * np.cos(e_theta) + self.config.kx * e_x
        omega_cmd = (
            reference.omega
            + self.config.ky * e_y
            + self.config.ktheta * np.sin(e_theta)
        )

        # --- Saturation (enforce actuator limits) ---
        v_cmd = float(
            np.clip(v_cmd, -self.config.max_linear_speed, self.config.max_linear_speed)
        )
        omega_cmd = float(
            np.clip(omega_cmd, -self.config.max_angular_speed, self.config.max_angular_speed)
        )

        command = VelocityCommand(linear=v_cmd, angular=omega_cmd)
        errors = {
            "e_x": float(e_x),
            "e_y": float(e_y),
            "e_theta": float(e_theta),
            "position_error": float(np.hypot(dx, dy)),
        }
        return command, errors
