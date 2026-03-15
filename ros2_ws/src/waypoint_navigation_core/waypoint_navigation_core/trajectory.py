"""Time-parameterized trajectory generation from a smooth path.

Converts a geometric ``SmoothPath`` into a time-stamped ``Trajectory`` by
assigning a velocity profile (trapezoidal or constant) along the arc length.
The trapezoidal profile respects both linear acceleration limits and
curvature-based angular-velocity limits so that the resulting commands are
physically feasible for a differential-drive robot.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .geometry import wrap_angle
from .models import Trajectory, TrajectoryPoint
from .path_smoothing import SmoothPath


VelocityProfile = Literal["trapezoidal", "constant"]


# ---------------------------------------------------------------------------
# Time-grid construction
# ---------------------------------------------------------------------------

def _build_time_grid(total_time: float, dt: float) -> np.ndarray:
    """Create a uniform time grid [0, dt, 2dt, ..., total_time]."""
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if total_time <= 0.0:
        return np.array([0.0], dtype=float)

    times = np.arange(0.0, total_time, dt, dtype=float)
    # Guarantee the final time is included exactly.
    if times.size == 0 or total_time - times[-1] > 1e-10:
        times = np.append(times, total_time)
    else:
        times[-1] = total_time
    return times


# ---------------------------------------------------------------------------
# Velocity profiles (fully vectorized -- no Python loops)
# ---------------------------------------------------------------------------

def _constant_speed_profile(
    total_length: float,
    times: np.ndarray,
    max_speed: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Constant-speed profile: v = max_speed until path end."""
    s = np.minimum(max_speed * times, total_length)
    v = np.full_like(times, max_speed, dtype=float)
    v[s >= total_length - 1e-10] = 0.0
    return s, v


def _trapezoidal_profile(
    total_length: float,
    times: np.ndarray,
    max_speed: float,
    max_accel: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Trapezoidal (accel-cruise-decel) velocity profile -- vectorized.

    If the path is too short to reach ``max_speed``, a triangular profile
    (accel-decel only, no cruise phase) is used automatically.
    """
    if max_accel <= 0.0:
        raise ValueError("max_accel must be positive for trapezoidal profile.")

    t_accel = max_speed / max_accel
    d_accel = 0.5 * max_accel * t_accel ** 2

    if 2.0 * d_accel >= total_length:
        # --- Triangular profile (path too short for cruise phase) ---
        t_accel = math.sqrt(total_length / max_accel)
        t_total = 2.0 * t_accel

        accel_mask = times <= t_accel
        decel_mask = ~accel_mask

        remaining = np.maximum(0.0, t_total - times)

        s = np.where(
            accel_mask,
            0.5 * max_accel * times ** 2,
            total_length - 0.5 * max_accel * remaining ** 2,
        )
        v = np.where(accel_mask, max_accel * times, max_accel * remaining)
    else:
        # --- Full trapezoidal profile ---
        d_cruise = total_length - 2.0 * d_accel
        t_cruise = d_cruise / max_speed
        t1 = t_accel
        t2 = t_accel + t_cruise

        phase_accel = times <= t1
        phase_cruise = (~phase_accel) & (times <= t2)
        phase_decel = ~(phase_accel | phase_cruise)

        tau_cruise = times - t1
        tau_decel = times - t2

        s = np.where(
            phase_accel,
            0.5 * max_accel * times ** 2,
            np.where(
                phase_cruise,
                d_accel + max_speed * tau_cruise,
                d_accel + d_cruise + max_speed * tau_decel - 0.5 * max_accel * tau_decel ** 2,
            ),
        )
        v = np.where(
            phase_accel,
            max_accel * times,
            np.where(
                phase_cruise,
                max_speed,
                np.maximum(0.0, max_speed - max_accel * tau_decel),
            ),
        )

    s = np.clip(s, 0.0, total_length)
    v[s >= total_length - 1e-10] = 0.0
    return s, v


# ---------------------------------------------------------------------------
# Total-time computation
# ---------------------------------------------------------------------------

def _compute_total_time(
    total_length: float,
    profile: VelocityProfile,
    max_speed: float,
    max_accel: float,
) -> float:
    """Compute the total trajectory duration for a given velocity profile."""
    if total_length <= 0.0:
        return 0.0
    if max_speed <= 0.0:
        raise ValueError("max_speed must be positive.")

    if profile == "constant":
        return total_length / max_speed

    if profile != "trapezoidal":
        raise ValueError("profile must be 'trapezoidal' or 'constant'.")
    if max_accel <= 0.0:
        raise ValueError("max_accel must be positive for trapezoidal profile.")

    t_accel = max_speed / max_accel
    d_accel = 0.5 * max_accel * t_accel ** 2
    if 2.0 * d_accel >= total_length:
        return 2.0 * math.sqrt(total_length / max_accel)
    d_cruise = total_length - 2.0 * d_accel
    t_cruise = d_cruise / max_speed
    return 2.0 * t_accel + t_cruise


# ---------------------------------------------------------------------------
# Curvature-aware speed ceiling
# ---------------------------------------------------------------------------

def _curvature_limited_speed(
    curvature: np.ndarray,
    max_speed: float,
    max_omega: float,
) -> np.ndarray:
    """Return per-sample speed ceiling so that |v * kappa| <= max_omega.

    At locations with high curvature the robot must slow down; otherwise
    the required angular velocity would exceed the platform's limits.

    Formula:  v_max(s) = min(max_speed,  max_omega / |kappa(s)|)
    """
    abs_kappa = np.abs(curvature)
    # Use safe division to avoid RuntimeWarning on zero curvature.
    safe_kappa = np.where(abs_kappa > 1e-6, abs_kappa, 1.0)
    speed_limit = np.where(
        abs_kappa > 1e-6,
        max_omega / safe_kappa,
        max_speed,
    )
    return np.minimum(speed_limit, max_speed)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_time_parameterized_trajectory(
    path: SmoothPath,
    dt: float = 0.05,
    max_speed: float = 0.6,
    max_accel: float = 0.8,
    profile: VelocityProfile = "trapezoidal",
    path_sample_ds: float = 0.01,
    max_omega: float = 2.5,
) -> Trajectory:
    """Generate a time-parameterized trajectory from a smooth path.

    Steps:
        1. Sample the path uniformly by arc length.
        2. Compute heading and curvature at every sample.
        3. Limit the cruise speed to respect ``max_omega`` at each curvature.
        4. Build a velocity profile (trapezoidal or constant) using the
           effective max speed (which may be lower than ``max_speed`` in
           high-curvature sections).
        5. Map s(t) back to (x, y, theta, v, omega).

    Args:
        path: The smooth geometric path to follow.
        dt: Trajectory sample period [s].
        max_speed: Maximum desired linear speed [m/s].
        max_accel: Maximum linear acceleration [m/s^2] (trapezoidal only).
        profile: ``"trapezoidal"`` or ``"constant"``.
        path_sample_ds: Spatial resolution for the geometric path [m].
        max_omega: Maximum angular velocity [rad/s].  Used to slow down in
                   tight curves so that ``|v * curvature| <= max_omega``.

    Returns:
        A ``Trajectory`` of ``TrajectoryPoint(t, x, y, theta, v, omega, s)``.
    """
    if path_sample_ds <= 0.0:
        raise ValueError("path_sample_ds must be positive.")
    if max_speed <= 0.0:
        raise ValueError("max_speed must be positive.")
    if max_omega <= 0.0:
        raise ValueError("max_omega must be positive.")

    # 1. Dense geometric sampling by arc length
    s_geom, u_geom, pts_geom = path.sample_by_arc_length(ds=path_sample_ds)
    heading_geom, curvature_geom = path.heading_and_curvature(u_geom)
    heading_unwrapped = np.unwrap(heading_geom)
    total_length = float(s_geom[-1])

    # 2. Curvature-limited speed ceiling (per geometric sample)
    speed_ceiling_geom = _curvature_limited_speed(curvature_geom, max_speed, max_omega)

    # 3. Build the trapezoidal/constant profile at the nominal max_speed.
    #    Then clamp per-sample speeds to the curvature ceiling.  This lets
    #    the robot cruise at full speed on straight sections and only slow
    #    down where curvature demands it.
    total_time = _compute_total_time(
        total_length=total_length,
        profile=profile,
        max_speed=max_speed,
        max_accel=max_accel,
    )
    times = _build_time_grid(total_time, dt=dt)

    if profile == "constant":
        s_samples, v_samples = _constant_speed_profile(
            total_length, times, max_speed=max_speed
        )
    elif profile == "trapezoidal":
        s_samples, v_samples = _trapezoidal_profile(
            total_length, times, max_speed=max_speed, max_accel=max_accel
        )
    else:
        raise ValueError("profile must be 'trapezoidal' or 'constant'.")

    # 4. Map s(t) -> (x, y, theta, kappa, omega) and apply per-sample
    #    curvature speed clamping.
    x_samples = np.interp(s_samples, s_geom, pts_geom[:, 0])
    y_samples = np.interp(s_samples, s_geom, pts_geom[:, 1])
    theta_samples = np.interp(s_samples, s_geom, heading_unwrapped)
    kappa_samples = np.interp(s_samples, s_geom, curvature_geom)

    # Interpolate the curvature speed ceiling to the trajectory time grid
    speed_ceiling_samples = np.interp(s_samples, s_geom, speed_ceiling_geom)
    v_samples = np.minimum(v_samples, speed_ceiling_samples)

    omega_samples = v_samples * kappa_samples

    # Vectorized angle wrapping (no Python loop)
    theta_samples = wrap_angle(theta_samples)

    # Ensure trajectory ends at rest
    if times.size > 0:
        v_samples[-1] = 0.0
        omega_samples[-1] = 0.0

    points = [
        TrajectoryPoint(
            t=float(t),
            x=float(x),
            y=float(y),
            theta=float(theta),
            v=float(v),
            omega=float(omega),
            s=float(s),
        )
        for t, x, y, theta, v, omega, s in zip(
            times, x_samples, y_samples, theta_samples, v_samples, omega_samples, s_samples
        )
    ]
    return Trajectory(points=points)


def trajectory_to_xyt(trajectory: Trajectory) -> list[tuple[float, float, float]]:
    """Return trajectory samples as [(x, y, t), ...]."""
    return [(p.x, p.y, p.t) for p in trajectory.points]
