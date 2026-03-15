"""Data models shared across the navigation pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import wrap_angle


@dataclass(frozen=True)
class Pose2D:
    """Pose of a differential-drive robot in 2D."""

    x: float
    y: float
    theta: float


@dataclass(frozen=True)
class VelocityCommand:
    """Velocity command for differential drive."""

    linear: float
    angular: float


@dataclass(frozen=True)
class TrajectoryPoint:
    """Single time-parameterized reference sample."""

    t: float
    x: float
    y: float
    theta: float
    v: float
    omega: float
    s: float


class Trajectory:
    """Time-ordered trajectory with interpolation support."""

    points: list[TrajectoryPoint]
    _times: np.ndarray
    _x: np.ndarray
    _y: np.ndarray
    _theta_unwrapped: np.ndarray
    _v: np.ndarray
    _omega: np.ndarray
    _s: np.ndarray

    def __init__(self, points: list[TrajectoryPoint]) -> None:
        self.points = points
        if not self.points:
            raise ValueError("Trajectory cannot be empty.")

        self._times = np.array([p.t for p in self.points], dtype=float)
        self._x = np.array([p.x for p in self.points], dtype=float)
        self._y = np.array([p.y for p in self.points], dtype=float)
        theta = np.array([p.theta for p in self.points], dtype=float)
        self._theta_unwrapped = np.unwrap(theta)
        self._v = np.array([p.v for p in self.points], dtype=float)
        self._omega = np.array([p.omega for p in self.points], dtype=float)
        self._s = np.array([p.s for p in self.points], dtype=float)

        if not np.all(np.isfinite(self._times)):
            raise ValueError("Trajectory times contain non-finite values.")
        if np.any(np.diff(self._times) <= 0.0):
            raise ValueError("Trajectory times must be strictly increasing.")

    def __repr__(self) -> str:
        return f"Trajectory(points={self.points!r})"

    @property
    def duration(self) -> float:
        return float(self._times[-1])

    @property
    def total_length(self) -> float:
        return float(self._s[-1])

    @property
    def times(self) -> np.ndarray:
        return self._times.copy()

    def sample(self, t: float) -> TrajectoryPoint:
        """Interpolate trajectory state at arbitrary time."""
        if t <= self._times[0]:
            return self.points[0]
        if t >= self._times[-1]:
            return self.points[-1]

        x = float(np.interp(t, self._times, self._x))
        y = float(np.interp(t, self._times, self._y))
        theta = wrap_angle(float(np.interp(t, self._times, self._theta_unwrapped)))
        v = float(np.interp(t, self._times, self._v))
        omega = float(np.interp(t, self._times, self._omega))
        s = float(np.interp(t, self._times, self._s))
        return TrajectoryPoint(t=t, x=x, y=y, theta=theta, v=v, omega=omega, s=s)


@dataclass
class SimulationResult:
    """Logged states, references, commands, and summary metrics."""

    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    ref_x: np.ndarray
    ref_y: np.ndarray
    ref_theta: np.ndarray
    cmd_v: np.ndarray
    cmd_omega: np.ndarray
    position_error: np.ndarray
    heading_error: np.ndarray
    metrics: dict[str, float]
