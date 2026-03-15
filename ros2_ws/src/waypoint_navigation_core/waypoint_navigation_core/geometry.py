"""Geometry and validation helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle (scalar or array) to [-pi, pi).

    Uses the modulo identity: wrapped = (angle + pi) mod 2pi - pi.
    Works element-wise on numpy arrays.
    """
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _remove_consecutive_duplicates(points: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    if points.shape[0] <= 1:
        return points
    deltas = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], deltas > eps))
    return points[keep]


def as_waypoint_array(waypoints: Sequence[Sequence[float]]) -> np.ndarray:
    """Validate and normalize input waypoints into shape (N, 2)."""
    points = np.asarray(waypoints, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Waypoints must be a sequence of 2D points shaped (N, 2).")
    if points.shape[0] < 2:
        raise ValueError("At least two waypoints are required.")
    if not np.isfinite(points).all():
        raise ValueError("Waypoints must contain only finite numeric values.")

    points = _remove_consecutive_duplicates(points)
    if points.shape[0] < 2:
        raise ValueError("Waypoints collapse to less than two unique consecutive points.")
    return points


def cumulative_arc_length(points: np.ndarray) -> np.ndarray:
    """Return cumulative Euclidean arc length for a polyline."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")
    if points.shape[0] < 2:
        return np.array([0.0], dtype=float)

    ds = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(ds)))
