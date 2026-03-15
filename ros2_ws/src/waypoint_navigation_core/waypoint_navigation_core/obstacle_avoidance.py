"""Obstacle avoidance via elastic-band waypoint deformation.

The approach is inspired by the *Elastic Band* planner (Quinlan & Khatib,
1993):  intermediate waypoints are iteratively shifted by three gradient
terms -- smoothness, anchor, and obstacle repulsion -- until a collision-free
path is obtained (or the iteration budget is exhausted).

Only **intermediate** waypoints are moved; the start and goal are fixed.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .geometry import as_waypoint_array

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CircularObstacle:
    """Simple circular obstacle model in 2D.

    Attributes:
        x: Centre x-coordinate [m].
        y: Centre y-coordinate [m].
        radius: Obstacle radius [m].  Must be positive.
    """

    x: float
    y: float
    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError(f"Obstacle radius must be positive, got {self.radius}.")


def check_waypoint_clearance(
    waypoints: np.ndarray,
    obstacles: Sequence[CircularObstacle],
    safety_margin: float = 0.0,
) -> list[tuple[int, float, CircularObstacle]]:
    """Check whether any waypoint violates obstacle clearance.

    Returns a list of (waypoint_index, clearance, obstacle) tuples for every
    waypoint that is closer than ``obstacle.radius + safety_margin`` to an
    obstacle centre.  An empty list means all waypoints are safe.
    """
    violations: list[tuple[int, float, CircularObstacle]] = []
    for i in range(len(waypoints)):
        for obs in obstacles:
            center = np.array([obs.x, obs.y], dtype=float)
            dist = float(np.linalg.norm(waypoints[i] - center))
            required = obs.radius + safety_margin
            if dist < required:
                violations.append((i, dist - obs.radius, obs))
    return violations


def deform_waypoints_for_obstacles(
    waypoints: Sequence[Sequence[float]],
    obstacles: Sequence[CircularObstacle],
    safety_margin: float = 0.20,
    influence_distance: float = 1.0,
    smooth_weight: float = 0.25,
    anchor_weight: float = 0.08,
    repulsion_weight: float = 0.20,
    step_size: float = 0.12,
    iterations: int = 140,
) -> np.ndarray:
    """Deform intermediate waypoints away from circular obstacles.

    This is an elastic-band style optimization over waypoint positions.
    Three gradient terms act on each interior waypoint per iteration:

    1. **Smoothness** (Laplacian): pulls each point toward the midpoint of
       its neighbours, keeping the path locally straight.
    2. **Anchor**: pulls each point back toward its original position so that
       the deformed path does not drift arbitrarily far from the global plan.
    3. **Repulsion**: pushes each point away from nearby obstacles with a
       force that grows quadratically as the point approaches the obstacle
       boundary + safety margin.

    Endpoints remain fixed.

    After deformation a clearance check is performed and a warning is issued
    if any waypoint still violates the safety margin.

    Args:
        waypoints: Input waypoints, shape (N, 2).
        obstacles: Circular obstacles to avoid.
        safety_margin: Extra buffer distance beyond obstacle radius [m].
        influence_distance: Distance beyond (radius + margin) at which
            repulsion begins [m].
        smooth_weight: Weight of the Laplacian smoothness term.
        anchor_weight: Weight of the anchor-to-original term.
        repulsion_weight: Weight of obstacle repulsion.
        step_size: Gradient descent step size per iteration.
        iterations: Number of optimization iterations.

    Returns:
        Deformed waypoints as an (N, 2) array.
    """
    pts = as_waypoint_array(waypoints).copy()
    if not obstacles:
        return pts
    if influence_distance <= 0.0:
        raise ValueError("influence_distance must be positive.")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive.")
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    original = pts.copy()

    for _ in range(iterations):
        gradients = np.zeros_like(pts)
        for i in range(1, len(pts) - 1):
            p = pts[i]

            # Smoothness term: discrete Laplacian of the polyline.
            laplacian = (pts[i - 1] + pts[i + 1]) - 2.0 * p
            gradients[i] += smooth_weight * laplacian

            # Anchor term: resist drift from the original global plan.
            gradients[i] += anchor_weight * (original[i] - p)

            # Repulsive term: push waypoints away from obstacles.
            for obs in obstacles:
                center = np.array([obs.x, obs.y], dtype=float)
                vec = p - center
                dist = float(np.linalg.norm(vec))
                min_safe = obs.radius + safety_margin
                influence = min_safe + influence_distance
                if dist >= influence:
                    continue

                if dist < 1e-9:
                    # If coincident with obstacle centre, push along path normal.
                    tangent = pts[i + 1] - pts[i - 1]
                    tangent_norm = float(np.linalg.norm(tangent))
                    if tangent_norm < 1e-9:
                        direction = np.array([0.0, 1.0], dtype=float)
                    else:
                        t = tangent / tangent_norm
                        direction = np.array([-t[1], t[0]], dtype=float)
                    dist = 1e-9
                else:
                    direction = vec / dist

                strength = repulsion_weight * (influence - dist) ** 2
                gradients[i] += strength * direction

        pts[1:-1] += step_size * gradients[1:-1]

    # --- Post-deformation clearance check ---
    violations = check_waypoint_clearance(pts, obstacles, safety_margin)
    if violations:
        indices = sorted({v[0] for v in violations})
        warnings.warn(
            f"After {iterations} iterations, waypoint(s) {indices} still "
            f"violate safety margin.  Consider increasing iterations or "
            f"repulsion_weight.",
            stacklevel=2,
        )

    return pts
