#!/usr/bin/env python3
"""Run the complete waypoint navigation pipeline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
CORE_PACKAGE_ROOT = PROJECT_ROOT / "ros2_ws" / "src" / "waypoint_navigation_core"
if str(CORE_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_PACKAGE_ROOT))

from waypoint_navigation_core.controller import ControllerConfig, TrajectoryTracker
from waypoint_navigation_core.models import Pose2D
from waypoint_navigation_core.obstacle_avoidance import (
    CircularObstacle,
    deform_waypoints_for_obstacles,
)
from waypoint_navigation_core.path_smoothing import generate_smooth_path
from waypoint_navigation_core.simulator import SimulationConfig, simulate_tracking
from waypoint_navigation_core.trajectory import (
    generate_time_parameterized_trajectory,
    trajectory_to_xyt,
)
from waypoint_navigation_core.visualization import save_navigation_plots


def _default_waypoints() -> np.ndarray:
    return np.array(
        [
            (0.0, 0.0),
            (1.0, 0.3),
            (2.2, 1.1),
            (3.0, 1.8),
            (3.6, 1.0),
            (4.4, 0.2),
            (5.0, -0.8),
            (6.0, -0.3),
            (7.2, 0.6),
        ],
        dtype=float,
    )


def _default_obstacles() -> list[CircularObstacle]:
    return [
        CircularObstacle(x=3.2, y=1.0, radius=0.40),
        CircularObstacle(x=5.2, y=-0.25, radius=0.35),
    ]


def _load_waypoints_csv(path: Path) -> np.ndarray:
    rows: list[tuple[float, float]] = []
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                raise ValueError(f"Invalid waypoint row (need x,y): {row}")
            rows.append((float(row[0]), float(row[1])))

    if len(rows) < 2:
        raise ValueError("Waypoint file must contain at least 2 points.")
    return np.asarray(rows, dtype=float)


def _save_trajectory_csv(path: Path, xyt: list[tuple[float, float, float]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "t"])
        for x, y, t in xyt:
            writer.writerow([f"{x:.6f}", f"{y:.6f}", f"{t:.6f}"])


def _parse_obstacle(raw: str) -> CircularObstacle:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid obstacle '{raw}'. Expected format: x,y,radius")
    x, y, radius = map(float, parts)
    if radius <= 0.0:
        raise ValueError(f"Invalid obstacle '{raw}'. radius must be positive.")
    return CircularObstacle(x=x, y=y, radius=radius)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waypoints-file", type=Path, default=None, help="CSV file with x,y waypoints")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output folder for plots/CSV")
    parser.add_argument("--profile", choices=["trapezoidal", "constant"], default="trapezoidal")
    parser.add_argument("--dt", type=float, default=0.05, help="Trajectory sample period [s]")
    parser.add_argument("--sim-dt", type=float, default=0.02, help="Simulation integration period [s]")
    parser.add_argument("--max-speed", type=float, default=0.7, help="Max linear speed [m/s]")
    parser.add_argument("--max-accel", type=float, default=0.9, help="Max linear acceleration [m/s^2]")
    parser.add_argument("--tension", type=float, default=0.15, help="Path spline tension in [0, 1)")
    parser.add_argument("--max-omega", type=float, default=2.5, help="Max angular velocity [rad/s] for curvature limiting")
    parser.add_argument(
        "--enable-obstacle-avoidance",
        action="store_true",
        help="Enable obstacle avoidance via waypoint deformation",
    )
    parser.add_argument(
        "--obstacle",
        action="append",
        default=[],
        help="Obstacle as x,y,radius. Can be repeated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original_waypoints = (
        _load_waypoints_csv(args.waypoints_file) if args.waypoints_file else _default_waypoints()
    )
    obstacles: list[CircularObstacle] = []
    if args.enable_obstacle_avoidance:
        obstacles = [_parse_obstacle(o) for o in args.obstacle] if args.obstacle else _default_obstacles()
        waypoints = deform_waypoints_for_obstacles(original_waypoints, obstacles)
    else:
        waypoints = original_waypoints

    smooth_path = generate_smooth_path(waypoints, tension=args.tension)
    trajectory = generate_time_parameterized_trajectory(
        path=smooth_path,
        dt=args.dt,
        max_speed=args.max_speed,
        max_accel=args.max_accel,
        profile=args.profile,
        path_sample_ds=0.01,
        max_omega=args.max_omega,
    )

    tracker = TrajectoryTracker(
        config=ControllerConfig(
            kx=2.2,
            ky=5.5,
            ktheta=3.2,
            max_linear_speed=args.max_speed + 0.2,
            max_angular_speed=3.2,
        )
    )
    start = trajectory.points[0]
    # Start with a small offset to make tracking performance observable.
    initial_pose = Pose2D(x=start.x - 0.25, y=start.y + 0.2, theta=start.theta - 0.2)
    sim_result = simulate_tracking(
        trajectory=trajectory,
        initial_pose=initial_pose,
        controller=tracker,
        sim_config=SimulationConfig(dt=args.sim_dt, settle_time=1.5),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_csv = args.output_dir / "trajectory_xyt.csv"
    _save_trajectory_csv(trajectory_csv, trajectory_to_xyt(trajectory))
    plot_files = save_navigation_plots(
        waypoints=waypoints,
        smooth_path=smooth_path,
        trajectory=trajectory,
        simulation=sim_result,
        obstacles=obstacles,
        output_dir=args.output_dir,
    )

    print("Waypoint navigation pipeline completed.")
    print(f"Trajectory duration: {trajectory.duration:.2f} s")
    print(f"Trajectory length:   {trajectory.total_length:.2f} m")
    print("Tracking metrics:")
    for key, value in sim_result.metrics.items():
        print(f"  {key}: {value:.4f}")
    print(f"Saved trajectory: {trajectory_csv}")
    if args.enable_obstacle_avoidance:
        print(f"Obstacle avoidance enabled with {len(obstacles)} obstacle(s).")
    for label, path in plot_files.items():
        print(f"Saved {label}: {path}")


if __name__ == "__main__":
    main()
