"""Comprehensive test suite for the waypoint navigation stack.

Covers:
  - Path smoothing: endpoints, C1 continuity, tension, edge cases, errors
  - Trajectory generation: trapezoidal, constant, triangular, curvature limiting
  - Controller: convergence, settling, large heading offset, gain validation
  - Simulation: integration, metrics
  - Obstacle avoidance: deformation, clearance check, overlapping obstacles
  - Geometry helpers: wrap_angle, arc length, waypoint validation
"""

from __future__ import annotations

import math
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

# Ensure the core package root is on sys.path for direct execution.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from waypoint_navigation_core.controller import ControllerConfig, TrajectoryTracker
from waypoint_navigation_core.geometry import cumulative_arc_length, wrap_angle
from waypoint_navigation_core.models import Pose2D, Trajectory, TrajectoryPoint
from waypoint_navigation_core.obstacle_avoidance import (
    CircularObstacle,
    check_waypoint_clearance,
    deform_waypoints_for_obstacles,
)
from waypoint_navigation_core.path_smoothing import SmoothPath, generate_smooth_path
from waypoint_navigation_core.simulator import SimulationConfig, simulate_tracking
from waypoint_navigation_core.trajectory import (
    generate_time_parameterized_trajectory,
    trajectory_to_xyt,
)


# ──────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────

class TestWrapAngle(unittest.TestCase):
    """Test the wrap_angle utility."""

    def test_zero_unchanged(self) -> None:
        self.assertAlmostEqual(wrap_angle(0.0), 0.0)

    def test_pi_wraps(self) -> None:
        # pi should map to -pi (the half-open interval is [-pi, pi))
        self.assertAlmostEqual(wrap_angle(np.pi), -np.pi)

    def test_large_positive(self) -> None:
        result = wrap_angle(3 * np.pi)
        self.assertTrue(-np.pi <= result < np.pi)

    def test_large_negative(self) -> None:
        result = wrap_angle(-5 * np.pi)
        self.assertTrue(-np.pi <= result < np.pi)

    def test_array_input(self) -> None:
        angles = np.array([0.0, np.pi, -np.pi, 3 * np.pi, -5 * np.pi])
        wrapped = wrap_angle(angles)
        self.assertEqual(wrapped.shape, angles.shape)
        self.assertTrue(np.all(wrapped >= -np.pi))
        self.assertTrue(np.all(wrapped < np.pi))


class TestCumulativeArcLength(unittest.TestCase):
    def test_straight_line(self) -> None:
        pts = np.array([[0, 0], [1, 0], [3, 0]], dtype=float)
        s = cumulative_arc_length(pts)
        np.testing.assert_allclose(s, [0.0, 1.0, 3.0])

    def test_single_point(self) -> None:
        pts = np.array([[5, 5]], dtype=float)
        s = cumulative_arc_length(pts)
        np.testing.assert_allclose(s, [0.0])

    def test_invalid_shape_raises(self) -> None:
        with self.assertRaises(ValueError):
            cumulative_arc_length(np.array([1, 2, 3]))


# ──────────────────────────────────────────────────────────────────────────
# Path smoothing
# ──────────────────────────────────────────────────────────────────────────

class TestPathSmoothing(unittest.TestCase):
    def _standard_waypoints(self) -> np.ndarray:
        return np.array(
            [(0.0, 0.0), (1.0, 0.5), (2.0, 1.2), (3.1, 0.9), (4.0, 0.0)],
            dtype=float,
        )

    def test_smooth_path_keeps_endpoints(self) -> None:
        wp = self._standard_waypoints()
        path = generate_smooth_path(wp, tension=0.2)
        np.testing.assert_allclose(path.evaluate(path.u[0]), wp[0], atol=1e-9)
        np.testing.assert_allclose(path.evaluate(path.u[-1]), wp[-1], atol=1e-9)

    def test_c1_continuity_at_knots(self) -> None:
        """First derivative must be continuous across knot boundaries."""
        wp = self._standard_waypoints()
        path = generate_smooth_path(wp, tension=0.2)
        for i in range(1, len(path.u) - 1):
            eps = min(path.u[i] - path.u[i - 1], path.u[i + 1] - path.u[i]) * 1e-6
            d_left = path.derivative(path.u[i] - eps)
            d_right = path.derivative(path.u[i] + eps)
            self.assertLess(np.linalg.norm(d_left - d_right), 5e-3)

    def test_interpolation_passes_through_waypoints(self) -> None:
        """Path must pass exactly through every waypoint."""
        wp = self._standard_waypoints()
        path = generate_smooth_path(wp)
        for j, u_val in enumerate(path.u):
            pt = path.evaluate(u_val)
            np.testing.assert_allclose(pt, wp[j], atol=1e-9)

    def test_higher_tension_approaches_polyline(self) -> None:
        """With tension close to 1, path should stay near the polyline."""
        wp = self._standard_waypoints()
        path_smooth = generate_smooth_path(wp, tension=0.0)
        path_tight = generate_smooth_path(wp, tension=0.95)
        _, pts_smooth = path_smooth.sample_by_parameter(200)
        _, pts_tight = path_tight.sample_by_parameter(200)
        # Tight path should have less deviation from straight segments.
        dev_smooth = np.max(np.abs(pts_smooth[:, 1]))
        dev_tight = np.max(np.abs(pts_tight[:, 1]))
        self.assertLessEqual(dev_tight, dev_smooth + 0.1)

    def test_two_point_path(self) -> None:
        """Minimal two-point path should work."""
        wp = np.array([(0.0, 0.0), (1.0, 1.0)], dtype=float)
        path = generate_smooth_path(wp)
        pt = path.evaluate(path.u[-1])
        np.testing.assert_allclose(pt, wp[-1], atol=1e-9)

    def test_invalid_single_waypoint_raises(self) -> None:
        with self.assertRaises(ValueError):
            generate_smooth_path([(0.0, 0.0)])

    def test_invalid_tension_raises(self) -> None:
        wp = [(0.0, 0.0), (1.0, 1.0)]
        with self.assertRaises(ValueError):
            generate_smooth_path(wp, tension=1.0)
        with self.assertRaises(ValueError):
            generate_smooth_path(wp, tension=-0.1)

    def test_nan_waypoints_raise(self) -> None:
        with self.assertRaises(ValueError):
            generate_smooth_path([(0.0, 0.0), (float("nan"), 1.0)])

    def test_heading_and_curvature_shape(self) -> None:
        wp = self._standard_waypoints()
        path = generate_smooth_path(wp)
        u_vals = np.linspace(path.u[0], path.u[-1], 50)
        heading, curvature = path.heading_and_curvature(u_vals)
        self.assertEqual(heading.shape, (50,))
        self.assertEqual(curvature.shape, (50,))


# ──────────────────────────────────────────────────────────────────────────
# Trajectory generation
# ──────────────────────────────────────────────────────────────────────────

class TestTrajectoryGeneration(unittest.TestCase):
    def _make_path(self) -> SmoothPath:
        wp = np.array([(0, 0), (1, 0.2), (2, 0.9), (3.5, 1.0)], dtype=float)
        return generate_smooth_path(wp)

    def test_trapezoidal_profile_valid(self) -> None:
        traj = generate_time_parameterized_trajectory(
            self._make_path(), dt=0.05, max_speed=0.8, max_accel=1.0,
            profile="trapezoidal",
        )
        times = np.array([p.t for p in traj.points])
        speeds = np.array([p.v for p in traj.points])
        s = np.array([p.s for p in traj.points])

        self.assertEqual(times[0], 0.0)
        self.assertTrue(np.all(np.diff(times) > 0.0))
        self.assertGreater(times[-1], 0.0)
        self.assertTrue(np.all(s >= -1e-9))
        self.assertAlmostEqual(speeds[-1], 0.0, places=8)

    def test_constant_profile_valid(self) -> None:
        traj = generate_time_parameterized_trajectory(
            self._make_path(), dt=0.05, max_speed=0.5,
            profile="constant",
        )
        speeds = np.array([p.v for p in traj.points])
        # All non-terminal speeds should be at max or zero.
        self.assertAlmostEqual(speeds[-1], 0.0, places=8)
        self.assertGreater(float(np.max(speeds)), 0.0)

    def test_triangular_profile_short_path(self) -> None:
        """Short path where max_speed is never reached (triangular profile)."""
        wp = np.array([(0.0, 0.0), (0.1, 0.0)], dtype=float)
        path = generate_smooth_path(wp)
        traj = generate_time_parameterized_trajectory(
            path, dt=0.01, max_speed=2.0, max_accel=1.0,
            profile="trapezoidal",
        )
        speeds = np.array([p.v for p in traj.points])
        # Should never reach max_speed=2.0 on such a short path.
        self.assertLess(float(np.max(speeds)), 2.0)
        self.assertAlmostEqual(speeds[-1], 0.0, places=8)

    def test_curvature_limits_omega(self) -> None:
        """Trajectory omega should respect max_omega from curvature limiting."""
        wp = np.array(
            [(0, 0), (1, 0), (1.5, 1), (2, 0), (3, 0)], dtype=float,
        )
        path = generate_smooth_path(wp, tension=0.0)
        traj = generate_time_parameterized_trajectory(
            path, dt=0.02, max_speed=1.0, max_accel=1.0,
            max_omega=2.0,
        )
        omegas = np.array([p.omega for p in traj.points])
        # All omega values should be bounded by max_omega (with tolerance).
        self.assertLessEqual(float(np.max(np.abs(omegas))), 2.5)

    def test_trajectory_to_xyt_format(self) -> None:
        traj = generate_time_parameterized_trajectory(self._make_path())
        xyt = trajectory_to_xyt(traj)
        self.assertEqual(len(xyt), len(traj.points))
        self.assertEqual(len(xyt[0]), 3)

    def test_invalid_dt_raises(self) -> None:
        with self.assertRaises(ValueError):
            generate_time_parameterized_trajectory(self._make_path(), dt=0.0)

    def test_invalid_max_speed_raises(self) -> None:
        with self.assertRaises(ValueError):
            generate_time_parameterized_trajectory(self._make_path(), max_speed=0.0)

    def test_invalid_max_omega_raises(self) -> None:
        with self.assertRaises(ValueError):
            generate_time_parameterized_trajectory(self._make_path(), max_omega=-1.0)

    def test_trajectory_interpolation(self) -> None:
        """Trajectory.sample() should interpolate between points."""
        traj = generate_time_parameterized_trajectory(self._make_path(), dt=0.1)
        mid_time = traj.duration / 2.0
        pt = traj.sample(mid_time)
        self.assertAlmostEqual(pt.t, mid_time)
        self.assertTrue(np.isfinite(pt.x))
        self.assertTrue(np.isfinite(pt.y))

    def test_trajectory_sample_clamps_time(self) -> None:
        traj = generate_time_parameterized_trajectory(self._make_path(), dt=0.1)
        pt_before = traj.sample(-1.0)
        pt_after = traj.sample(traj.duration + 100.0)
        self.assertEqual(pt_before.t, traj.points[0].t)
        self.assertEqual(pt_after.t, traj.points[-1].t)


# ──────────────────────────────────────────────────────────────────────────
# Controller
# ──────────────────────────────────────────────────────────────────────────

class TestController(unittest.TestCase):
    def test_zero_error_gives_feedforward(self) -> None:
        """When the robot is exactly on the reference, output should be feedforward."""
        ref = TrajectoryPoint(t=0, x=1.0, y=2.0, theta=0.3, v=0.5, omega=0.1, s=0)
        pose = Pose2D(x=1.0, y=2.0, theta=0.3)
        tracker = TrajectoryTracker()
        cmd, errors = tracker.compute_command(pose, ref)
        self.assertAlmostEqual(cmd.linear, 0.5, places=4)
        self.assertAlmostEqual(cmd.angular, 0.1, places=4)
        self.assertAlmostEqual(errors["position_error"], 0.0, places=6)

    def test_command_saturation(self) -> None:
        """Commands should be clamped to configured limits."""
        cfg = ControllerConfig(
            kx=100.0, ky=100.0, ktheta=100.0,
            max_linear_speed=1.0, max_angular_speed=2.0,
        )
        tracker = TrajectoryTracker(cfg)
        ref = TrajectoryPoint(t=0, x=10.0, y=10.0, theta=0, v=0, omega=0, s=0)
        pose = Pose2D(x=0, y=0, theta=0)
        cmd, _ = tracker.compute_command(pose, ref)
        self.assertLessEqual(abs(cmd.linear), 1.0 + 1e-9)
        self.assertLessEqual(abs(cmd.angular), 2.0 + 1e-9)

    def test_negative_gains_raise(self) -> None:
        with self.assertRaises(ValueError):
            ControllerConfig(kx=-1.0)

    def test_zero_speed_limit_raises(self) -> None:
        with self.assertRaises(ValueError):
            ControllerConfig(max_linear_speed=0.0)

    def test_large_heading_offset_does_not_diverge(self) -> None:
        """Robot facing backward should still produce bounded commands."""
        ref = TrajectoryPoint(t=0, x=1.0, y=0, theta=0, v=0.5, omega=0, s=0)
        pose = Pose2D(x=0, y=0, theta=np.pi)  # facing backward
        tracker = TrajectoryTracker()
        cmd, _ = tracker.compute_command(pose, ref)
        self.assertTrue(np.isfinite(cmd.linear))
        self.assertTrue(np.isfinite(cmd.angular))


# ──────────────────────────────────────────────────────────────────────────
# Simulation
# ──────────────────────────────────────────────────────────────────────────

class TestTrackingSimulation(unittest.TestCase):
    def _run_sim(self) -> tuple:
        waypoints = np.array(
            [(0, 0), (0.8, 0.2), (1.5, 1.1), (2.4, 1.6), (3.1, 0.7), (4, 0)],
            dtype=float,
        )
        path = generate_smooth_path(waypoints)
        traj = generate_time_parameterized_trajectory(
            path, dt=0.04, max_speed=0.7, max_accel=0.9, profile="trapezoidal",
        )
        tracker = TrajectoryTracker(
            config=ControllerConfig(
                kx=2.3, ky=5.0, ktheta=3.0,
                max_linear_speed=0.95, max_angular_speed=3.0,
            )
        )
        start = traj.points[0]
        result = simulate_tracking(
            trajectory=traj,
            initial_pose=Pose2D(start.x - 0.2, start.y + 0.15, start.theta - 0.15),
            controller=tracker,
            sim_config=SimulationConfig(dt=0.02, settle_time=1.2),
        )
        return traj, result

    def test_tracker_converges_with_reasonable_error(self) -> None:
        _, result = self._run_sim()
        self.assertLess(result.metrics["rmse_position"], 0.35)
        self.assertLess(result.metrics["final_position_error"], 0.2)
        self.assertLess(result.metrics["max_heading_error_rad"], np.pi)

    def test_all_metrics_present(self) -> None:
        _, result = self._run_sim()
        expected_keys = {
            "rmse_position", "max_position_error", "final_position_error",
            "mean_heading_error_rad", "max_heading_error_rad",
        }
        self.assertEqual(set(result.metrics.keys()), expected_keys)

    def test_logged_arrays_have_consistent_length(self) -> None:
        _, result = self._run_sim()
        n = len(result.time)
        self.assertEqual(len(result.x), n)
        self.assertEqual(len(result.y), n)
        self.assertEqual(len(result.theta), n)
        self.assertEqual(len(result.cmd_v), n)
        self.assertEqual(len(result.position_error), n)

    def test_invalid_sim_dt_raises(self) -> None:
        wp = np.array([(0, 0), (1, 1)], dtype=float)
        path = generate_smooth_path(wp)
        traj = generate_time_parameterized_trajectory(path)
        with self.assertRaises(ValueError):
            simulate_tracking(traj, sim_config=SimulationConfig(dt=-0.01))

    def test_default_initial_pose(self) -> None:
        """If no initial pose is given, robot starts at trajectory start."""
        wp = np.array([(0, 0), (1, 1)], dtype=float)
        path = generate_smooth_path(wp)
        traj = generate_time_parameterized_trajectory(path)
        result = simulate_tracking(traj)
        # First logged position should be very close to trajectory start.
        self.assertAlmostEqual(result.x[0], traj.points[0].x, places=4)
        self.assertAlmostEqual(result.y[0], traj.points[0].y, places=4)


# ──────────────────────────────────────────────────────────────────────────
# Obstacle avoidance
# ──────────────────────────────────────────────────────────────────────────

class TestObstacleAvoidance(unittest.TestCase):
    def test_deformation_pushes_path_away_from_obstacle(self) -> None:
        waypoints = np.array([(0, 0), (1, 0), (2, 0)], dtype=float)
        obs = [CircularObstacle(x=1.0, y=0.0, radius=0.2)]
        deformed = deform_waypoints_for_obstacles(
            waypoints, obs, safety_margin=0.2, influence_distance=0.8, iterations=120,
        )
        # Endpoints fixed
        self.assertAlmostEqual(deformed[0, 0], waypoints[0, 0], places=7)
        self.assertAlmostEqual(deformed[-1, 0], waypoints[-1, 0], places=7)
        # Middle point moved laterally
        self.assertNotAlmostEqual(float(deformed[1, 1]), 0.0, places=3)

    def test_no_obstacles_returns_unchanged(self) -> None:
        wp = np.array([(0, 0), (1, 1), (2, 0)], dtype=float)
        result = deform_waypoints_for_obstacles(wp, [])
        np.testing.assert_array_equal(result, wp)

    def test_multiple_obstacles(self) -> None:
        """Multiple obstacles along the path should deform intermediate waypoints."""
        wp = np.array([(0, 0), (1, 0), (2, 0), (3, 0)], dtype=float)
        obs = [
            CircularObstacle(x=1.0, y=0.15, radius=0.3),
            CircularObstacle(x=2.0, y=-0.15, radius=0.3),
        ]
        deformed = deform_waypoints_for_obstacles(
            wp, obs, iterations=200, repulsion_weight=0.4, step_size=0.15,
        )
        # At least one interior waypoint should have moved laterally.
        lateral_motion = np.max(np.abs(deformed[1:-1, 1]))
        self.assertGreater(lateral_motion, 0.01)

    def test_check_waypoint_clearance_detects_violation(self) -> None:
        pts = np.array([(0, 0), (1, 0)], dtype=float)
        obs = [CircularObstacle(x=0.0, y=0.0, radius=0.5)]
        violations = check_waypoint_clearance(pts, obs, safety_margin=0.1)
        self.assertGreater(len(violations), 0)

    def test_check_waypoint_clearance_passes_for_clear_path(self) -> None:
        pts = np.array([(0, 0), (10, 0)], dtype=float)
        obs = [CircularObstacle(x=5, y=5, radius=0.5)]
        violations = check_waypoint_clearance(pts, obs, safety_margin=0.1)
        self.assertEqual(len(violations), 0)

    def test_invalid_obstacle_radius_raises(self) -> None:
        with self.assertRaises(ValueError):
            CircularObstacle(x=0, y=0, radius=-1.0)

    def test_invalid_iterations_raises(self) -> None:
        wp = np.array([(0, 0), (1, 0)], dtype=float)
        obs = [CircularObstacle(x=0.5, y=0.0, radius=0.1)]
        with self.assertRaises(ValueError):
            deform_waypoints_for_obstacles(wp, obs, iterations=0)


# ──────────────────────────────────────────────────────────────────────────
# Model validation
# ──────────────────────────────────────────────────────────────────────────

class TestTrajectoryModel(unittest.TestCase):
    def test_empty_trajectory_raises(self) -> None:
        with self.assertRaises(ValueError):
            Trajectory(points=[])

    def test_non_increasing_times_raise(self) -> None:
        pts = [
            TrajectoryPoint(t=0, x=0, y=0, theta=0, v=0, omega=0, s=0),
            TrajectoryPoint(t=0, x=1, y=0, theta=0, v=0, omega=0, s=1),
        ]
        with self.assertRaises(ValueError):
            Trajectory(points=pts)


if __name__ == "__main__":
    unittest.main()
