"""ROS2 trajectory tracking node for a differential-drive robot.

This node implements the full pipeline:
  1. Generate a smooth path from waypoints (cubic Hermite spline).
  2. Generate a time-parameterized trajectory (trapezoidal velocity profile).
  3. Track the trajectory using a nonlinear feedback controller.
  4. Publish velocity commands to /cmd_vel.
  5. Publish visualization markers for RViz.

Subscriptions:
  /odom (nav_msgs/Odometry) — robot odometry from TurtleBot3.

Publications:
  /cmd_vel (geometry_msgs/TwistStamped) — velocity commands (TurtleBot3 Jazzy gz bridge format).
  /trajectory_markers (visualization_msgs/MarkerArray) — path + trajectory visualization.

Parameters:
  See config/tracker_params.yaml for the full list.
"""

from __future__ import annotations

import math
import time as time_module

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from geometry_msgs.msg import Twist, TwistStamped, Point
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

from waypoint_navigation_core.controller import ControllerConfig, TrajectoryTracker
from waypoint_navigation_core.geometry import wrap_angle
from waypoint_navigation_core.models import Pose2D
from waypoint_navigation_core.obstacle_avoidance import CircularObstacle, deform_waypoints_for_obstacles
from waypoint_navigation_core.path_smoothing import generate_smooth_path
from waypoint_navigation_core.trajectory import generate_time_parameterized_trajectory


class TrajectoryTrackerNode(Node):
    """ROS2 node: generates trajectory from waypoints and tracks it on a real/simulated robot."""

    def __init__(self) -> None:
        super().__init__("trajectory_tracker_node")

        # ── Declare parameters ──
        self.declare_parameter("waypoints", [
            0.0, 0.0,
            1.0, 0.3,
            2.2, 1.1,
            3.0, 1.8,
            3.6, 1.0,
            4.4, 0.2,
            5.0, -0.8,
            6.0, -0.3,
            7.2, 0.6,
        ])
        self.declare_parameter("max_speed", 0.7)
        self.declare_parameter("max_accel", 0.9)
        self.declare_parameter("max_omega", 2.5)
        self.declare_parameter("tension", 0.15)
        self.declare_parameter("dt", 0.05)
        self.declare_parameter("profile", "trapezoidal")

        self.declare_parameter("kx", 2.2)
        self.declare_parameter("ky", 5.5)
        self.declare_parameter("ktheta", 3.2)
        self.declare_parameter("max_linear_speed", 0.9)
        self.declare_parameter("max_angular_speed", 3.2)

        self.declare_parameter("control_rate", 50.0)
        self.declare_parameter("goal_tolerance", 0.05)

        self.declare_parameter("enable_obstacle_avoidance", False)
        self.declare_parameter("obstacles", [0.0])  # flat list: x1,y1,r1, x2,y2,r2, ... (dummy default)

        # ── Read parameters ──
        wp_flat = self.get_parameter("waypoints").get_parameter_value().double_array_value
        if len(wp_flat) < 4 or len(wp_flat) % 2 != 0:
            self.get_logger().error("Waypoints must be a flat list of x,y pairs (at least 2 points).")
            raise ValueError("Invalid waypoints parameter.")
        waypoints = np.array(wp_flat, dtype=float).reshape(-1, 2)
        original_waypoints = waypoints.copy()

        max_speed = self.get_parameter("max_speed").value
        max_accel = self.get_parameter("max_accel").value
        max_omega = self.get_parameter("max_omega").value
        tension = self.get_parameter("tension").value
        dt = self.get_parameter("dt").value
        profile = self.get_parameter("profile").value

        kx = self.get_parameter("kx").value
        ky = self.get_parameter("ky").value
        ktheta = self.get_parameter("ktheta").value
        max_linear = self.get_parameter("max_linear_speed").value
        max_angular = self.get_parameter("max_angular_speed").value

        control_rate = self.get_parameter("control_rate").value
        self.goal_tolerance = self.get_parameter("goal_tolerance").value

        enable_obs = self.get_parameter("enable_obstacle_avoidance").value
        obs_flat = self.get_parameter("obstacles").get_parameter_value().double_array_value

        # ── Obstacle avoidance (optional) ──
        # obs_flat must be a multiple of 3 (x,y,radius triples) and have at least one
        if enable_obs and len(obs_flat) >= 3 and len(obs_flat) % 3 == 0:
            obstacles = []
            for i in range(0, len(obs_flat) - 2, 3):
                obstacles.append(CircularObstacle(x=obs_flat[i], y=obs_flat[i+1], radius=obs_flat[i+2]))
            self.get_logger().info(f"Obstacle avoidance enabled with {len(obstacles)} obstacle(s).")
            waypoints = deform_waypoints_for_obstacles(waypoints, obstacles)
        else:
            obstacles = []

        # ── Generate trajectory ──
        self.get_logger().info(f"Generating trajectory from {len(waypoints)} waypoints...")
        smooth_path = generate_smooth_path(waypoints, tension=tension)
        self.trajectory = generate_time_parameterized_trajectory(
            path=smooth_path,
            dt=dt,
            max_speed=max_speed,
            max_accel=max_accel,
            profile=profile,
            max_omega=max_omega,
        )
        self.get_logger().info(
            f"Trajectory ready: {self.trajectory.duration:.2f}s, "
            f"{self.trajectory.total_length:.2f}m, "
            f"{len(self.trajectory.points)} points"
        )

        # ── Controller ──
        self.tracker = TrajectoryTracker(
            config=ControllerConfig(
                kx=kx, ky=ky, ktheta=ktheta,
                max_linear_speed=max_linear,
                max_angular_speed=max_angular,
            )
        )

        # ── State ──
        self.current_pose: Pose2D | None = None
        self.tracking_active = False
        self.start_time: float | None = None
        self.finished = False
        self.original_waypoints = original_waypoints
        self.waypoints = waypoints
        self.smooth_path = smooth_path
        self.obstacles = obstacles

        # ── Publishers ──
        self.cmd_pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        # Transient Local QoS so late-joining RViz still receives the static markers.
        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.marker_pub = self.create_publisher(MarkerArray, "/trajectory_markers", latched_qos)
        self.path_pub = self.create_publisher(Path, "/planned_path", latched_qos)
        self.tracked_path_pub = self.create_publisher(Path, "/tracked_path", 10)

        # ── Subscriber ──
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.odom_sub = self.create_subscription(Odometry, "/odom", self._odom_callback, qos)

        # ── Timer for control loop ──
        control_period = 1.0 / control_rate
        self.control_timer = self.create_timer(control_period, self._control_loop)

        # Publish static visualization once (not on a timer — avoids flicker).
        self._publish_visualization()

        # Tracked path: accumulates robot poses as it moves.
        self._tracked_path_msg = Path()
        self._tracked_path_msg.header.frame_id = "odom"

        self.get_logger().info("Trajectory tracker node started. Waiting for /odom...")

    def _odom_callback(self, msg: Odometry) -> None:
        """Extract robot pose from odometry."""
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        # Convert quaternion to yaw
        yaw = self._quaternion_to_yaw(ori.x, ori.y, ori.z, ori.w)
        self.current_pose = Pose2D(x=pos.x, y=pos.y, theta=yaw)

        if not self.tracking_active and not self.finished:
            self.tracking_active = True
            self.start_time = self.get_clock().now().nanoseconds * 1e-9
            self.get_logger().info("Odometry received. Starting trajectory tracking!")

    @staticmethod
    def _quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
        """Convert quaternion to yaw (rotation around Z axis)."""
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _control_loop(self) -> None:
        """Main control callback: compute and publish velocity commands."""
        if self.current_pose is None or not self.tracking_active or self.finished:
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        elapsed = now - self.start_time

        # Sample reference from trajectory
        ref = self.trajectory.sample(min(elapsed, self.trajectory.duration))

        # Compute control command
        cmd, errors = self.tracker.compute_command(self.current_pose, ref)

        # Check if we've reached the goal
        if elapsed > self.trajectory.duration + 1.0:
            final_ref = self.trajectory.points[-1]
            dist_to_goal = math.hypot(
                self.current_pose.x - final_ref.x,
                self.current_pose.y - final_ref.y,
            )
            if dist_to_goal < self.goal_tolerance:
                self._stop_robot()
                self.finished = True
                self.get_logger().info(
                    f"Goal reached! Final error: {dist_to_goal:.4f}m. "
                    f"Elapsed: {elapsed:.2f}s"
                )
                return

        # Publish command (TwistStamped for TurtleBot3 Jazzy gz bridge)
        now_stamp = self.get_clock().now().to_msg()
        msg = TwistStamped()
        msg.header.stamp = now_stamp
        msg.header.frame_id = ""
        msg.twist.linear.x = cmd.linear
        msg.twist.angular.z = cmd.angular
        self.cmd_pub.publish(msg)

        # Append current pose to tracked path for live visualization.
        pose_stamped = PoseStamped()
        pose_stamped.header.stamp = now_stamp
        pose_stamped.header.frame_id = "odom"
        pose_stamped.pose.position.x = self.current_pose.x
        pose_stamped.pose.position.y = self.current_pose.y
        yaw = self.current_pose.theta
        pose_stamped.pose.orientation.z = math.sin(yaw / 2.0)
        pose_stamped.pose.orientation.w = math.cos(yaw / 2.0)
        self._tracked_path_msg.header.stamp = now_stamp
        self._tracked_path_msg.poses.append(pose_stamped)
        self.tracked_path_pub.publish(self._tracked_path_msg)

    def _stop_robot(self) -> None:
        """Publish zero velocity to stop the robot."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = ""
        self.cmd_pub.publish(msg)

    def _publish_visualization(self) -> None:
        """Publish visualization markers for RViz."""
        marker_array = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        # 1. Original waypoints as small gray spheres when obstacle avoidance changes them.
        if self.obstacles:
            for i, wp in enumerate(self.original_waypoints):
                m = Marker()
                m.header.frame_id = "odom"
                m.header.stamp = stamp
                m.ns = "original_waypoints"
                m.id = i
                m.type = Marker.SPHERE
                m.action = Marker.ADD
                m.pose.position.x = float(wp[0])
                m.pose.position.y = float(wp[1])
                m.pose.position.z = 0.08
                m.pose.orientation.w = 1.0
                m.scale.x = 0.09
                m.scale.y = 0.09
                m.scale.z = 0.09
                m.color = ColorRGBA(r=0.55, g=0.55, b=0.55, a=0.55)
                marker_array.markers.append(m)

            original_line = Marker()
            original_line.header.frame_id = "odom"
            original_line.header.stamp = stamp
            original_line.ns = "original_polyline"
            original_line.id = 0
            original_line.type = Marker.LINE_STRIP
            original_line.action = Marker.ADD
            original_line.scale.x = 0.015
            original_line.color = ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.45)
            for wp in self.original_waypoints:
                p = Point()
                p.x = float(wp[0])
                p.y = float(wp[1])
                p.z = 0.03
                original_line.points.append(p)
            marker_array.markers.append(original_line)

        # 2. Active planning obstacles as translucent cylinders.
        for i, obs in enumerate(self.obstacles):
            m = Marker()
            m.header.frame_id = "odom"
            m.header.stamp = stamp
            m.ns = "obstacles"
            m.id = i
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = float(obs.x)
            m.pose.position.y = float(obs.y)
            m.pose.position.z = 0.05
            m.pose.orientation.w = 1.0
            m.scale.x = 2.0 * float(obs.radius)
            m.scale.y = 2.0 * float(obs.radius)
            m.scale.z = 0.10
            m.color = ColorRGBA(r=0.95, g=0.15, b=0.15, a=0.35)
            marker_array.markers.append(m)

        # 3. Deformed/planned waypoints as blue spheres.
        for i, wp in enumerate(self.waypoints):
            m = Marker()
            m.header.frame_id = "odom"
            m.header.stamp = stamp
            m.ns = "waypoints"
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(wp[0])
            m.pose.position.y = float(wp[1])
            m.pose.position.z = 0.1
            m.pose.orientation.w = 1.0
            m.scale.x = 0.15
            m.scale.y = 0.15
            m.scale.z = 0.15
            m.color = ColorRGBA(r=0.0, g=0.5, b=1.0, a=1.0)
            marker_array.markers.append(m)

        # 4. Smooth path as line strip
        _, smooth_pts = self.smooth_path.sample_by_parameter(300)
        path_marker = Marker()
        path_marker.header.frame_id = "odom"
        path_marker.header.stamp = stamp
        path_marker.ns = "smooth_path"
        path_marker.id = 0
        path_marker.type = Marker.LINE_STRIP
        path_marker.action = Marker.ADD
        path_marker.scale.x = 0.03
        path_marker.color = ColorRGBA(r=1.0, g=0.6, b=0.0, a=0.9)
        path_marker.pose.orientation.w = 1.0
        for pt in smooth_pts:
            p = Point()
            p.x = float(pt[0])
            p.y = float(pt[1])
            p.z = 0.05
            path_marker.points.append(p)
        marker_array.markers.append(path_marker)

        # 5. Time-parameterized trajectory as line strip
        traj_marker = Marker()
        traj_marker.header.frame_id = "odom"
        traj_marker.header.stamp = stamp
        traj_marker.ns = "trajectory"
        traj_marker.id = 0
        traj_marker.type = Marker.LINE_STRIP
        traj_marker.action = Marker.ADD
        traj_marker.scale.x = 0.02
        traj_marker.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.7)
        traj_marker.pose.orientation.w = 1.0
        for tp in self.trajectory.points:
            p = Point()
            p.x = tp.x
            p.y = tp.y
            p.z = 0.02
            traj_marker.points.append(p)
        marker_array.markers.append(traj_marker)

        self.marker_pub.publish(marker_array)

        # Also publish as nav_msgs/Path for RViz path display
        path_msg = Path()
        path_msg.header.frame_id = "odom"
        path_msg.header.stamp = stamp
        for tp in self.trajectory.points:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = tp.x
            pose.pose.position.y = tp.y
            yaw = tp.theta
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)

    def destroy_node(self) -> None:
        self._stop_robot()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrajectoryTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        try:
            node._stop_robot()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
