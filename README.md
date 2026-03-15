# Waypoint Navigation for Differential-Drive Robots

A complete implementation of path smoothing, trajectory generation, and trajectory tracking for a differential-drive robot (TurtleBot3 Burger), with **ROS2 Gazebo simulation** and a **standalone Python simulation**.

## Features

1. **Path Smoothing** — C1-continuous cubic Hermite spline from discrete 2D waypoints
2. **Trajectory Generation** — time-parameterized trajectory with trapezoidal velocity profile and curvature-aware speed limiting
3. **Trajectory Tracking Controller** — nonlinear feedback controller (modified Kanayama) for differential-drive robots
4. **ROS2 Simulation** — TurtleBot3 Burger in Gazebo with real-time trajectory tracking
5. **Standalone Simulation** — kinematic simulation with plots and CSV output
6. **46 Unit Tests** — comprehensive test suite covering all modules
7. **Obstacle Avoidance** — elastic-band waypoint deformation

---

## Repository Structure

```text
.
├── ros2_ws/                          # ROS2 workspace
│   └── src/
│       ├── waypoint_navigation_core/      # Core algorithm ROS2 package (no ROS2 deps)
│       │   ├── waypoint_navigation_core/
│       │   │   ├── geometry.py
│       │   │   ├── models.py
│       │   │   ├── path_smoothing.py
│       │   │   ├── trajectory.py
│       │   │   ├── controller.py
│       │   │   ├── obstacle_avoidance.py
│       │   │   ├── simulator.py
│       │   │   └── visualization.py
│       │   ├── test/
│       │   │   └── test_waypoint_navigation.py
│       │   ├── package.xml
│       │   └── setup.py
│       └── nav_trajectory_tracker/   # ROS2 node package (depends on core)
│           ├── nav_trajectory_tracker/
│           │   └── tracker_node.py   # ROS2 node (subscribes /odom, publishes /cmd_vel)
│           ├── launch/
│           │   └── turtlebot3_tracking.launch.py
│           ├── config/
│           │   └── tracker_params.yaml
│           ├── package.xml
│           ├── setup.py
│           └── setup.cfg
├── run_waypoint_navigation.py                 # Standalone pipeline entry point
├── outputs/                          # Generated plots and trajectory CSV
│   ├── tracking_plot.png
│   ├── tracking_errors.png
│   ├── velocity_profiles.png
│   └── trajectory_xyt.csv
├── pytest.ini
└── .gitignore
```

---

## Setup and Execution Instructions

### Option 1: ROS2 + TurtleBot3 Gazebo Simulation (Primary)

#### Prerequisites

- Ubuntu 24.04
- ROS2 Jazzy (`sudo apt install ros-jazzy-desktop`)
- TurtleBot3 packages (`sudo apt install ros-jazzy-turtlebot3-gazebo ros-jazzy-turtlebot3-bringup`)
- Gazebo Sim 8 (included with ROS2 Jazzy desktop)
- Python 3.12+ with numpy

#### Build

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

This builds two packages in dependency order:
1. `waypoint_navigation_core` — platform-independent algorithm library
2. `nav_trajectory_tracker` — ROS2 node that depends on the core

#### Launch Simulation + RViz

```bash
export TURTLEBOT3_MODEL=burger
ros2 launch nav_trajectory_tracker turtlebot3_tracking.launch.py
```

This launches:
1. Gazebo with an empty world and TurtleBot3 Burger
2. The `trajectory_tracker_node` which generates a smooth trajectory from waypoints and tracks it
3. RViz with the preconfigured layout in `ros2_ws/src/nav_trajectory_tracker/config/trajectory_tracking.rviz`

RViz includes:
- **Path** on topic `/planned_path`
- **MarkerArray** on topic `/trajectory_markers`
- **TF**
- **Odometry**

The default ROS2 demo also enables two static circular planning obstacles from
`tracker_params.yaml`. These are visualized in RViz alongside the original
waypoints, deformed waypoints, smoothed path, and final trajectory so you can
show the detour clearly.

The robot will:
- Wait for odometry (~2 s)
- Accelerate along the trajectory (trapezoidal velocity profile)
- Track the smooth path through all waypoints
- Stop within 0.08 m of the goal

To disable RViz for a lighter launch:

```bash
ros2 launch nav_trajectory_tracker turtlebot3_tracking.launch.py use_rviz:=false
```

#### Monitor in a Separate Terminal

```bash
# Watch robot position
ros2 topic echo /odom --field pose.pose.position

# Watch velocity commands
ros2 topic echo /cmd_vel

# Check topic rates
ros2 topic hz /cmd_vel
```

#### Customize Parameters

Edit `ros2_ws/src/nav_trajectory_tracker/config/tracker_params.yaml`:

```yaml
trajectory_tracker_node:
  ros__parameters:
    max_speed: 0.22          # TurtleBot3 Burger max: 0.22 m/s
    max_accel: 0.5
    max_omega: 2.0           # Conservative (HW limit: 2.84 rad/s)
    kx: 1.8                  # Longitudinal gain
    ky: 4.0                  # Lateral gain
    ktheta: 2.5              # Heading gain
    control_rate: 50.0       # Hz
    goal_tolerance: 0.08     # metres
```

After editing: `cd ros2_ws && colcon build --symlink-install`

---

### Option 2: Standalone Python Simulation (No ROS2)

#### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy matplotlib pytest
```

#### Run

```bash
python3 run_waypoint_navigation.py
```

#### CLI Options

```bash
python3 run_waypoint_navigation.py \
  --profile trapezoidal \
  --max-speed 0.7 \
  --max-accel 0.9 \
  --max-omega 2.5 \
  --tension 0.15 \
  --dt 0.05 \
  --sim-dt 0.02
```

With obstacle avoidance:

```bash
python3 run_waypoint_navigation.py --enable-obstacle-avoidance
```

Custom obstacles:

```bash
python3 run_waypoint_navigation.py --enable-obstacle-avoidance \
  --obstacle "3.2,1.0,0.4" --obstacle "5.2,-0.25,0.35"
```

#### Outputs

Generated in `outputs/`:
- `trajectory_xyt.csv` — time-stamped trajectory `[(x, y, t), ...]`
- `tracking_plot.png` — path smoothing + robot tracking overlay
- `tracking_errors.png` — position and heading error over time
- `velocity_profiles.png` — reference vs commanded velocities

---

## Run Tests

```bash
python3 -m pytest ros2_ws/src/waypoint_navigation_core/test -v
```

46 tests covering:

| Module | Tests | What's Tested |
|--------|-------|--------------|
| geometry | 8 | `wrap_angle`, `cumulative_arc_length`, waypoint validation |
| path_smoothing | 9 | Endpoint preservation, C1 continuity, interpolation, tension, edge cases |
| trajectory | 10 | Trapezoidal/constant/triangular profiles, curvature limiting, interpolation |
| controller | 5 | Feedforward, saturation, gain validation, large heading offset |
| simulator | 5 | Convergence (RMSE < 0.35 m), metrics, default pose |
| obstacle_avoidance | 7 | Deformation, clearance check, multiple obstacles, validation |
| models | 2 | Empty trajectory, non-monotonic times |

---

## Design Choices and Algorithms

### 1. Path Smoothing — Cubic Hermite Spline

**Algorithm**: Piecewise cubic Hermite interpolation with Catmull-Rom tangents.

- **Chord-length parameterization**: parameter values proportional to physical distance between waypoints, giving uniform parametric speed
- **Catmull-Rom tangents**: at interior waypoints, tangent = scaled central difference of neighbours; at endpoints, forward/backward difference
- **Tension parameter** (default 0.15): controls smoothness vs polyline adherence. `tension=0` gives full Catmull-Rom, `tension→1` approaches straight segments
- **C1 continuity**: position and first derivative are continuous at every knot (adjacent segments share tangent vectors)

**Why Hermite over B-spline or Bezier?** Hermite splines interpolate (pass through) every waypoint exactly — important for a navigation task where waypoints are planned positions. B-splines only approximate control points.

### 2. Trajectory Generation — Curvature-Aware Trapezoidal Profile

**Algorithm**: Build a trapezoidal velocity profile (accel → cruise → decel), then clamp per-sample speed based on path curvature.

- **Trapezoidal profile**: physically realistic, respects acceleration limits. Automatic fallback to triangular profile on short paths
- **Curvature speed limiting**: `v_max(s) = min(v_nom, ω_max / |κ(s)|)` — slows the robot in tight curves to keep angular velocity within hardware limits
- **Per-sample clamping** (not global minimum): full speed on straights, slow only where needed. This avoids the naive approach of reducing speed everywhere based on the worst curvature
- **Fully vectorized**: all profile computation uses `np.where` — no Python loops

**Output format**: `trajectory = [(x, y, t), ...]` as required, with additional heading, velocity, and curvature data for the controller.

### 3. Tracking Controller — Modified Kanayama Law

**Algorithm**: Nonlinear pose-error feedback controller with trajectory feedforward (Kanayama et al., 1990).

- **Body-frame error**: world-frame position error rotated into robot's local frame → (e_x longitudinal, e_y lateral, e_θ heading)
- **Control law**:
  ```
  v_cmd   = v_ref · cos(e_θ) + kx · e_x
  ω_cmd   = ω_ref + ky · e_y + kθ · sin(e_θ)
  ```
- **Modification from classical Kanayama**: removed `v_ref` factor from ω feedback terms, making steering corrections active even at zero speed (important for settling to final pose)
- **sin(e_θ) not e_θ**: bounded output, smooth near ±π, equivalent for small angles
- **Command saturation**: clipped to actuator limits

### 4. Simulation

- **ROS2/Gazebo**: full physics simulation with TurtleBot3 Burger. Node subscribes to `/odom`, publishes `TwistStamped` to `/cmd_vel`
- **Standalone**: kinematic differential-drive model with **midpoint integration** (O(dt²) accuracy, ~50× better than Euler at same step size)

---

## Architectural Decisions

**Layered architecture** with strict dependency direction:

```
Layer 4: Entry Points     run_waypoint_navigation.py, tracker_node.py
Layer 3: Orchestration    simulator.py, visualization.py
Layer 2: Algorithms       path_smoothing.py, trajectory.py, controller.py, obstacle_avoidance.py
Layer 1: Foundation       geometry.py, models.py
```

Key decisions:
- **Frozen dataclasses**: `Pose2D`, `TrajectoryPoint`, `ControllerConfig` are immutable — prevents accidental state mutation
- **Pure functions**: most algorithm functions are pure (same input → same output, no side effects) — easy to test without mocking
- **Vectorized NumPy**: performance-critical code uses `np.where` instead of Python loops (~100× faster)
- **Error handling**: validate at module boundaries (user input, CLI args, ROS2 params), trust internally

---

## Extending to a Real Robot

The ROS2 node (`tracker_node.py`) is designed for direct deployment on a real TurtleBot3:

1. **Zero code changes needed**: the node subscribes to `/odom` and publishes `/cmd_vel` — the same interface as real TurtleBot3 hardware
2. **Launch file change**: replace Gazebo launch include with TurtleBot3 bringup (`turtlebot3_bringup/launch/robot.launch.py`)
3. **Sensor fusion**: add EKF node (`robot_localization` package) to fuse wheel odometry + IMU for better pose estimation
4. **Safety additions**: watchdog timer for cmd_vel timeout, emergency stop on collision sensor trigger
5. **TF2 frames**: add `map → odom → base_link` transform chain for SLAM integration

---

## Obstacle Avoidance

**Algorithm**: Elastic-band style waypoint deformation (inspired by Quinlan & Khatib, 1993).

Three gradient forces act on each interior waypoint per iteration:

1. **Smoothness (Laplacian)**: pulls each point toward the midpoint of its neighbours — keeps the path locally straight
2. **Anchor**: pulls back toward the original position — prevents excessive drift from the global plan
3. **Repulsion**: pushes away from obstacles with quadratic falloff — force grows as waypoint approaches obstacle boundary

**Usage**:
- Standalone: `python3 run_waypoint_navigation.py --enable-obstacle-avoidance`
- ROS2: set `enable_obstacle_avoidance: true` and `obstacles: [x1,y1,r1, x2,y2,r2, ...]` in `tracker_params.yaml`

**Post-deformation safety check**: after optimization, `check_waypoint_clearance()` verifies all waypoints maintain the safety margin. A warning is issued if violations remain.

**Extending further**: for dynamic obstacles, the elastic-band deformation could run continuously in a replanning loop, re-smoothing and re-parameterizing the trajectory at each cycle.

---
