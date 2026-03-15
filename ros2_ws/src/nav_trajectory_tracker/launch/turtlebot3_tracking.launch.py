"""Launch TurtleBot3 in Gazebo and start the trajectory tracker node."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_rviz = LaunchConfiguration("use_rviz")

    # Set TurtleBot3 model
    turtlebot3_model = SetEnvironmentVariable("TURTLEBOT3_MODEL", "burger")

    # Include TurtleBot3 Gazebo launch
    turtlebot3_gazebo_dir = get_package_share_directory("turtlebot3_gazebo")
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(turtlebot3_gazebo_dir, "launch", "empty_world.launch.py")
        ),
    )

    # Tracker node with params
    tracker_params = os.path.join(
        get_package_share_directory("nav_trajectory_tracker"),
        "config",
        "tracker_params.yaml",
    )
    rviz_config = os.path.join(
        get_package_share_directory("nav_trajectory_tracker"),
        "config",
        "trajectory_tracking.rviz",
    )

    # Delay argument: seconds to wait before starting tracking
    # (gives Gazebo time to spawn the robot)
    declare_delay = DeclareLaunchArgument(
        "start_delay", default_value="3.0",
        description="Seconds to wait after launch before tracking starts",
    )
    declare_use_rviz = DeclareLaunchArgument(
        "use_rviz",
        default_value="true",
        description="Launch RViz with the preconfigured trajectory tracking layout",
    )

    tracker_node = Node(
        package="nav_trajectory_tracker",
        executable="tracker_node",
        name="trajectory_tracker_node",
        output="screen",
        parameters=[tracker_params],
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
        condition=IfCondition(use_rviz),
    )

    return LaunchDescription([
        turtlebot3_model,
        gazebo_launch,
        declare_delay,
        declare_use_rviz,
        tracker_node,
        rviz_node,
    ])
