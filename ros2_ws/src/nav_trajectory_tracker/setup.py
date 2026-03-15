from setuptools import find_packages, setup
import os
from glob import glob

package_name = "nav_trajectory_tracker"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "config"), glob("config/*.rviz")),
    ],
    install_requires=["setuptools", "numpy", "waypoint_navigation_core"],
    zip_safe=True,
    maintainer="Sujal",
    maintainer_email="sujalpatel2701@gmail.com",
    description="Path smoothing and trajectory tracking for TurtleBot3",
    license="MIT",
    entry_points={
        "console_scripts": [
            "tracker_node = nav_trajectory_tracker.tracker_node:main",
        ],
    },
)
