from setuptools import find_packages, setup

package_name = "waypoint_navigation_core"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Sujal",
    maintainer_email="sujalpatel2701@gmail.com",
    description="Core path smoothing, trajectory generation, and tracking algorithms",
    license="MIT",
)
