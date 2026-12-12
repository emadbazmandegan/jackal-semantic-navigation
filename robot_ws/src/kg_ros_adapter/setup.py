from setuptools import setup

package_name = "kg_ros_adapter"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Jackal KG Agent",
    maintainer_email="robot@example.com",
    description="Relay Jackal odometry and transforms for the Nav2 launch files.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "tf_relay = kg_ros_adapter.tf_relay:main",
        ],
    },
)
