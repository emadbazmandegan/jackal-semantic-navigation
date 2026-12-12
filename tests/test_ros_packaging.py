"""Check the package boundaries without importing ROS or starting Gazebo."""

import ast
import configparser
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "robot_ws/src"
LAUNCH = WORKSPACE / "jackal_gazebo_sim/launch"


def calls(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
    ]


def test_launch_dependencies_are_declared():
    manifest = ET.parse(LAUNCH.parent / "package.xml")
    deps = {node.text for node in manifest.findall("exec_depend")}
    assert manifest.findtext("buildtool_depend") == "ament_cmake"
    for path in LAUNCH.glob("*.launch.py"):
        packages = {
            ast.literal_eval(arg.value)
            for node in calls(path, "Node")
            for arg in node.keywords
            if arg.arg == "package"
        }
        for fn in ("FindPackageShare", "get_package_share_directory"):
            packages.update(ast.literal_eval(node.args[0]) for node in calls(path, fn))
        assert not packages - deps - {"jackal_gazebo_sim"}, path.name


def test_tf_relay_is_packaged_for_ros2_run():
    base = WORKSPACE / "kg_ros_adapter"
    assert (base / "resource/kg_ros_adapter").is_file()
    cfg = configparser.ConfigParser()
    cfg.read(base / "setup.cfg")
    assert cfg["install"]["install_scripts"] == "$base/lib/kg_ros_adapter"
    assert cfg["develop"]["script_dir"] == "$base/lib/kg_ros_adapter"
    [setup] = calls(base / "setup.py", "setup")
    points = next(arg.value for arg in setup.keywords if arg.arg == "entry_points")
    assert "tf_relay = kg_ros_adapter.tf_relay:main" in ast.literal_eval(points)["console_scripts"]
    module = base / "kg_ros_adapter/tf_relay.py"
    tree = ast.parse(module.read_text(encoding="utf-8"))
    assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)
    imports = {node.module.split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom)}
    imports.update(a.name for node in tree.body if isinstance(node, ast.Import) for a in node.names)
    manifest = ET.parse(base / "package.xml")
    assert imports <= {node.text for node in manifest.findall("exec_depend")}


@pytest.mark.parametrize("name", ["jackal_gazebo.launch.py", "jackal_gazebo_headless.launch.py"])
def test_lab_launch_requires_external_model(name):
    config = yaml.safe_load((ROOT / "configs/simulation.gazebo.yaml").read_text())["simulation"]
    assert (ROOT / config["world"]).is_file()
    assert config["model"] is None
    [arg] = [
        n
        for n in calls(LAUNCH / name, "DeclareLaunchArgument")
        if ast.literal_eval(n.args[0]) == "model"
    ]
    assert all(k.arg != "default_value" for k in arg.keywords)
    key = "launch_headless" if "headless" in name else "launch_gui"
    assert name + ' model:="${JACKAL_LAB_MODEL:?' in config[key]
