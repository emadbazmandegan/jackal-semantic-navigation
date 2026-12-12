# Developer guide

[Project overview](../README.md) · [Evidence and limitations](recordings.md)

## Choose a starting point

| Goal | Starting point | Requirements |
|:--|:--|:--|
| Inspect the four recorded missions | Open `replay/index.html` from a local checkout | Browser with JavaScript |
| Trace a mission through the API | In-memory demo below | Python and an editable install |
| Change planning or perception logic | [Python package](../src/jackal_kg_agent/) and [tests](../tests/) | Development dependencies |
| Study the simulator integration | [ROS workspace](../robot_ws/src/jackal_gazebo_sim/) and [launch scripts](../scripts/) | Dedicated ROS 2 environment for live execution |

## Local software setup

Use Python 3.10–3.13 and Node.js 20 or newer for the JavaScript tests. Run these commands from the repository root. The editable install keeps the package alongside its configuration files and viewer assets.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
ruff format --check .
node --test tests/*.test.cjs
```

The [workflow](../.github/workflows/ci.yml) checks the Python package, shell syntax, replay logic and evidence consistency. The tests exercise the in-memory adapters, fixture camera images, planner, graph, HTTP routes and recovery paths. They also recalculate route lengths, check frame bounds and validate the event order in the recordings.

## In-memory demo and API

In a clean shell, the default runtime uses an in-memory graph, a small simulated world and synthetic perception. Its outputs are useful for tracing the software flow. Keep them separate from the [archived Gazebo results](recordings.md).

```sh
jackal-kg-demo --target "red backpack"
uvicorn jackal_kg_agent.api:create_app --factory --host 127.0.0.1 --port 8080
```

Open [the API explorer](http://127.0.0.1:8080/docs) or [the recorded replay](http://127.0.0.1:8080/replay/). The demo CLI prints the mission result, last-seen entries and event count. Runtime output lives in `.jackal_kg_agent/` and is ignored by Git.

The development API has no authentication and includes simulator control endpoints. Keep it on loopback. A static viewer is sufficient for showing the recorded missions.

## Code map

| Question | Relevant implementation |
|:--|:--|
| How does a request become a search? | [Command parser](../src/jackal_kg_agent/command_parser.py), [mission manager](../src/jackal_kg_agent/mission_manager.py) |
| Who chooses the next view? | [Frontier scoring](../src/jackal_kg_agent/planner.py), [robot adapters and route checks](../src/jackal_kg_agent/robot.py) |
| How is a candidate verified? | [Local proposals](../src/jackal_kg_agent/perception.py), [persistent verifier](../src/jackal_kg_agent/vlm_service.py), [model adapters](../src/jackal_kg_agent/external_models.py) |
| Where are sightings stored? | [In-memory graph](../src/jackal_kg_agent/kg_memory.py), [optional Neo4j mirror](../src/jackal_kg_agent/neo4j_memory.py) |
| How are runs evaluated? | [Runner](../experiments/object_find/run_experiment.py), [metrics](../experiments/object_find/metrics.py), [report validation](../experiments/object_find/validate_reports.py) |
| What makes the replay inspectable? | [Log exporter](../tools/export_replay.py), [clock and projection](../replay/playback.js), [viewer](../replay/app.js) |

## Simulator integration

The [J100 configuration](../clearpath/robot.yaml), [launch package](../robot_ws/src/jackal_gazebo_sim/) and [experiment configurations](../experiments/object_find/) preserve the integration code. The launch scripts assume a dedicated Linux environment with ROS 2 Humble under `/opt/ros/humble`, Clearpath simulation and navigation packages, Gazebo, Nav2 and a built `robot_ws` overlay. The model-backed perception path additionally needs the optional `perception` dependencies, compatible compute and locally available model weights.

Build the [transform relay](../robot_ws/src/kg_ros_adapter/) and [launch package](../robot_ws/src/jackal_gazebo_sim/) together on the ROS host after installing their dependencies. The warehouse, mapless and SLAM launch files all start the relay.

```sh
source /opt/ros/humble/setup.bash
cd robot_ws
colcon build --symlink-install --packages-up-to jackal_gazebo_sim
source install/setup.bash
ros2 pkg executables kg_ros_adapter
```

The package listing should include `kg_ros_adapter tf_relay`. The warehouse launcher uses the Clearpath robot spawn package. The separate [lab example](../configs/simulation.gazebo.yaml) requires a compatible external robot SDF. Set `JACKAL_LAB_MODEL` to its absolute path before using those example commands. Both lab launchers require the `model` argument. The warehouse recordings and offline viewer do not use that file.

The provided robot configuration uses placeholder network addresses. Optional SLAM, RTAB-Map, Neo4j, speech services and external office-world resources require their own setup. The launchers and example experiment presets cover several modes, and their defaults differ from the archived [warehouse settings](../replay/settings.csv).

- A fresh checkout uses in-memory adapters. `JACKAL_AGENT_PROFILE=gazebo` selects the ROS adapter.
- `JACKAL_KG_PROVIDER=neo4j` requires the `neo4j` extra and an explicitly configured `NEO4J_PASSWORD`. Keep credentials outside version control.
- Whole-stack cleanup is disabled by default. On an isolated simulator host, `JACKAL_CLEAN_SCENARIO_RESET=1` allows restart routines to terminate matching navigation, mapping and clock processes. Keep it disabled on shared machines.

The packaging checks cover the software paths described above. They do not certify live ROS bring-up, physical hardware, downloaded model compatibility or end-to-end reproduction of the archived trials.
