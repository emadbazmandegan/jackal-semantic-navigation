![Jackal · Semantic object search with ROS 2, Nav2, Gazebo and Gemma 4](docs/assets/jackal.svg)

# Jackal Semantic Navigation

[![CI](https://github.com/emadbazmandegan/jackal-semantic-navigation/actions/workflows/ci.yml/badge.svg)](https://github.com/emadbazmandegan/jackal-semantic-navigation/actions/workflows/ci.yml)
[Explore the recordings](#explore-the-recordings) · [Results](#what-happened-in-the-warehouse) · [Architecture](#how-the-search-works) · [Developer setup](docs/development.md)

**“Find my red backpack.”** A simulated Clearpath Jackal chooses a viewpoint, drives across a warehouse aisle and checks red objects in its camera feed. A knowledge graph links the verified sighting to a place the robot can look up later.

In the first mission, the verifier dismissed a distant red object as a storage container. It accepted a closer view almost two minutes after the first frame. The replay shows the route, both decisions and the graph update that closed the search.

![A1 replay showing the recorded path beside the changing camera view, a rejected red region and the backpack verification](docs/assets/mission.gif)

*Run A1 in Gazebo, May 21, 2026. This 13-second preview compresses the long verification intervals. Camera images are saved frames. Pose timing between logged events is estimated.*

## Explore the recordings

Clone the repository and **open `replay/index.html` in a browser**. Everything runs locally from files, including the map, frames and timeline. No Python, ROS, GPU or model download is required.

```sh
git clone https://github.com/emadbazmandegan/jackal-semantic-navigation.git
cd jackal-semantic-navigation
```

- Select **A1** and press **Replay**. Use **←** and **→** to step between captured frames.
- Select **Rejected** and **Verified** under *Camera evidence* to inspect the two boxes. The graph timeline shows when the robot committed the sighting.
- Switch to **B1** and select **Busy**. The object is visible in the camera image, yet the verifier was occupied and the mission ended without a confirmed location.

If local file access is restricted, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory replay` and open [localhost:8000](http://127.0.0.1:8000/).

## What happened in the warehouse

These four archived missions share one target, one scenario seed and a bounded search area on a prebuilt map. **A1–A3** belong to one three-repeat series. **B1** is a separate diagnostic run. They illustrate a verification bottleneck in this setup. The sample is too small to estimate success rates on other objects, maps or robots.

| Run | Result | Path | Mission time | Candidate decisions in order |
|:----|:-------|-----:|-------------:|:-----------------------------|
| A1 | Found | 17.42 m | 155.1 s | Rejected → verified |
| A2 | Found | 21.85 m | 116.1 s | Below threshold → verified |
| A3 | Found | 19.88 m | 183.6 s | Below threshold → rejected → verified |
| B1 | Not found | 20.14 m | 139.6 s | Timeout → busy → timeout |

![Elapsed time for each mission with accepted, rejected, busy and timed out calls highlighted](docs/assets/verification.svg)

**Every accepted check took longer than B1’s 30-second deadline.** A1’s two calls occupied 110.7 of 155.1 seconds, about 71% of elapsed time. Some of that time overlapped motion. The A series allowed 90 seconds per check and also changed the token budget and lock wait. These recordings cannot isolate the effect of the timeout.

[Recorded metrics](replay/summary.csv) · [Effective settings](replay/settings.csv) · [Frame comparison, timing and limitations](docs/recordings.md)

## How the search works

![Mission manager, frontier planner, Nav2, RGB candidates, Gemma verifier and knowledge graph](docs/assets/architecture.svg)

| Component | Engineering decision |
|:--|:--|
| [Planner](src/jackal_kg_agent/planner.py) and [robot adapter](src/jackal_kg_agent/robot.py) | Rank map viewpoints using coverage, information gain, travel cost, risk and memory. Dispatch geometric goals through the navigation adapter. |
| [Perception](src/jackal_kg_agent/perception.py) and [verifier](src/jackal_kg_agent/vlm_service.py) | Filter proposals locally before spending time on a vision-language model. Preserve the distinction between a negative answer, a skipped check and an unavailable verifier. |
| [Mission manager](src/jackal_kg_agent/mission_manager.py) and [graph](src/jackal_kg_agent/kg_memory.py) | Link candidates to places and verification decisions. Only a confirmed observation becomes a last-seen location in the recorded missions. |
| [Experiment tools](experiments/object_find/) and [replay exporter](tools/export_replay.py) | Preserve the evidence behind each outcome and check reconstructed distances against the mission metrics. |

The recorded candidates came from **color-region proposals** in a hybrid perception profile. **Gemma 4 E2B** evaluated the eligible candidates. The model never issued velocity commands. Optional vision-language planning and semantic mapping were disabled for these runs.

## Run the software checks

Use an editable install from the repository root. CI exercises the Python software and replay logic with local fixtures and saved evidence. It does not launch Gazebo, load model weights or connect to a robot.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
node --test tests/*.test.cjs
```

See [development and simulator prerequisites](docs/development.md) for the in-memory demo, API and optional ROS integration. The four recordings predate this packaging. The live simulator stack has not been revalidated here.

The map comes from [Clearpath Robotics](https://github.com/clearpathrobotics/clearpath_nav2_demos/tree/40db8f47ddca19c3362570104cf9466b69ffb558/maps) under its [BSD 3-Clause license](replay/maps/LICENSE). See also the [Gazebo texture credits](experiments/object_find/assets/gazebo/ATTRIBUTION.md).
