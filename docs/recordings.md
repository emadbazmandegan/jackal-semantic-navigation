# Reading the warehouse recordings

[Project overview](../README.md) · [Mission summary](../replay/summary.csv) · [Recorded settings](../replay/settings.csv)

The case study follows a single request to find a red backpack in another aisle. It includes one complete three-repeat series and a separate earlier diagnostic. All four recordings are from May 21, 2026. The scene was simulated in Gazebo.

## The same search from two viewpoints

| A1 · Frame 13 · captured at 41.360 s | A1 · Frame 14 · captured at 102.368 s |
|:--|:--|
| ![Distant red object beside a dark backpack](../replay/frames/A1/12.jpg) | ![Closer view of the red simulated backpack](../replay/frames/A1/13.jpg) |
| **Rejected at 102.367 s.** Gemma described a storage container and reported insufficient backpack cues. | **Verified at 152.301 s.** Gemma reported a backpack shape and straps. The graph recorded `FOUND_OBJECT` and `LAST_SEEN_AT` at 152.303 s. |

The first description is a model interpretation. The two frames appear to show the same rendered target from different distances. No independent per-frame ground truth is included. The close view also shows how the simulator represents the backpack with multiple textured faces. A positive mission result does not establish that every detail in the model’s answer was correct.

The verifier took 60.903 s for the first check and 49.835 s for the second. Frame 14 arrived only about 1.4 ms after the first decision. The viewer keeps the recorded times and provides decision buttons so a reader can inspect even very brief transitions.

## Following a waypoint decision

The planner used a prebuilt occupancy grid and sampled coverage goals within **x = −10 to −7 m, y = 8.5 to 12 m**. This restriction applied to candidate waypoints. The robot could start outside those bounds.

In A1, the selected cell `0261_1161` corresponds to (−7.255, 9.845) m. The recorded weighted terms explain its score.

| Term | Contribution |
|:--|--:|
| Coverage sweep | +3.6890 |
| Information gain | +2.4500 |
| Viewpoint quality | +0.1361 |
| Semantic novelty | +0.0600 |
| Travel cost | −1.8153 |
| Risk | −0.6000 |
| Target prior, graph relevance, topology novelty and revisit penalty | 0.0000 |
| **Recorded score** | **3.91974** |

Terms are rounded individually. In this decision the graph contributed no direct relevance bonus. Its clearest role in the trace was storing what the verifier saw and where. The [planner implementation](../src/jackal_kg_agent/planner.py) also supports other exploration modes.

## Why the diagnostic ended without a location

| B1 · Frame 13 · verifier busy | B1 · Frame 15 · deadline exceeded |
|:--|:--|
| ![A red target in the foreground when the verifier was busy](../replay/frames/B1/12.jpg) | ![Another view of the target at the second timeout](../replay/frames/B1/14.jpg) |

The first B1 call hit its deadline after 30.013 s. The next candidate arrived while the verifier was still busy. It waited 0.204 s for access. A later attempt timed out after 30.015 s. The graph contains candidate records but no `FOUND_OBJECT` edge. The diagnostic result was `not_found` even though the task expected `found`.

| Recorded parameter | A1–A3 | B1 |
|:--|--:|--:|
| Verifier deadline | 90 s | 30 s |
| Verifier lock wait | 90 s | 0.2 s |
| Maximum new tokens | 96 | 48 |
| Local confidence threshold | 0.60 | 0.60 |
| Wait on timeout flag | Enabled | Unrecorded |
| Allow repeats without resetting Gazebo | Enabled | Unrecorded |

A1, A3 and B1 begin near (5.5, −3.0) m. A2 begins near (10.5, 1.0) m. The runs differ in path and observed frames, and the repeat configuration allowed simulator state to persist. Treat the comparison as a diagnostic. To test the deadline alone, hold the model, input frames, generation budget, warm-up and scheduling policy fixed and vary one timeout at a time.

## Evidence and provenance

| Item | Archive identifier |
|:--|:--|
| A1, A2, A3 | `warehouse_research_sprint_3repeat_20260521_031016`, repeats 0–2 |
| B1 | `warehouse_research_sprint_bf16_20260521_025630`, repeat 0 |
| Task | [`warehouse_cross_aisle_red_backpack_seed_20260519`](../experiments/object_find/tasks_warehouse_backpack.yaml) |
| Stack label | `probe_prebuilt_mapfile_fast_accept_nw` |
| Model profile | [`yolo_gemma_e2b`](../configs/model_profiles/yolo_gemma_e2b.yaml) |

The historical stack name contains `fast_accept`. The saved [effective settings](../replay/settings.csv) show that both fast-accept options were disabled. The [example stack presets](../experiments/object_find/stacks_probe_success.yaml) have different defaults. Empty cells in the settings table mean that the flag was absent from that recording. The exported settings are a selected subset of the original environment.

The bundled [mission data](../replay/missions.js) contains 1,821 poses and references [66 unmodified 640 × 480 JPEG files](../replay/frames/). Each run also includes SHA-256 fingerprints for its five source files. Full research logs, machine settings, model weights and other trials are excluded.

1. **Mission boundary.** Start at the matching `MISSION_ACCEPTED` event. Earlier reset poses can make a route appear much longer. Validate the sum of consecutive planar distances against the recorded metric within 5 mm.
2. **Time alignment.** Use the mission start, frame timestamps, verifier events, graph writes and end time as anchors. Estimate untimed pose and waypoint timestamps by event order between anchors. A locally filtered candidate uses its graph event as the decision time. Interpolate between poses for display, including the shortest angular turn.
3. **Camera and graph.** Keep the latest captured frame visible until another arrives. Boxes are the recorded pixel coordinates. The viewer uses one-based frame labels and zero-based filenames. The event list shows recorded relation types, including future entries in muted text.
4. **Reference layer.** The original runtime pointed to the Clearpath warehouse map. Its installed revision was not archived. The viewer draws occupied cells from [Clearpath’s Humble map](https://github.com/clearpathrobotics/clearpath_nav2_demos/tree/40db8f47ddca19c3362570104cf9466b69ffb558/maps), using 0.03 m per cell and origin (−15.1, −25) m. The goal cell and pose coordinates align. The overlay is a reference, with wall strokes thickened for readability. The amber wedge depicts heading only.

## Rebuilding the visuals

The map and chart use Python’s standard library. The optional GIF renderer needs Node.js, FFmpeg and the SVG rendering package shown below. All commands run from the repository root.

```sh
python tools/warehouse_map.py
python tools/latency_chart.py
npm install --prefix tools --no-save --no-package-lock @resvg/resvg-js@2.6.2
node tools/preview.cjs
```

The GIF uses a variable time scale and holds each decision for legibility. For a constant playback speed use the browser viewer. The viewer and CI require none of the rendering packages.

With access to the original archive, `python tools/export_replay.py /path/to/reports --output /path/to/empty-directory` rebuilds the data and camera files. It reads the two report directories listed above. The bundled recordings are sufficient for reviewing the results and running the tests.
