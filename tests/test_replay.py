"""Contract tests for the public-facing evidence, with no access to the source archive."""

import csv
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from jackal_kg_agent.api import _clean_navigation_reset_enabled, create_app
from tools.export_replay import interpolate_times
from tools.latency_chart import chart
from tools.warehouse_map import warehouse_svg

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "replay"
RAW = (REPLAY / "missions.js").read_text(encoding="utf-8").strip()
RUNS = json.loads(RAW.removeprefix("window.JACKAL_RUNS = ").removesuffix(";"))
NAMES = [run["id"] for run in RUNS]


def test_summary_matches_recordings():
    assert NAMES == ["A1", "A2", "A3", "B1"]
    assert sum(len(r["frames"]) for r in RUNS) == 66
    assert sum(len(r["route"]) for r in RUNS) == 1821
    with (REPLAY / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for run, row in zip(RUNS, rows, strict=True):
        assert row["id"] == run["id"]
        assert float(row["duration_s"]) == run["duration"]
        assert float(row["distance_m"]) == run["distance"]
        assert float(row["timeout_s"]) == run["timeout"]
        assert row["outcome"] == run["outcome"]
        assert int(row["frames"]) == len(run["frames"])
        assert int(row["poses"]) == len(run["route"])
        assert row["candidate_results"].split() == [c["status"] for c in run["candidates"]]
        assert len(run["fingerprints"]) == 5
        assert all(re.fullmatch("[0-9a-f]{64}", v) for v in run["fingerprints"].values())


@pytest.mark.parametrize("run", RUNS, ids=NAMES)
def test_mission_only_path_and_goals(run):
    route = run["route"]
    t = [p[0] for p in route]
    assert t == sorted(t) and 0 <= t[0] < 0.01
    assert t[-1] == pytest.approx(run["duration"], abs=0.01)
    length = sum(math.dist(a[1:3], b[1:3]) for a, b in zip(route, route[1:], strict=False))
    assert length == pytest.approx(run["distance"], abs=0.005)
    assert run["coverage"] == [-10, -7, 8.5, 12]
    for (time, x, y), plan in zip(run["goals"], run["plans"], strict=True):
        assert 0 < time <= run["duration"]
        assert -10 <= x <= -7 and 8.5 <= y <= 12
        assert plan["score"] == pytest.approx(sum(plan["terms"].values()), abs=0.001)


@pytest.mark.parametrize("run", RUNS, ids=NAMES)
def test_camera_evidence(run):
    times = run["frames"]
    assert times == sorted(times) and 0 <= times[0] < times[-1] <= run["duration"]
    folder = REPLAY / "frames" / run["id"]
    assert len(list(folder.glob("*.jpg"))) == len(times)
    for index in range(len(times)):
        with Image.open(folder / f"{index:02}.jpg") as photo:
            assert photo.format == "JPEG" and photo.size == (640, 480)
            photo.load()
    for c in run["candidates"]:
        assert c["source"] in {"color_blob_cluster_sanity", "color_blob_sanity"}
        i = c["frame"]
        assert 0 <= i < len(times)
        assert times[i] <= c["start"] <= c["end"] < (times + [run["duration"]])[i + 1]
        x0, y0, x1, y1 = c["box"]
        assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
        if "latency" in c:
            assert c["latency"] == pytest.approx(c["end"] - c["start"], abs=0.01)
        else:
            assert c["status"] == "skipped_low_confidence"


@pytest.mark.parametrize("run", RUNS, ids=NAMES)
def test_graph_follows_verification(run):
    times = [update["time"] for update in run["graph"]]
    assert times == sorted(times) and 0 <= times[0] <= times[-1] <= run["duration"]
    edges = {rel: update["time"] for update in run["graph"] for rel in update["relations"]}
    verified = [c for c in run["candidates"] if c["status"] == "verified"]
    if run["id"] == "B1":
        assert not verified and run["outcome"] == "not_found"
        assert not {"FOUND_OBJECT", "LAST_SEEN_AT", "VERIFIED_CANDIDATE"} & edges.keys()
        assert [c["status"] for c in run["candidates"]] == ["timeout", "busy", "timeout"]
        assert (run["timeout"], run["lockWait"], run["tokens"]) == (30, 0.2, 48)
    else:
        assert run["outcome"] == "found" and len(verified) == 1
        assert verified[0]["latency"] > 30
        assert verified[0]["end"] <= edges["VERIFIED_CANDIDATE"] <= edges["FOUND_OBJECT"]
        assert "LAST_SEEN_AT" in edges
        assert (run["timeout"], run["lockWait"], run["tokens"]) == (90, 90, 96)


def test_interpolation_keeps_anchors_and_rejects_backwards_clocks():
    assert interpolate_times({0: 0, 2: 6, 4: 8}, 5) == [0, 3, 6, 7, 8]
    with pytest.raises(ValueError, match="Out-of-order"):
        interpolate_times({0: 8, 1: 6}, 2)


def test_reference_map_matches_grid():
    maps = REPLAY / "maps"
    assert (maps / "warehouse.svg").read_text() == warehouse_svg(
        (maps / "warehouse.pgm").read_bytes()
    )
    ET.parse(maps / "warehouse.svg")


def test_player_assets_and_local_links():
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if not link.startswith(("https://", "http://", "#")):
                assert (path.parent / link.split("#")[0]).exists(), link
    for path in (ROOT / "docs/assets").glob("*.svg"):
        ET.parse(path)
    for source in re.findall(r'(?:src|href)="([^"]+)"', (REPLAY / "index.html").read_text()):
        assert "://" not in source and (REPLAY / source).is_file(), source


def test_api_serves_offline_viewer():
    with TestClient(create_app()) as client:
        assert "/replay/" in client.get("/").text
        assert "Find the red backpack" in client.get("/replay/").text
        assert client.get("/replay/missions.js").text.strip() == RAW
        assert client.get("/replay/frames/A1/13.jpg").headers["content-type"] == "image/jpeg"


def test_stack_reset_requires_host_opt_in(monkeypatch):
    runtime = SimpleNamespace(profile="gazebo")
    monkeypatch.delenv("JACKAL_CLEAN_SCENARIO_RESET", raising=False)
    assert not _clean_navigation_reset_enabled(runtime, True)
    monkeypatch.setenv("JACKAL_CLEAN_SCENARIO_RESET", "1")
    assert _clean_navigation_reset_enabled(runtime, None)
    assert not _clean_navigation_reset_enabled(runtime, False)
    assert not _clean_navigation_reset_enabled(SimpleNamespace(profile="simulation"), True)


def test_documented_parameters_and_latency_chart():
    assert (ROOT / "docs/assets/verification.svg").read_text(encoding="utf-8") == chart(RUNS)
    with (REPLAY / "settings.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for run in RUNS:
        config = run["recordedSettings"]
        assert len(rows) == len(config)
        for row in rows:
            key = row["setting"].removeprefix("JACKAL_")
            assert row[run["id"]] == (config[key] or "")
        assert config["MAP_SOURCE"] == "prebuilt_map"
        assert config["VLM_PLANNING_ENABLED"] == config["SEMANTIC_MAP_ENABLED"] == "0"
        assert float(config["VLM_VERIFY_TIMEOUT_S"]) == run["timeout"]
