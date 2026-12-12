const test = require("node:test");
const assert = require("node:assert/strict");
const { project, snapshot, pose, filename } = require("../replay/playback.js");
global.window = {};
require("../replay/missions.js");
const runs = window.JACKAL_RUNS;

test("world coordinates align with the recorded occupancy cell centers", () => {
  const [x, y] = project(-7.255, 9.845);
  assert.ok(Math.abs(x - 261.5) < 1e-8);
  assert.ok(Math.abs(1674 - y - 1161.5) < 1e-8);
  for (const r of runs)
    for (const [, x, y] of r.route) {
      const [u, v] = project(x, y);
      assert.ok(u >= 0 && u <= 1006 && v >= 335 && v <= 1063);
    }
});

test("pose interpolation crosses the angle boundary on the short arc", () => {
  const route = [
    [0, 1, 2, 3],
    [2, 5, 6, -3],
  ];
  const mid = pose(route, 1);
  assert.equal(mid.x, 3);
  assert.equal(mid.y, 4);
  assert.ok(Math.abs(mid.yaw - Math.PI) < 1e-9);
  assert.equal(pose(route, -1).x, 1);
  assert.equal(pose(route, 10).x, 5);
  assert.equal(
    pose(
      [
        [0, 0, 0, 0],
        [0, 1, 0, 0],
      ],
      0,
    ).x,
    1,
  );
});

test("the first frame appears at capture and each decision keeps its own image", () => {
  for (const run of runs) {
    assert.equal(snapshot(run, 0).frame, -1);
    run.frames.forEach((at, i) => assert.equal(snapshot(run, at).frame, i));
    for (const c of run.candidates) {
      const decision = snapshot(run, c.end);
      assert.equal(decision.frame, c.frame);
      assert.equal(decision.status, c.status);
      if (c.end > c.start) assert.equal(snapshot(run, c.start).status, "checking");
    }
  }
  assert.equal(filename("A1", 1), "frames/A1/01.jpg");
});

test("no confirmed graph edge appears before the logged write", () => {
  for (const run of runs) {
    const found = (t) => snapshot(run, t).graph.some((g) => g.relations.includes("FOUND_OBJECT"));
    assert.equal(found(run.duration), run.outcome === "found");
    const event = run.graph.find((g) => g.relations.includes("FOUND_OBJECT"));
    if (event) {
      assert.equal(found(event.time - 0.0001), false);
      assert.equal(found(event.time), true);
    }
  }
});

test("backward seeking hides later waypoints", () => {
  const [, , run] = runs;
  assert.equal(snapshot(run, run.duration).goals.length, 2);
  assert.equal(snapshot(run, run.goals[0][0]).goals.length, 1);
  assert.equal(snapshot(run, 0).goals.length, 0);
});
