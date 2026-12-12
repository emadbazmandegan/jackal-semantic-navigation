// Pure functions shared by the offline viewer and the Node tests.
const Playback = (() => {
  // Map origin is the bottom-left corner. SVG starts at the top left.
  const project = (x, y) => [(x + 15.1) / 0.03, 1674 - (y + 25) / 0.03];
  const filename = (id, i) => `frames/${id}/${String(i).padStart(2, "0")}.jpg`;

  function lastAt(items, t, time = (x) => x) {
    let left = 0,
      right = items.length;
    while (left < right) {
      const mid = (left + right) >>> 1;
      if (time(items[mid]) <= t) left = mid + 1;
      else right = mid;
    }
    return left - 1;
  }

  function pose(route, t) {
    const i = Math.max(
      0,
      lastAt(route, t, (p) => p[0]),
    );
    const [start, x, y, yaw] = route[i];
    const next = route[i + 1];
    if (!next || t < start) return { i, x, y, yaw };
    const f = (t - start) / (next[0] - start);
    const angle = next[3] - yaw;
    return {
      i,
      x: x + (next[1] - x) * f,
      y: y + (next[2] - y) * f,
      yaw: yaw + Math.atan2(Math.sin(angle), Math.cos(angle)) * f,
    };
  }

  function snapshot(run, t) {
    const frame = lastAt(run.frames, t);
    const candidate = run.candidates.find((c) => c.frame === frame);
    const status =
      candidate &&
      (t < candidate.start ? "proposal" : t < candidate.end ? "checking" : candidate.status);
    const graph = run.graph.filter((entry) => entry.time <= t);
    const goals = run.goals.filter((entry) => entry[0] <= t);
    return { pose: pose(run.route, t), frame, candidate, status, graph, goals };
  }

  return { project, filename, lastAt, pose, snapshot };
})();
if (typeof module !== "undefined") module.exports = Playback;
