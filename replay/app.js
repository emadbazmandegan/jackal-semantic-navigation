"use strict";

const $ = (id) => document.getElementById(id);
const runs = window.JACKAL_RUNS;
const { project, filename, snapshot } = Playback;
const words = {
  verified: "Verified",
  rejected: "Rejected",
  skipped_low_confidence: "Filtered",
  timeout: "Timed out",
  busy: "Busy",
  checking: "Checking",
  proposal: "Candidate",
};
const two = (n) => String(n).padStart(2, "0");
const clock = (t) => `${two(Math.floor(t / 60))}:${two(Math.floor(t % 60))}`;
const coords = (x, y) =>
  project(x, y)
    .map((v) => v.toFixed(2))
    .join(",");
const at = (x, y) => `translate(${coords(x, y)})`;
let run,
  position,
  playing = false,
  tick = 0,
  lastTick = 0;
let points, previousFrame, graphCount, goalCount;

function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}

function showTime(t) {
  position = Math.min(run.duration, Math.max(t, 0));
  const state = snapshot(run, position);
  const { i, x, y, yaw } = state.pose;
  const traveled = [...points.slice(0, i + 1), coords(x, y)].join(" ");
  $("traveled").setAttribute("points", traveled);
  $("shadow").setAttribute("points", traveled);
  $("robot").setAttribute("transform", `${at(x, y)} rotate(${(-yaw * 180) / Math.PI})`);
  $("coords").textContent = `${x.toFixed(1)}, ${y.toFixed(1)} m`;
  if (state.goals.length !== goalCount) {
    goalCount = state.goals.length;
    $("goals").replaceChildren();
    for (const [, gx, gy] of state.goals) {
      const mark = document.createElementNS("http://www.w3.org/2000/svg", "path");
      mark.setAttribute("d", "M0 -14 14 0 0 14 -14 0Z");
      mark.setAttribute("stroke", "#ffb266");
      mark.setAttribute("stroke-width", "4");
      mark.setAttribute("fill", "#273444");
      mark.setAttribute("transform", at(gx, gy));
      $("goals").append(mark);
    }
  }
  const { frame, status, candidate } = state;
  if (previousFrame !== frame) {
    previousFrame = frame;
    $("photo").hidden = frame < 0;
    if (frame >= 0) {
      $("photo").src = filename(run.id, frame);
      $("photo").alt = `Gazebo warehouse, run ${run.id}, camera frame ${frame + 1}`;
    }
    $("count").textContent = `${two(frame + 1)} / ${two(run.frames.length)}`;
    $("capture").textContent =
      frame < 0 ? "Awaiting first frame" : `Captured at ${run.frames[frame].toFixed(2)} s`;
    $("next").disabled = frame === run.frames.length - 1;
    $("prev").disabled = frame <= 0;
    for (const [i, entry] of Array.from($("evidence").children).entries()) {
      entry.classList.toggle("current", run.candidates[i].frame === frame);
    }
  }
  $("tag").hidden = !candidate;
  $("bbox").style.display = candidate ? "" : "none";
  if (candidate) {
    const color = status === "verified" ? "#54e6be" : "#ffb266";
    const [x1, y1, x2, y2] = candidate.box;
    const attrs = { x: x1, y: y1, width: x2 - x1, height: y2 - y1, stroke: color };
    for (const [key, value] of Object.entries(attrs)) $("bbox").setAttribute(key, value);
    $("tag").textContent =
      words[status] +
      (status === "checking" ? ` · ${(position - candidate.start).toFixed(1)} s` : "");
    $("tag").style.color = color;
  }
  if (state.graph.length !== graphCount) {
    graphCount = state.graph.length;
    const found = state.graph.some((g) => g.relations.includes("FOUND_OBJECT"));
    $("memory").textContent = found
      ? "A verified sighting connects the target to its last seen place."
      : graphCount
        ? "Candidates have been logged. No confirmed sighting at this point."
        : "No graph updates yet. Select a timestamp below to advance.";
    for (const [i, item] of Array.from($("events").children).entries()) {
      item.className = i >= graphCount ? "future" : i === graphCount - 1 ? "latest" : "";
    }
  }
  $("time").textContent = clock(position);
  $("scrub").value = position;
  $("scrub").setAttribute("aria-valuetext", `${position.toFixed(1)} seconds`);
  if (position >= run.duration && playing) pause();
  if (!playing) updatePlayButton();
}

function updatePlayButton() {
  const text = playing ? "Pause" : position >= run.duration ? "Replay" : "Play";
  $("playicon").setAttribute("d", playing ? "M5 3h5v18H5zM14 3h5v18h-5z" : "M6 3v18L21 12Z");
  $("playname").textContent = text;
  $("play").setAttribute("aria-label", text);
}

function pause() {
  cancelAnimationFrame(tick);
  playing = false;
  updatePlayButton();
}

function advance(now) {
  showTime(position + ((now - lastTick) / 1000) * Number($("speed").value));
  lastTick = now;
  if (playing) tick = requestAnimationFrame(advance);
}

function toggle() {
  if (playing) return pause();
  if (position >= run.duration) showTime(0);
  playing = true;
  updatePlayButton();
  lastTick = performance.now();
  tick = requestAnimationFrame(advance);
}

function seek(t, scroll = false) {
  pause();
  showTime(t);
  if (scroll) document.querySelector(".viewer").scrollIntoView({ block: "start" });
}

function step(direction) {
  const n = Math.max(0, Math.min(run.frames.length - 1, previousFrame + direction));
  seek(run.frames[n]);
}

function loadRun(recording) {
  run = recording;
  previousFrame = graphCount = goalCount = -1;
  points = run.route.map(([, x, y]) => coords(x, y));
  $("planned").setAttribute("points", points.join(" "));
  $("origin").setAttribute("transform", at(...run.route[0].slice(1, 3)));
  for (const btn of $("runs").children)
    btn.setAttribute("aria-pressed", btn.textContent === run.id);
  const found = run.outcome === "found";
  $("result").className = found ? "good" : "warning";
  $("result").textContent = found ? "Found" : "Not found";
  $("distance").textContent = `${run.distance.toFixed(2)} m`;
  $("elapsed").textContent = `${run.duration.toFixed(1)} s`;
  $("timeout").textContent = `${run.timeout} s`;
  $("scrub").max = run.duration;
  $("duration").textContent = clock(run.duration);

  $("plans").replaceChildren();
  for (const [i, plan] of run.plans.entries()) {
    const [t, gx, gy] = run.goals[i];
    const card = element("button", "plan");
    const title = element("span", "line");
    title.append(
      element(
        "strong",
        "good",
        "Goal " + (i + 1) + " · (" + gx.toFixed(2) + ", " + gy.toFixed(2) + ") m",
      ),
      element("span", "value", "Score " + plan.score.toFixed(3)),
    );
    card.append(title);
    const terms = Object.entries(plan.terms).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    for (const [key, value] of terms) {
      if (!value) continue;
      const suffix = (value > 0 ? " +" : " ") + value.toFixed(3);
      card.append(
        element(
          "span",
          "term " + (value < 0 ? "warning" : "good"),
          key.replaceAll("_", " ") + suffix,
        ),
      );
    }
    card.onclick = () => seek(t, true);
    $("plans").append(card);
  }
  $("evidence").replaceChildren();
  for (const c of run.candidates) {
    const card = element("button", "entry");
    const img = element("img");
    img.src = filename(run.id, c.frame);
    img.alt = "";
    const body = element("span");
    const head = element("span", "line");
    head.append(
      element("strong", c.status === "verified" ? "good" : "warning", words[c.status]),
      element("span", "label", `Frame ${c.frame + 1} · ${c.end.toFixed(2)} s`),
    );
    body.append(head, element("span", "reason", c.reason));
    card.append(img, body);
    card.onclick = () => seek(c.end, true);
    $("evidence").append(card);
  }
  $("events").replaceChildren();
  for (const update of run.graph) {
    const row = element("li");
    const button = element("button");
    button.append(
      element("span", "label", `${update.time.toFixed(3)}s`),
      element("span", "value", update.relations.join(" · ")),
    );
    button.onclick = () => seek(update.time, true);
    row.append(button);
    $("events").append(row);
  }
  seek(run.duration);
}

for (const row of runs) {
  const button = element("button", row.outcome === "found" ? "" : "failed", row.id);
  const label = row.outcome === "found" ? "Found" : "Not found";
  button.title = `${row.id} · ${label} · ${row.timeout} s limit`;
  button.setAttribute("aria-label", button.title);
  button.onclick = () => loadRun(row);
  $("runs").append(button);
  for (const c of row.candidates.filter((c) => c.latency !== undefined)) {
    const link = element("button", "barrow");
    const bar = element("span", "bar");
    const fill = element("i", c.status);
    fill.style.width = `${(c.latency / 70) * 100}%`;
    bar.append(fill);
    link.append(
      element("span", "", `${row.id} · ${words[c.status]}`),
      bar,
      element("span", "value", `${c.latency.toFixed(2)} s`),
    );
    link.onclick = () => {
      loadRun(row);
      seek(c.end, true);
    };
    $("bars").append(link);
  }
}

$("scrub").oninput = (event) => seek(Number(event.target.value));
$("play").onclick = toggle;
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.target.matches("input,select"))
    return;
  if (event.code === "Space" && !event.target.matches("button,a")) toggle();
  else if (event.key === "ArrowLeft") step(-1);
  else if (event.key === "ArrowRight") step(1);
  else if (event.key === "Home") seek(0);
  else if (event.key === "End") seek(run.duration);
  else return;
  event.preventDefault();
});
loadRun(runs[0]);
