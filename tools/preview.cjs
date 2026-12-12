// Build a short README animation from the same A1 samples the viewer reads.
// No simulator, ROS node or model is started. See docs/recordings.md.
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { Resvg } = require("@resvg/resvg-js");
const { project, filename, snapshot } = require("../replay/playback.js");

global.window = {};
require("../replay/missions.js");
const run = window.JACKAL_RUNS.find((r) => r.id === "A1");
const dir = path.join(__dirname, "..", "replay");
const output = path.join(__dirname, "..", "docs/assets/mission.gif");
const uri = (mime, data) => `data:${mime};base64,${data.toString("base64")}`;
const photos = run.frames.map((_, i) =>
  uri("image/jpeg", fs.readFileSync(path.join(dir, filename(run.id, i)))),
);
const [first, second] = run.candidates;
const point = (x, y) =>
  project(x, y)
    .map((n) => n.toFixed(1))
    .join(",");
const pathPoints = run.route.map(([, x, y]) => point(x, y));
const grid = fs.readFileSync(path.join(dir, "maps/warehouse.svg"), "utf8");
const base = uri("image/png", new Resvg(grid).render().asPng());

function render(t, caption) {
  const { pose, frame, candidate, status } = snapshot(run, t);
  const { x, y, i, yaw } = pose;
  const trail = pathPoints
    .slice(0, i + 1)
    .concat(point(x, y))
    .join(" ");
  const mint = "#54e6be",
    amber = "#ffb266",
    white = "#f5fbff";
  const color = candidate && status !== "verified" ? amber : mint;
  const [l, top, r, b] = candidate?.box ?? [0, 0, 0, 0];
  const text = (x, y, body, size, fill, weight = "bold") =>
    `<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${fill}">${body}</text>`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1000" height="480" font-family="Arial, Helvetica, sans-serif">
    <defs>
      <pattern id="grid" width="66.6667" height="66.6667" patternUnits="userSpaceOnUse">
        <path d="M0 66V0H66" stroke="#28495c" stroke-width="1" fill="none"/>
      </pattern>
    </defs>
    <rect width="1000" height="480" fill="#0c1e2b"/>
    ${text(24, 34, "A1    /    WAREHOUSE ROUTE", 17, mint)}
    ${text(516, 34, "RGB CAMERA", 17, mint)}
    ${text(849, 34, `FRAME   ${String(frame + 1).padStart(2, "0")}  /  ${photos.length}`, 16, white)}
    <svg x="16" y="52" width="484" height="351" viewBox="0 335 1006 728" overflow="hidden">
      <rect y="335" width="1006" height="728" fill="#132e40"/>
      <rect y="335" width="1006" height="728" fill="url(#grid)"/>
      <image xlink:href="${base}" width="1006" height="1674"/>
      <polyline points="${pathPoints.join(" ")}" fill="none" stroke="#a8c1cf" stroke-dasharray="7 13" stroke-width="5"/>
      <polyline points="${trail}" fill="none" stroke="${mint}" stroke-linecap="round" stroke-linejoin="round" stroke-width="9"/>
      <g transform="translate(${pathPoints[0]})">
        <circle r="10" fill="#102b39" stroke="${mint}" stroke-width="6"/>
        ${text(28, 11, "START", 28, "#c2efde")}
      </g>
      <g transform="translate(${point(x, y)}) rotate(${(-yaw * 180) / Math.PI})">
        <path d="M0 0 120 -66Q155 0 120 66Z" fill="${amber}" opacity=".25"/>
        <circle r="34" fill="#142839" stroke="${amber}" stroke-width="3"/>
        <path d="M27 0 -17 -18 -9 0 -17 18Z" fill="${amber}"/>
      </g>
    </svg>
    <svg x="516" y="52" width="468" height="351" viewBox="0 0 640 480">
      <image xlink:href="${photos[frame]}" width="640" height="480"/>
      <rect x="${l}" y="${top}" width="${r - l}" height="${b - top}" fill="none" stroke="${color}" stroke-width="4" stroke-dasharray="11 4"/>
    </svg>
    ${text(24, 448, `${t.toFixed(1)} s`, 21, color)}
    ${text(142, 448, caption, 21, white)}
    ${text(805, 448, "TIME COMPRESSED", 16, "#a8c1cf")}
    <path d="M24 466h952" stroke="#244458" stroke-width="4"/>
    <path d="M24 466h${(952 * t) / run.duration}" stroke="${color}" stroke-width="4"/>
  </svg>`;
  return new Resvg(svg).render().asPng();
}

const temp = fs.mkdtempSync(path.join(os.tmpdir(), "jackal-preview-"));
let count = 0;
function segment(start, end, n, caption) {
  for (let i = 0; i < n; i++) {
    const t = start + (end - start) * (i / n);
    fs.writeFileSync(path.join(temp, `${count++}.png`), render(t, caption));
  }
}

try {
  segment(run.frames[0], run.frames[first.frame], 54, "Moving toward the search waypoint");
  segment(run.frames[first.frame], first.end, 18, "Checking the distant red object");
  segment(first.end, first.end, 13, "First candidate rejected");
  segment(run.frames[second.frame], second.end, 18, "Checking a closer view");
  segment(second.end, run.duration, 5, "Backpack verified");
  segment(run.duration, run.duration, 22, "Found  /  Last seen location saved to the graph");
  const palette =
    "[0:v]format=rgb24,split[a][b];[a]palettegen=max_colors=240[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle";
  execFileSync("ffmpeg", [
    "-v",
    "error",
    "-y",
    "-framerate",
    "10",
    "-i",
    path.join(temp, "%d.png"),
    "-filter_complex",
    palette,
    "-gifflags",
    "+offsetting+transdiff",
    "-loop",
    "0",
    output,
  ]);
} finally {
  for (let i = 0; i < count; i++) fs.rmSync(path.join(temp, `${i}.png`), { force: true });
  fs.rmdirSync(temp);
}
