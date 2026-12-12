"""Plot recorded verification intervals on a common mission clock."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "verified": "#11846e",
    "rejected": "#526f88",
    "timeout": "#d47436",
    "busy": "#a44924",
}


def chart(runs: list[dict]) -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="350" viewBox="0 0 1080 350">',
        "<title>Mission time with verification intervals in seconds</title>",
        '<rect width="1080" height="350" rx="16" fill="#f1f6f7"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#152f40">',
    ]

    def box(x, y, width, height, fill):
        parts.append(
            f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" '
            f'rx="3" fill="{fill}"/>'
        )

    def text(x, y, label, size=17, color="#152f40", anchor="start"):
        parts.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}">{label}</text>'
        )

    def col(seconds):
        return 100 + seconds * 4.55

    text(32, 40, "Elapsed mission time", 24)
    for pos, label, fill in [
        (426, "Other time", "#c4d6df"),
        (570, "Rejected", COLORS["rejected"]),
        (701, "Verified", COLORS["verified"]),
        (820, "Timeout", COLORS["timeout"]),
        (942, "Busy", COLORS["busy"]),
    ]:
        box(pos, 25, 16, 16, fill)
        text(pos + 24, 40, label)
    for t in range(0, 181, 30):
        parts.append(f'<path d="M{col(t)} 93V310" stroke="#cad8db" stroke-dasharray="4 5"/>')
        text(col(t), 80, f"{t} s", 16, "#486372", "middle")
    for i, run in enumerate(runs):
        y = 104 + i * 54
        text(32, y + 23, run["id"], 20)
        box(col(0), y, col(run["duration"]) - col(0), 32, "#c4d6df")
        text(col(run["duration"]) + 12, y + 22, f"{run['duration']:.1f} s")
        for c in run["candidates"]:
            if "latency" not in c:
                continue
            width = col(c["end"]) - col(c["start"])
            box(col(c["start"]), y, max(width, 3), 32, COLORS[c["status"]])
            if width > 90:
                text(
                    col(c["start"]) + width / 2,
                    y + 22,
                    f"{c['latency']:.1f} s",
                    17,
                    "white",
                    "middle",
                )
    text(
        32,
        333,
        "Intervals can overlap navigation. The 0.20 s busy response is widened for visibility.",
        16,
        "#486372",
    )
    return "\n".join([*parts, "</g></svg>", ""])


if __name__ == "__main__":
    raw = (ROOT / "replay/missions.js").read_text(encoding="utf-8").strip()
    runs = json.loads(raw.removeprefix("window.JACKAL_RUNS = ").removesuffix(";"))
    (ROOT / "docs/assets/verification.svg").write_text(chart(runs), encoding="utf-8")
