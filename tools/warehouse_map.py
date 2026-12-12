"""Render the occupied cells of the bundled Clearpath grid as a scalable overlay."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "replay/maps"


def warehouse_svg(grid: bytes) -> str:
    header, pixels = grid.split(b"\n255\n", 1)
    width, height = map(int, header.splitlines()[-1].split())
    if not header.startswith(b"P5\n") or len(pixels) != width * height:
        raise ValueError("Expected the bundled 8-bit PGM grid")
    # The map is trinary. Ignore unknown and free cells. Slightly thicken
    # occupied cells so that the walls stay visible on small screens.
    lines = []
    for y in range(height):
        row = pixels[y * width : (y + 1) * width]
        segments = (f"M{m.start()} {y}h{len(m[0])}" for m in re.finditer(rb"\x00+", row))
        lines.append("".join(segments))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">\n'
        "<title>Clearpath warehouse · occupied cells</title>\n"
        "<!-- Adapted from clearpath_nav2_demos. Copyright 2023 clearpathrobotics. See LICENSE. -->\n"
        '<path stroke="#546f82" stroke-width="2.5" stroke-linecap="round" '
        'fill="none" transform="translate(0 .5)" d="\n'
        + "\n".join(line for line in lines if line)
        + '"/>\n</svg>\n'
    )


if __name__ == "__main__":
    (ROOT / "warehouse.svg").write_text(warehouse_svg((ROOT / "warehouse.pgm").read_bytes()))
