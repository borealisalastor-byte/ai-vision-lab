# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a synthetic camera-pan clip so tracking can be demonstrated without
shipping a real video of people.

The canvas is two public sample photos side by side; a 960x720 window slides
across it, so objects enter and leave the frame exactly like a slow camera pan.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection.video import H264Writer  # noqa: E402

FRAME_W, FRAME_H = 960, 720
FPS = 24
SECONDS = 5


def cover(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize + centre-crop to exactly width x height."""
    scale = max(width / image.width, height / image.height)
    resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def main() -> None:
    left = cover(Image.open(ROOT / "samples" / "zidane.jpg").convert("RGB"), FRAME_W, FRAME_H)
    right = cover(Image.open(ROOT / "samples" / "bus.jpg").convert("RGB"), FRAME_W, FRAME_H)

    canvas = Image.new("RGB", (FRAME_W * 2, FRAME_H))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (FRAME_W, 0))

    out = ROOT / "samples" / "demo_pan.mp4"
    frames = FPS * SECONDS

    writer = H264Writer(out, FPS, FRAME_W, FRAME_H)
    for i in range(frames):
        offset = round((canvas.width - FRAME_W) * i / (frames - 1))
        window = canvas.crop((offset, 0, offset + FRAME_W, FRAME_H))
        writer.write(np.asarray(window))
    path = writer.close()
    out = path
    size_mb = path.stat().st_size / 1e6
    print(f"wrote {out.relative_to(ROOT)}  {FRAME_W}x{FRAME_H}  {frames} frames @ {FPS} fps  {size_mb:.1f} MB")


if __name__ == "__main__":
    main()