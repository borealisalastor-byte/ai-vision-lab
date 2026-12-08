# SPDX-License-Identifier: AGPL-3.0-or-later
"""Letterbox preprocessing that matches the Ultralytics export contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class LetterboxMeta:
    scale: float
    pad_x: float
    pad_y: float
    size: int
    original: tuple[int, int]


def letterbox(
    image: Image.Image,
    size: int = 480,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize with preserved aspect ratio, pad to a square, and build an NCHW tensor."""
    image = image.convert("RGB")
    width, height = image.size
    scale = size / max(width, height)
    new_w, new_h = int(round(width * scale)), int(round(height * scale))

    canvas = Image.new("RGB", (size, size), color)
    pad_x = (size - new_w) / 2
    pad_y = (size - new_h) / 2
    canvas.paste(image.resize((new_w, new_h), Image.BILINEAR), (int(pad_x), int(pad_y)))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = array.transpose(2, 0, 1)[np.newaxis, ...]
    meta = LetterboxMeta(scale=scale, pad_x=pad_x, pad_y=pad_y, size=size, original=(width, height))
    return tensor, meta