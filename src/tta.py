"""Test-time augmentation helpers."""

from __future__ import annotations

import numpy as np

SHIFTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


def tta_predict(model, images: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Average predictions over the identity and four 1-pixel shifts."""
    total = np.zeros((len(images), model.output_shape[-1]), dtype="float32")
    for dy, dx in SHIFTS:
        shifted = np.roll(images, shift=(dy, dx), axis=(1, 2)) if (dy or dx) else images
        total += model.predict(shifted, batch_size=batch_size, verbose=0)
    return total / len(SHIFTS)