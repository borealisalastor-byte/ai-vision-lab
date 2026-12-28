# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check YOLO box decoding without loading model weights."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.postprocess import decode  # noqa: E402
from detection.preprocess import LetterboxMeta  # noqa: E402


# The original 100 x 50 image fills rows 25..75 in the model input.
META = LetterboxMeta(scale=1, pad_x=0, pad_y=25, size=100, original=(100, 50))


def output(*rows):
    return np.asarray(rows, dtype=np.float32).T[None, ...]


def test_padding_cannot_displace_a_real_box_at_the_detection_limit():
    raw = output([20, 10, 8, 8, 0.99], [30, 45, 20, 10, 0.85])
    found = decode(raw, META, max_detections=1)
    assert [d.box for d in found] == [(20, 15, 40, 25)]


def test_invalid_geometry_and_nonfinite_values_are_discarded():
    raw = output(
        [40, 50, 0, 12, 0.9],
        [40, 50, 12, -2, 0.9],
        [40, 50, np.inf, 12, 0.9],
        [np.nan, 50, 12, 12, 0.9],
        [40, 50, 12, 12, np.inf],
        [40, 50, 12, 12, np.nan],
    )
    with np.errstate(all="raise"):
        assert decode(raw, META) == []


def test_border_boxes_keep_visible_area_and_class_aware_suppression():
    raw = output(
        [5, 25, 20, 20, 0.9, 0.0],
        [5, 25, 20, 20, 0.8, 0.0],
        [5, 25, 20, 20, 0.0, 0.7],
    )
    found = decode(raw, META)
    assert [(d.class_id, d.box) for d in found] == [
        (0, (0, 0, 15, 10)),
        (1, (0, 0, 15, 10)),
    ]
