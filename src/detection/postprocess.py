# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode YOLO11 raw output into boxes, class-aware NMS and image-space detections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocess import LetterboxMeta


@dataclass
class Detection:
    box: tuple[float, float, float, float]
    score: float
    class_id: int

    def as_dict(self) -> dict:
        return {"box": [round(v, 1) for v in self.box], "score": round(self.score, 4), "class_id": self.class_id}


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    cx, cy, w, h = boxes.T
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def class_aware_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS per class so overlapping objects of different types survive."""
    keep: list[int] = []
    for class_id in np.unique(classes):
        indices = np.where(classes == class_id)[0]
        order = indices[np.argsort(scores[indices])[::-1]]
        while order.size:
            current = int(order[0])
            keep.append(current)
            if order.size == 1:
                break
            remaining = order[1:]
            overlaps = _iou(boxes[current], boxes[remaining])
            order = remaining[overlaps <= iou_threshold]
    return keep


def decode(
    output: np.ndarray,
    meta: LetterboxMeta,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
) -> list[Detection]:
    """Turn the (1, 84, 8400) tensor into image-space detections."""
    predictions = np.squeeze(output, axis=0).T  # (anchors, 4 + classes)
    boxes = predictions[:, :4]
    class_scores = predictions[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)

    # Check the raw coordinates before clipping can turn infinities into edges.
    mask = (scores >= conf_threshold) & np.isfinite(scores) & np.isfinite(boxes).all(axis=1)
    if not np.any(mask):
        return []

    boxes = _xywh_to_xyxy(boxes[mask])
    scores = scores[mask]
    class_ids = class_ids[mask]

    # Undo letterbox padding and scaling.
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - meta.pad_x) / meta.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - meta.pad_y) / meta.scale
    width, height = meta.original
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)

    # An anchor entirely in the padding collapses at the image boundary.
    # Drop it before NMS and the global limit can displace a visible detection.
    visible = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, class_ids = boxes[visible], scores[visible], class_ids[visible]

    keep = class_aware_nms(boxes, scores, class_ids, iou_threshold)
    keep = sorted(keep, key=lambda index: scores[index], reverse=True)[:max_detections]

    return [Detection(tuple(float(v) for v in boxes[i]), float(scores[i]), int(class_ids[i])) for i in keep]
