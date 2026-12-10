# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hybrid detector: COCO person boxes + 191-class open-vocabulary objects."""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

import numpy as np

from .detector import Detector
from .coco_map import COCO_TO_VESTRA
from .labels import NAMES
from .postprocess import Detection, class_aware_nms

PERSON_ID = NAMES.index("Person")


class HybridDetector:
    """Combine a fast COCO detector (people, common objects) with YOLO-World.

    The group-photo failure mode is small people: the 191-class open-vocabulary
    model scores them too low, while a supervised COCO detector finds them
    reliably. Person boxes from COCO are merged with the world-model detections.
    """

    def __init__(
        self,
        world_path: str | Path,
        coco_path: str | Path,
        world_size: int = 480,
        coco_size: int = 640,
        num_threads: int | None = None,
    ) -> None:
        # One shared thread budget for both sessions: they run sequentially, so
        # splitting the cores between them avoids oversubscription.
        self.world = Detector(world_path, size=world_size, num_threads=num_threads)
        self.coco = Detector(coco_path, size=coco_size, num_threads=num_threads)

    def warmup(self) -> None:
        self.world.warmup()
        self.coco.warmup()

    def detect(self, image: Image.Image, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
        started = time.perf_counter()
        world_dets, _ = self.world.detect(image, conf_threshold, iou_threshold)
        coco_dets, _ = self.coco.detect(image, conf_threshold, iou_threshold)

        detections = list(world_dets)
        for det in coco_dets:
            target = COCO_TO_VESTRA.get(det.class_id)
            if target is not None:
                detections.append(Detection(det.box, det.score, target))

        boxes = np.array([d.box for d in detections], dtype="float32")
        scores = np.array([d.score for d in detections], dtype="float32")
        classes = np.array([d.class_id for d in detections], dtype="int64")
        keep = class_aware_nms(boxes, scores, classes, max(iou_threshold, 0.5))
        merged = [Detection(tuple(float(v) for v in boxes[i]), float(scores[i]), int(classes[i])) for i in keep]
        merged.sort(key=lambda d: d.score, reverse=True)
        return merged, (time.perf_counter() - started) * 1000
