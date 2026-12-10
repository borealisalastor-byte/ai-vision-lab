# SPDX-License-Identifier: AGPL-3.0-or-later
"""Thin ONNX Runtime wrapper around the YOLO11n detector."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .postprocess import Detection, decode
from .preprocess import letterbox


def default_threads() -> int:
    """Intra-op thread count for one session.

    ONNX Runtime defaults to one worker per core. With two sessions alive (the
    hybrid pipeline keeps YOLO-World and COCO loaded together) that becomes
    2 x 32 spinning threads on a many-core laptop, and throughput collapses.
    A small fixed pool keeps both sessions well behaved on one CPU.
    """
    return max(1, min(4, os.cpu_count() or 1))


class Detector:
    def __init__(
        self,
        model_path: str | Path,
        providers: list[str] | None = None,
        size: int = 480,
        num_threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.size = size
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"model not found: {self.model_path}. Run `python scripts/fetch_model.py` first."
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(num_threads or default_threads())
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path), options, providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def warmup(self, runs: int = 1) -> None:
        dims = (1, 3, self.size, self.size)
        dummy = np.zeros(dims, dtype=np.float32)
        for _ in range(runs):
            self.session.run([self.output_name], {self.input_name: dummy})

    def detect(
        self,
        image: Image.Image,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> tuple[list[Detection], float]:
        tensor, meta = letterbox(image, self.size)
        started = time.perf_counter()
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        detections = decode(output, meta, conf_threshold, iou_threshold)
        return detections, elapsed_ms