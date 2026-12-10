# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small video-writer helper.

OpenCV's bundled MPEG-4 Part 2 encoder writes files that Chrome and Firefox
refuse to play ("no supported source"). When ffmpeg is on PATH we pipe raw
frames into libx264 with `yuv420p` + `faststart`, which plays everywhere; if it
is missing we fall back to OpenCV so the scripts still run.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


class H264Writer:
    def __init__(self, path: str | Path, fps: float, width: int, height: int) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._proc: subprocess.Popen | None = None
        self._cv: cv2.VideoWriter | None = None

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            command = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}", "-r", f"{self.fps}",
                "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(self.path),
            ]
            try:
                self._proc = subprocess.Popen(command, stdin=subprocess.PIPE)
            except OSError:
                self._proc = None

        if self._proc is None:
            self.path = self.path.with_suffix(".avi")
            self._cv = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"XVID"), self.fps, (self.width, self.height)
            )
            if not self._cv.isOpened():
                raise RuntimeError("no usable video encoder: install ffmpeg or OpenCV with XVID")

    def write(self, frame_rgb: np.ndarray) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame_rgb, dtype=np.uint8).tobytes())
        else:
            self._cv.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

    def close(self) -> Path:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=120)
            self._proc = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None
        return self.path

    def __enter__(self) -> "H264Writer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()