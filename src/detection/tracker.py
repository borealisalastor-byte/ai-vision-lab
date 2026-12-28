# SPDX-License-Identifier: AGPL-3.0-or-later
"""SORT-style multi-object tracker: Kalman motion model + Hungarian IoU matching.

Detection gives you boxes per frame. A tracker gives you *identity*: the same
chair keeps id 7 while it moves, and the id survives a few frames of occlusion.

Design notes
------------
* State is ``(cx, cy, w, h)`` plus their velocities, a constant-velocity model.
  Using width/height instead of the original SORT aspect-ratio state keeps the
  covariance well conditioned when an object changes shape.
* Matching is class-aware: a ``Cup`` box never inherits a ``Bowl`` track, which
  removes the most common source of id switches in open-vocabulary detection.
* Assignment is Hungarian (optimal) with a greedy fallback if SciPy is absent.
* Tracks are *tentative* until they collect ``min_hits`` associations, so a
  one-frame false positive never reaches the UI as a stable id.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

try:  # SciPy is optional: the greedy path keeps the module usable without it.
    from scipy.optimize import linear_sum_assignment

    _HAS_SCIPY = True
except Exception:  # pragma: no cover - exercised only on minimal installs
    linear_sum_assignment = None
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def xyxy_to_cxcywh(box: Iterable[float]) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in box)
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], dtype=np.float64)


def cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = state[:4]
    w = max(float(w), 1.0)
    h = max(float(h), 1.0)
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float64)


def box_iou(box: Iterable[float], others: np.ndarray) -> np.ndarray:
    """IoU of one ``xyxy`` box against an ``(N, 4)`` array."""
    a = np.asarray(list(box), dtype=np.float64)
    others = np.asarray(others, dtype=np.float64).reshape(-1, 4)
    if others.size == 0:
        return np.zeros((0,), dtype=np.float64)
    ix1 = np.maximum(a[0], others[:, 0])
    iy1 = np.maximum(a[1], others[:, 1])
    ix2 = np.minimum(a[2], others[:, 2])
    iy2 = np.minimum(a[3], others[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
    area_b = np.clip(others[:, 2] - others[:, 0], 0, None) * np.clip(
        others[:, 3] - others[:, 1], 0, None
    )
    union = area_a + area_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


# --------------------------------------------------------------------------- #
# Kalman filter
# --------------------------------------------------------------------------- #
class KalmanBoxFilter:
    """Constant-velocity Kalman filter over ``(cx, cy, w, h)``."""

    def __init__(self, box: Iterable[float]) -> None:
        cx, cy, w, h = xyxy_to_cxcywh(box)
        size = float(max(w, h, 1.0))
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)

        pos_sigma = 0.10 * size
        vel_sigma = 0.60 * size
        self.P = np.diag([pos_sigma**2] * 4 + [vel_sigma**2] * 4)

        self.Q = np.diag([(0.02 * size) ** 2] * 4 + [(0.06 * size) ** 2] * 4)
        self.R = np.diag([(0.05 * size) ** 2] * 4)

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return cxcywh_to_xyxy(self.x)

    def update(self, box: Iterable[float]) -> None:
        z = xyxy_to_cxcywh(box)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

    @property
    def box(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.x)


# --------------------------------------------------------------------------- #
# Track
# --------------------------------------------------------------------------- #
@dataclass
class Track:
    """One tracked object: stable id, class, smoothed box, score and trail."""

    track_id: int
    class_id: int
    box: np.ndarray
    score: float
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    confirmed: bool = False
    first_frame: int = 0
    last_frame: int = 0
    trail: deque = field(default_factory=lambda: deque(maxlen=48))

    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.track_id,
            "class_id": self.class_id,
            "score": round(float(self.score), 4),
            "box": [round(float(v), 1) for v in self.box],
            "hits": self.hits,
            "age": self.age,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "trail": [[round(float(x), 1), round(float(y), 1)] for x, y in self.trail],
        }


class _TrackState(Track):
    """Internal track that also carries its filter (not part of the public API)."""

    filter: KalmanBoxFilter = None  # type: ignore[assignment]
    # Unlike time_since_update, this only counts frames the detector examined.
    missed_detections: int = 0


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #
class SortTracker:
    """Frame-to-frame multi-object tracker with persistent ids.

    Parameters
    ----------
    iou_threshold:
        Minimum IoU between a predicted box and a detection to count as a match.
    max_age:
        Consecutive detection passes a track may miss before it is retired.
    min_hits:
        Associations needed before a track is reported as confirmed.
    trail_length:
        Number of past centres kept for drawing motion trails.
    """

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_age: int = 8,
        min_hits: int = 3,
        trail_length: int = 48,
        score_momentum: float = 0.6,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.trail_length = int(trail_length)
        self.score_momentum = float(score_momentum)
        self.frame_index = 0
        self._next_id = 1
        self._tracks: list[_TrackState] = []

    # -- helpers --------------------------------------------------------- //
    @staticmethod
    def _unpack(detection: Any) -> tuple[np.ndarray, float, int]:
        if isinstance(detection, dict):
            box = detection.get("box")
            score = detection.get("score", 0.0)
            class_id = detection.get("class_id", detection.get("cls", 0))
        else:
            box = detection.box
            score = detection.score
            class_id = detection.class_id
        return np.asarray(list(box), dtype=np.float64), float(score), int(class_id)

    def _associate(
        self, predicted: list[np.ndarray], dets: list[tuple[np.ndarray, float, int]]
    ) -> list[tuple[int, int]]:
        """Return matched ``(track_index, detection_index)`` pairs."""
        if not predicted or not dets:
            return []

        det_boxes = np.array([d[0] for d in dets], dtype=np.float64)
        det_classes = np.array([d[2] for d in dets], dtype=np.int64)
        cost = np.full((len(predicted), len(dets)), 1e6, dtype=np.float64)

        for t, box in enumerate(predicted):
            ious = box_iou(box, det_boxes)
            same_class = det_classes == self._tracks[t].class_id
            valid = same_class & (ious >= self.iou_threshold)
            cost[t, valid] = 1.0 - ious[valid]

        if _HAS_SCIPY:
            rows, cols = linear_sum_assignment(cost)
            pairs = list(zip(rows.tolist(), cols.tolist()))
        else:  # pragma: no cover - greedy fallback
            order = np.argsort(cost, axis=None)
            used_rows, used_cols, pairs = set(), set(), []
            for flat in order:
                r, c = divmod(int(flat), cost.shape[1])
                if r in used_rows or c in used_cols:
                    continue
                used_rows.add(r)
                used_cols.add(c)
                pairs.append((r, c))

        return [(r, c) for r, c in pairs if cost[r, c] < 1e6]

    # -- main API -------------------------------------------------------- //
    def reset(self) -> None:
        self.frame_index = 0
        self._next_id = 1
        self._tracks.clear()

    def _advance(self, frame_index: int | None) -> list[np.ndarray]:
        self.frame_index = self.frame_index + 1 if frame_index is None else int(frame_index)
        predicted = []
        for track in self._tracks:
            predicted.append(track.filter.predict())
            track.age += 1
            track.time_since_update += 1
        return predicted

    def predict_only(self, frame_index: int | None = None) -> list[Track]:
        """Advance motion on a skipped frame without recording a hit or a miss.

        Only extrapolate confirmed tracks visible on the last detection pass.
        An actual pass with no detections must call update([]) instead.
        """
        predicted = self._advance(frame_index)
        visible = []
        for track, box in zip(self._tracks, predicted):
            track.box = box
            if track.confirmed and track.missed_detections == 0:
                track.trail.append(track.center())
                visible.append(track)
        return visible

    def update(self, detections: Iterable[Any], frame_index: int | None = None) -> list[Track]:
        """Advance one detection frame and return confirmed, visible tracks."""
        dets = [self._unpack(d) for d in detections]
        predicted = self._advance(frame_index)
        pairs = self._associate(predicted, dets)
        matched_dets: set[int] = set()

        for track_idx, det_idx in pairs:
            track = self._tracks[track_idx]
            box, score, _ = dets[det_idx]
            track.filter.update(box)
            track.box = track.filter.box
            track.score = self.score_momentum * track.score + (1 - self.score_momentum) * score
            track.hits += 1
            track.time_since_update = 0
            track.last_frame = self.frame_index
            track.trail.append(track.center())
            if not track.confirmed and track.hits >= self.min_hits:
                track.confirmed = True
            matched_dets.add(det_idx)

        for det_idx, (box, score, class_id) in enumerate(dets):
            if det_idx in matched_dets:
                continue
            state = _TrackState(
                track_id=self._next_id,
                class_id=class_id,
                box=box.copy(),
                score=score,
                hits=1,
                age=1,
                time_since_update=0,
                confirmed=self.min_hits <= 1,
                first_frame=self.frame_index,
                last_frame=self.frame_index,
                trail=deque(maxlen=self.trail_length),
            )
            state.filter = KalmanBoxFilter(box)
            state.trail.append(state.center())
            self._tracks.append(state)
            self._next_id += 1

        kept: list[_TrackState] = []
        for track in self._tracks:
            if track.time_since_update == 0:
                track.missed_detections = 0
            else:
                track.missed_detections += 1
                if not track.confirmed or track.missed_detections > self.max_age:
                    continue
            kept.append(track)
        self._tracks = kept

        visible = [t for t in self._tracks if t.confirmed and t.time_since_update == 0]
        visible.sort(key=lambda t: t.track_id)
        return visible

    # -- reporting ------------------------------------------------------- //
    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    def summary(self) -> list[dict[str, Any]]:
        """Per-track lifetime summary, useful for reports and tests."""
        rows = []
        for track in self._tracks:
            rows.append(
                {
                    "id": track.track_id,
                    "class_id": track.class_id,
                    "frames": track.hits,
                    "first_frame": track.first_frame,
                    "last_frame": track.last_frame,
                    "score": round(float(track.score), 4),
                    "confirmed": track.confirmed,
                }
            )
        return rows
