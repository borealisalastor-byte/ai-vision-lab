# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the SORT-style tracker.

Run with:  python tests/test_tracker.py
     or:  python -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.tracker import SortTracker, box_iou, cxcywh_to_xyxy  # noqa: E402


def det(box, score=0.9, class_id=0):
    return {"box": box, "score": score, "class_id": class_id}


def moving_box(frame: int, x0: float = 100.0, y0: float = 120.0, step: float = 6.0,
               w: float = 80.0, h: float = 100.0):
    x = x0 + step * frame
    y = y0 + step * 0.35 * frame
    return [x, y, x + w, y + h]


# --------------------------------------------------------------------------- #
def test_iou_basics():
    assert box_iou([0, 0, 10, 10], np.array([[0, 0, 10, 10]]))[0] == 1.0
    assert box_iou([0, 0, 10, 10], np.array([[20, 20, 30, 30]]))[0] == 0.0
    assert abs(box_iou([0, 0, 10, 10], np.array([[5, 0, 15, 10]]))[0] - 1 / 3) < 1e-6
    assert box_iou([0, 0, 10, 10], np.zeros((0, 4))).shape == (0,)


def test_state_round_trip():
    back = cxcywh_to_xyxy(np.array([50, 60, 20, 40, 0, 0, 0, 0], dtype=float))
    assert np.allclose(back, [40, 40, 60, 80])


def test_single_object_keeps_identity():
    tracker = SortTracker()
    seen_ids = set()
    for frame in range(40):
        tracks = tracker.update([det(moving_box(frame))], frame_index=frame)
        if frame < 2:  # min_hits=3: the track is tentative for two frames
            assert tracks == []
            continue
        assert len(tracks) == 1, f"frame {frame}: expected exactly one track"
        seen_ids.add(tracks[0].track_id)
        assert tracks[0].class_id == 0

    assert seen_ids == {1}, f"id switched: {seen_ids}"
    assert tracks[0].hits == 40
    assert len(tracks[0].trail) >= 30


def test_tentative_track_is_not_reported():
    tracker = SortTracker(min_hits=3)
    assert tracker.update([det(moving_box(0))], frame_index=0) == []
    assert tracker.update([det(moving_box(1))], frame_index=1) == []
    assert len(tracker.update([det(moving_box(2))], frame_index=2)) == 1


def test_two_objects_crossing_without_id_switch():
    """Two different classes cross: class-constrained matching keeps both ids."""
    tracker = SortTracker()
    ids_by_class: dict[int, set[int]] = {0: set(), 1: set()}
    for frame in range(30):
        a = moving_box(frame, x0=40, y0=100, step=10)          # left to right
        b = moving_box(frame, x0=340, y0=105, step=-10)        # right to left
        tracks = tracker.update([det(a, class_id=0), det(b, class_id=1)], frame_index=frame)
        if frame < 2:
            continue
        assert len(tracks) == 2
        for track in tracks:
            ids_by_class[track.class_id].add(track.track_id)
    assert len(ids_by_class[0]) == 1, ids_by_class
    assert len(ids_by_class[1]) == 1, ids_by_class
    assert ids_by_class[0] != ids_by_class[1]


def test_class_is_never_reassigned():
    tracker = SortTracker(min_hits=1)
    for frame in range(5):
        tracker.update([det(moving_box(frame), class_id=1)], frame_index=frame)
    mug_id = tracker.tracks[0].track_id
    visible = tracker.update([det(moving_box(5), class_id=2)], frame_index=5)
    # Only the fresh bowl is visible this frame; the mug is now coasting.
    assert [t.class_id for t in visible] == [2]
    assert sorted(t.class_id for t in tracker.tracks) == [1, 2]
    assert tracker.tracks[0].track_id == mug_id
    assert tracker.tracks[1].track_id != mug_id


def test_short_occlusion_recovers_same_id():
    tracker = SortTracker(max_age=8)
    for frame in range(12):
        tracker.update([det(moving_box(frame))], frame_index=frame)
    original = tracker.tracks[0].track_id

    for frame in range(12, 17):  # five frames with no detection
        assert tracker.update([], frame_index=frame) == []

    tracks = tracker.update([det(moving_box(17))], frame_index=17)
    assert len(tracks) == 1
    assert tracks[0].track_id == original, "id did not survive a 5-frame gap"


def test_long_occlusion_retires_track():
    tracker = SortTracker(max_age=3, min_hits=2)
    for frame in range(6):
        tracker.update([det(moving_box(frame))], frame_index=frame)
    for frame in range(6, 12):
        tracker.update([], frame_index=frame)
    tracks = tracker.update([det(moving_box(12))], frame_index=12)
    # Fresh detection must start tentative again, so nothing is visible on frame 12.
    assert tracks == []


def test_skipping_frames_cannot_confirm_a_single_detection():
    tracker = SortTracker(min_hits=3, max_age=0)
    assert tracker.update([det(moving_box(0))], frame_index=0) == []
    for frame in (1, 2):
        assert tracker.predict_only(frame_index=frame) == []
    track, = tracker.tracks
    assert (track.age, track.hits, track.time_since_update, track.last_frame) == (3, 1, 2, 0)
    assert tracker.update([det(moving_box(3))], frame_index=3) == []
    tracker.predict_only()
    tracker.predict_only()
    visible, = tracker.update([det(moving_box(6))])
    assert (visible.track_id, visible.hits, visible.last_frame) == (1, 3, 6)


def test_predictions_follow_motion_without_updating_detection_history():
    tracker = SortTracker(min_hits=2)
    tracker.update([det(moving_box(0))], frame_index=0)
    track, = tracker.update([det(moving_box(1), score=0.5)])
    center, score = track.center(), track.score
    predicted, = tracker.predict_only()
    assert predicted.center()[0] > center[0]
    assert predicted.trail[-1] == predicted.center()
    assert (predicted.hits, predicted.last_frame, predicted.score) == (2, 1, score)
    observed, = tracker.update([det(moving_box(3))])
    assert (observed.track_id, observed.hits, observed.age) == (1, 3, 4)


def test_skips_cannot_revive_a_miss_or_exhaust_the_miss_budget():
    tracker = SortTracker(min_hits=1, max_age=1)
    tracker.update([det(moving_box(0))], frame_index=0)
    assert tracker.update([]) == []
    assert tracker.predict_only() == []
    assert tracker.predict_only() == []
    recovered, = tracker.update([det(moving_box(4))])
    assert recovered.track_id == 1
    assert len(tracker.predict_only()) == 1
    tracker.update([])
    tracker.predict_only()
    assert len(tracker.tracks) == 1
    tracker.update([])
    assert tracker.tracks == []


def test_summary_shape():
    tracker = SortTracker()
    for frame in range(6):
        tracker.update([det(moving_box(frame))], frame_index=frame)
    rows = tracker.summary()
    assert len(rows) == 1
    assert set(rows[0]) >= {"id", "class_id", "frames", "first_frame", "last_frame", "score"}


def test_reset_clears_state():
    tracker = SortTracker()
    for frame in range(6):
        tracker.update([det(moving_box(frame))], frame_index=frame)
    tracker.reset()
    assert tracker.tracks == []
    tracks = tracker.update([det(moving_box(0))], frame_index=0)
    assert tracks == []  # tentative again


def main() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {name}: {error}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
