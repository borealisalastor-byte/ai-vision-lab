# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regression tests for multi-scale detections and paired evaluation."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_recovery import compare_multiscale, compare_x960, verify_holdout
from multiscale_recovery import clusters, fuse, photo


def box(score, left=0, cls=1):
    return {"class_id": cls, "box": [left, 0, left + 30, 30], "score": score}


class MultiscaleTests(unittest.TestCase):
    def test_empty_and_weak_predictions(self):
        self.assertEqual(fuse([], [], []), [])
        self.assertEqual(fuse([box(0.1)], [box(0.1)], [box(0.1)]), [])

    def test_one_vote_per_view_and_no_reuse(self):
        views = [[box(0.9), box(0.75, 9)], [box(0.8, 5)], []]
        groups = list(clusters(views))
        self.assertEqual([len(g) for _, g in groups], [2, 1])
        self.assertEqual(fuse([], [box(0.2)] * 6, []), [])

    def test_class_and_location_must_match(self):
        views = [[box(0.9)], [box(0.8, cls=2)], [box(0.7, 50)]]
        self.assertEqual(len(list(clusters(views))), 3)
        results = fuse(*[views[0] + views[1] + views[2]] * 3)
        self.assertEqual([b["class_id"] for b in results], [1, 2, 1])

    def test_closest_box_wins_even_at_lower_score(self):
        views = [[box(0.9)], [box(0.8, 8), box(0.4, 2)], []]
        _, matched = next(clusters(views))
        self.assertEqual(matched[1], box(0.4, 2))

    def test_boundary_and_duplicate_suppression(self):
        self.assertEqual(len(list(clusters([[box(0.9)], [box(0.8, 8)]]))), 1)
        self.assertEqual(len(list(clusters([[box(0.9)], [box(0.8, 9)]]))), 2)
        views = [[box(0.9), box(0.7, 1)] for _ in range(3)]
        self.assertEqual(len(fuse(*views)), 1)

    def test_coordinates_and_scores_are_not_mutated(self):
        inputs = [[box(0.8)], [box(0.8, 3)], [box(0.8, 6)]]
        original = copy.deepcopy(inputs)
        (result,) = fuse(*inputs)
        self.assertEqual(inputs, original)
        self.assertAlmostEqual(result["score"], 0.8)
        self.assertGreater(result["box"][0], 0)
        self.assertLess(result["box"][0], 6)

    def test_score_and_localization_have_distinct_weights(self):
        (result,) = fuse([box(0.6)], [box(0.3, 3)], [box(0.6, 6)])
        self.assertAlmostEqual(result["score"], 0.60)
        self.assertAlmostEqual(result["box"][0], 3)
        self.assertEqual(fuse([], [], [box(0.7)]), [])

    def test_two_views_do_not_double_count_medium_confidence(self):
        detail = box(0.75)
        self.assertEqual(fuse([], [box(0.99)], [detail]), [])
        (d,) = fuse([], [], [box(0.8)])
        self.assertAlmostEqual(d["score"], 0.32)
        (d,) = fuse([box(0.5)], [box(0.85)], [box(0.5, 5)])
        self.assertAlmostEqual(d["score"], 0.5)

    def test_photo_reuses_medium_model(self):
        dual = MagicMock()
        dual.model_for.side_effect = ["large", "medium"]
        dual.detect.side_effect = [[box(0.9)], [box(0.9)], [box(0.9)]]
        with patch.dict(sys.modules, {"dual_detect": dual}):
            self.assertEqual(len(photo("file.jpg")), 1)
        self.assertEqual(dual.model_for.call_args_list, [call("x"), call("m")])
        self.assertEqual(
            dual.detect.call_args_list,
            [
                call("large", "file.jpg"),
                call("medium", "file.jpg"),
                call("medium", "file.jpg", imgsz=1152, rect=True),
            ],
        )

    def test_extra_scale_reuses_x_model_and_maps_to_original_image(self):
        dual = MagicMock()
        dual.model_for.side_effect = ["large", "medium"]
        dual.detect.side_effect = [[box(0.9)], [box(0.9, 4)], [box(0.9)], [box(0.9)]]
        with patch.dict(sys.modules, {"dual_detect": dual}):
            (result,) = photo("file.jpg", x960=True)
        self.assertEqual(dual.model_for.call_args_list, [call("x"), call("m")])
        self.assertEqual(
            dual.detect.call_args_list,
            [
                call("large", "file.jpg"),
                call("large", "file.jpg", imgsz=960, rect=True),
                call("medium", "file.jpg"),
                call("medium", "file.jpg", imgsz=1152, rect=True),
            ],
        )
        self.assertAlmostEqual(result["score"], 0.9)
        self.assertTrue(0 < result["box"][0] < 4)

    def test_missing_pass_is_distinct_from_empty_predictions(self):
        views = [[box(0.53)], [], []]
        self.assertEqual(fuse(*views), fuse(*views, x960=None))
        self.assertEqual(len(fuse(*views)), 1)
        self.assertFalse(fuse(*views, x960=[]))

    def test_extra_scale_can_restore_a_miss_and_drop_a_false_positive(self):
        row = {
            "image_id": "photo.jpg",
            "group": "photo",
            "width": 500,
            "height": 300,
            "truth": [box(1), box(1, 100)],
        }
        x = [box(0.9), box(0.53, 50), box(0.3, 100)]
        m = [box(0.9), box(0.28, 100)]
        extra = [box(0.9), box(0.92, 100)]
        data = [(row, x, m, m, extra)]
        original = copy.deepcopy(data)
        report = compare_x960(data, 0.5)
        self.assertEqual(report["multiscale"]["precision"], "50.00%")
        self.assertEqual(report["multiscale"]["recall"], "50.00%")
        self.assertEqual(report["x960"]["precision"], "100.00%")
        self.assertEqual(report["x960"]["recall"], "100.00%")
        self.assertEqual(data, original)

    def test_extra_scale_rejects_wrong_manifest(self):
        with self.assertRaisesRegex(ValueError, "2029"):
            verify_holdout(["a.jpg"] * 96, x960=True)

    def test_paired_scoring_rematches_and_counts_misses(self):
        row = {
            "image_id": "a",
            "group": "a",
            "width": 200,
            "height": 200,
            "truth": [box(1), box(1, 100)],
        }
        data = [
            (row, [box(0.9), box(0.4, 50)], [[box(0.9)], [], [], [], []], [box(0.9)])
        ]
        metrics = compare_multiscale(data, 0.50)
        self.assertEqual(metrics["recovery"]["precision"], "50.00%")
        self.assertEqual(metrics["multiscale"]["precision"], "100.00%")
        self.assertEqual(metrics["multiscale"]["recall"], "50.00%")
        self.assertEqual(
            metrics["paired_95pct_interval_pp"]["precision"], ["+50.00"] * 2
        )
        self.assertEqual(metrics["paired_95pct_interval_pp"]["recall"], ["+0.00"] * 2)

    def test_empty_predictions_and_bad_manifest(self):
        row = {
            "image_id": "a",
            "group": "a",
            "width": 200,
            "height": 200,
            "truth": [box(1)],
        }
        report = compare_multiscale([(row, [], [[]] * 5, [])], 0.50)
        self.assertIsNone(report["paired_95pct_interval_pp"])
        self.assertEqual(report["multiscale"]["miss"], "100.00%")
        with self.assertRaises(ValueError):
            verify_holdout(["a.jpg"] * 96)


if __name__ == "__main__":
    unittest.main()
