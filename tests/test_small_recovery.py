# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small Recovery regression tests. No detector weights required."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_recovery import compare
from small_recovery import CONFIG, may_recover, photo, recover


def box(score, side=20, cls=1, offset=0):
    return {"box": [offset, 0, offset + side, side], "score": score, "class_id": cls}


def apply(x, groups, strict=True):
    return recover(x, groups, *CONFIG, 100000, strict=strict)


class RecoveryTests(unittest.TestCase):
    def test_skip_only_if_no_possible_x_support(self):
        self.assertFalse(may_recover([], 100000))
        self.assertFalse(may_recover([box(0.09), box(0.37), box(0.3, side=45)], 100000))
        self.assertTrue(may_recover([box(0.10, side=44)], 100000))
        # A larger rejected box can still support a small box at exactly 50% IoU.
        x = [{"box": [0, 0, 40, 20], "class_id": 1, "score": 0.1}]
        m = [box(0.3)]
        self.assertTrue(may_recover(x, 40000))
        self.assertEqual(recover(x, [m, m, m], *CONFIG, 40000, strict=True), m)

    def test_lazy_photo_does_not_load_unneeded_models(self):
        base = box(0.8)
        image = MagicMock()
        image.width, image.height = 500, 200
        for strict in (False, True):
            for x, expected_calls in [([base], 1), ([base, box(0.2, offset=50)], 2)]:
                dual, deps = MagicMock(), MagicMock()
                dual.detect.side_effect = [x, []]
                deps.Image.open.return_value.__enter__.return_value = image
                with patch.dict(sys.modules, {"dual_detect": dual, "recall": deps}):
                    self.assertEqual(photo("sample.jpg", strict=strict), [base])
                self.assertEqual(dual.model_for.call_count, expected_calls)
                deps.Detector.assert_not_called()
                deps.HybridDetector.assert_not_called()

    def test_baseline_prefix_and_original_scores(self):
        original = box(0.37, offset=100)
        m = box(0.8)
        result = apply([original, box(0.1)], [[m], [box(0.15)], [box(0.15)]])
        self.assertEqual(result, [original, box(0.369)])
        self.assertEqual(m["score"], 0.8)

    def test_both_high_resolution_views_required(self):
        x = [box(0.3)]
        groups = [[box(0.26)], [box(0.7)], [], [box(0.4)], []]
        self.assertEqual(apply(x, groups, False), x)
        self.assertEqual(apply(x, groups), [])
        groups[-1] = [box(0.4, cls=2)]
        self.assertEqual(apply(x, groups), [])
        groups[-1] = [box(0.4, offset=30)]
        self.assertEqual(apply(x, groups), [])
        groups[-1] = [box(0.4)]
        self.assertEqual(apply(x, groups), apply(x, [groups[0], *groups[-2:]]))
        self.assertEqual(apply(x, groups), x)

    def test_tiny_boxes_need_stronger_agreement(self):
        for side, confidence, accepted in [
            (9, 0.24, False),
            (9, 0.25, True),
            (10, 0.15, True),
            (32, 0.9, False),
        ]:
            with self.subTest(side=side, confidence=confidence):
                groups = [[box(0.3, side)], [box(confidence, side)], [box(0.4, side)]]
                self.assertEqual(bool(apply([box(0.2, side)], groups)), accepted)

    def test_duplicate_and_conflicting_class(self):
        for cls in (1, 2):
            base = box(0.6, cls=cls)
            self.assertEqual(apply([base, box(0.31)], [[box(0.3)]] * 3), [base])

    def test_no_quorum_without_primary_models(self):
        self.assertFalse(apply([], [[box(0.4)]] * 3))
        self.assertFalse(apply([box(0.3)], [[], [box(0.3)], [box(0.3)]]))
        with self.assertRaises(ValueError):
            apply([box(0.3)], [[box(0.3)]])

    def test_added_precision_and_empty_baseline(self):
        row = {
            "image_id": "a",
            "group": "a",
            "width": 500,
            "height": 200,
            "truth": [{"box": [0, 0, 20, 20], "class_id": 1}],
        }
        report = compare([(row, [box(0.3)], [[box(0.3)]] * 5)], 0.5)
        self.assertEqual(report["strict"]["added_precision"], "100.00%")
        self.assertIsNone(report["baseline"]["added_precision"])
        self.assertEqual(report["baseline"]["f1"], "0.00%")


if __name__ == "__main__":
    unittest.main()
