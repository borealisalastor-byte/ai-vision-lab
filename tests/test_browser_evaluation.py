# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check Studio's small-object evaluation without loading an ONNX model."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_browser import small_recall


class BrowserEvaluationTests(unittest.TestCase):
    def test_large_object_gets_its_best_match_before_counting_small_objects(self):
        small = {"class_id": 1, "box": [0, 0, 10, 10]}
        large = {"class_id": 1, "box": [0, 0, 12, 12]}
        row = {"width": 100, "height": 100, "truth": [small, large]}
        first = dict(large, score=0.9)
        second = dict(small, score=0.6)
        pairs = [(row, [first], [second, first])]
        self.assertEqual(small_recall(pairs, 1, 0.5), "0.00%")
        self.assertEqual(small_recall(pairs, 2, 0.5), "100.00%")

    def test_class_and_iou_are_required_and_a_box_counts_only_once(self):
        small = {"class_id": 1, "box": [0, 0, 10, 10]}
        row = {"width": 100, "height": 100, "truth": [small]}
        wrong = dict(small, class_id=2, score=0.9)
        shifted = dict(small, box=[2, 0, 12, 10], score=0.8)
        pairs = [(row, [wrong], [shifted, shifted])]
        self.assertEqual(small_recall(pairs, 1, 0.5), "0.00%")
        self.assertEqual(small_recall(pairs, 2, 0.5), "100.00%")
        self.assertEqual(small_recall(pairs, 2, 0.75), "0.00%")
