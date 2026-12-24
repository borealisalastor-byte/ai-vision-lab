# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model-free checks for calibration, MRF inference and held-out evaluation."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from scene_reasoning import (Candidate, ExistenceFilter, PlattCalibration, Scene,
                             SceneModel, belief_propagation, match_candidates, spatial_edges)
from scene_experiment import calibration_metrics, detection_metrics, evaluate


def det(class_id=0, score=0.7, box=(5, 5, 15, 15)):
    return Candidate(box, class_id, score)


def scene(index, group, true=True):
    candidates = [det(0, 0.8), det(1, 0.6, (20, 20, 30, 30))]
    truth = candidates if true else []
    return Scene(str(index), group, 100, 100, candidates, truth)


class TestSceneReasoning(unittest.TestCase):
    def test_empty_and_disconnected(self):
        for values in ([], [0.1, 0.5, 0.9]):
            result, steps, converged = belief_propagation(values, [])
            np.testing.assert_array_equal(result, values)
            self.assertEqual(steps, 0)
            self.assertTrue(converged)

    def test_tree_marginals_match_enumeration(self):
        p = np.array([0.25, 0.64, 0.78])
        # Asymmetric matrices catch accidental transposition.
        edges = [(0, 1, np.array([[0.2, -0.1], [-0.4, 0.55]])),
                 (1, 2, np.array([[0.4, -0.25], [0.1, 0.7]]))]
        expected, total = np.zeros(3), 0.0
        for states in itertools.product((0, 1), repeat=3):
            weight = np.prod([p[i] if s else 1 - p[i] for i, s in enumerate(states)])
            weight *= np.exp(sum(f[states[i], states[j]] for i, j, f in edges))
            total += weight
            expected += weight * np.asarray(states)
        got, _, converged = belief_propagation(p, edges, 100, damping=0.4)
        self.assertTrue(converged)
        np.testing.assert_allclose(got, expected / total, atol=1e-6)

    def test_neutral_factor(self):
        p = [0.2, 0.8]
        actual, _, ok = belief_propagation(p, [(0, 1, np.zeros((2, 2)))])
        self.assertTrue(ok)
        np.testing.assert_allclose(actual, p)

    def test_calibrator_monotonic(self):
        scores = [0.1, 0.25, 0.4, 0.6, 0.75, 0.9] * 10
        targets = [0, 0, 0, 1, 1, 1] * 10
        calibrator = PlattCalibration.fit(scores, targets)
        p = calibrator.predict(np.linspace(0, 1, 200))
        self.assertTrue(np.all(np.diff(p) >= 0))
        self.assertLess(calibration_metrics(calibrator.predict(scores), targets)["nll"],
                        calibration_metrics(scores, targets)["nll"])

    def test_calibrator_requires_both_classes(self):
        with self.assertRaises(ValueError):
            PlattCalibration.fit([0.2, 0.5], [1, 1])

    def test_degree_and_distance_bounds(self):
        boxes = [det(i, box=(i, 1, i + 1, 2)) for i in range(10)]
        edges = spatial_edges(boxes, 100, 100, max_neighbors=2)
        degrees = [sum(i in edge for edge in edges) for i in range(10)]
        self.assertLessEqual(max(degrees), 2)
        self.assertEqual(spatial_edges([det(0), det(1, box=(80,80,90,90))], 100, 100), [])

    def test_unique_matching(self):
        s = Scene("x", "x", 100, 100, [det(score=0.8), det(score=0.9)], [det()])
        np.testing.assert_array_equal(match_candidates(s), [0, 1])

    def test_neutral_unseen_pairs_and_strength_zero(self):
        model = SceneModel.fit([scene(i, "fit", i % 2 == 0) for i in range(24)])
        unseen = [det(0), det(190, box=(20,20,30,30))]
        results = model.score(unseen, 100, 100)
        self.assertEqual(results["edges"], 0)
        self.assertEqual(results["calibrated"], results["context"])
        disabled = model.score(scene(0, "test").detections, 100, 100, strength=0)
        self.assertEqual(disabled["calibrated"], disabled["context"])

    def test_learned_factor_and_json_roundtrip(self):
        model = SceneModel.fit([scene(i, "fit", i % 2 == 0) for i in range(24)])
        self.assertIn("0:1", model.factors)
        self.assertGreater(model.factors["0:1"][1][1], model.factors["0:1"][0][1])
        restored = SceneModel.from_dict(json.loads(json.dumps(model.to_dict())))
        self.assertEqual(restored.to_dict(), model.to_dict())
        result = restored.score(scene(0, "test").detections, 100, 100)
        self.assertEqual(result["edges"], 1)
        self.assertTrue(result["converged"])

    def test_nonconverged_fallback(self):
        model = SceneModel(PlattCalibration(), {"0:1": [[1,-1],[-1,1]]}, [])
        result = model.score(scene(0, "test").detections, 100, 100, iterations=1)
        self.assertFalse(result["converged"])
        self.assertEqual(result["calibrated"], result["context"])

    def test_held_out_group_required(self):
        model = SceneModel.fit([scene(i, "train", i % 2 == 0) for i in range(24)])
        with self.assertRaises(ValueError):
            evaluate(model, [scene(25, "train")])
        r = evaluate(model, [scene(26, "held-out"), scene(27, "held-out", False)])
        self.assertEqual(set(r["variants"]), {"raw", "calibrated", "context"})
        self.assertEqual(r["images"], 2)

    def test_missing_ground_truth_reduces_ap(self):
        s = Scene("x", "x", 100, 100, [det()], [det(), det(1)])
        m = detection_metrics([s], [[0.95]])
        self.assertAlmostEqual(m["micro_ap"], 0.5)
        self.assertAlmostEqual(m["recall_at_threshold"], 0.5)

    def test_temporal_filter_transition(self):
        f = ExistenceFilter(probability=0.7, survival=0.9, birth=0.1, reference_prior=0.5)
        self.assertAlmostEqual(f.update(None), 0.66)
        self.assertGreater(f.update(0.9), 0.66)
        self.assertLess(f.update(0.01), 0.5)

    def test_extreme_inputs_are_finite(self):
        p, _, _ = belief_propagation([0.0, 1.0], [(0, 1, np.array([[2, -2], [-2, 2]]))])
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_invalid_schema(self):
        with self.assertRaises(ValueError):
            Candidate((0,0,0,0), 0, 1)
        with self.assertRaises(ValueError):
            SceneModel.from_dict({"schema_version": 2})


if __name__ == "__main__":
    unittest.main()
