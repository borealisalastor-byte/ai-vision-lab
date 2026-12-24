# SPDX-License-Identifier: AGPL-3.0-or-later
"""Experimental candidate-level scene reasoning with a binary pairwise MRF.

This is deliberately independent of the detector and ONNX runtime. It cannot
recover an object which has no candidate box, or replace the proposed class.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area - intersection) if area > intersection else 0.0


@dataclass(frozen=True)
class Candidate:
    box: tuple[float, float, float, float]
    class_id: int
    score: float

    def __post_init__(self):
        if len(self.box) != 4 or not all(math.isfinite(v) for v in self.box):
            raise ValueError("box must contain four finite xyxy coordinates")
        if self.box[0] >= self.box[2] or self.box[1] >= self.box[3]:
            raise ValueError("box must have positive area")
        if type(self.class_id) is not int or not 0 <= self.class_id < 191:
            raise ValueError("class_id must be an integer in [0, 190]")
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("score must be in [0, 1]")

    @classmethod
    def from_dict(cls, row):
        return cls(tuple(row["box"]), row["class_id"], row.get("score", 1.0))


@dataclass
class Scene:
    image_id: str
    group: str
    width: int
    height: int
    detections: list[Candidate]
    truth: list[Candidate]

    def __post_init__(self):
        if not self.image_id or not self.group or self.width <= 0 or self.height <= 0:
            raise ValueError("scene needs an image_id, a split group and positive image dimensions")

    @classmethod
    def from_dict(cls, row):
        return cls(row["image_id"], row["group"], row["width"], row["height"],
                   [Candidate.from_dict(x) for x in row["detections"]],
                   [Candidate.from_dict(x) for x in row["truth"]])


def match_candidates(scene: Scene, threshold: float = 0.5) -> np.ndarray:
    """Fixed, raw-score-ordered, same-class one-to-one matches to ground truth.

    Labels stay fixed for all ablations; this avoids comparing different targets
    after score reordering. AP evaluation performs its own ranked matching.
    """
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    labels = np.zeros(len(scene.detections), dtype=int)
    used = set()
    for i in sorted(range(len(labels)), key=lambda j: (-scene.detections[j].score, j)):
        det = scene.detections[i]
        eligible = [(iou(det.box, gt.box), j) for j, gt in enumerate(scene.truth)
                    if gt.class_id == det.class_id and j not in used]
        if eligible:
            overlap, j = max(eligible)
            if overlap >= threshold:
                labels[i] = 1
                used.add(j)
    return labels


@dataclass(frozen=True)
class PlattCalibration:
    slope: float = 1.0
    intercept: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.slope) or self.slope < 0 or not math.isfinite(self.intercept):
            raise ValueError("invalid monotonic calibration coefficients")

    def predict(self, scores):
        return sigmoid(self.slope * logit(scores) + self.intercept)

    @classmethod
    def fit(cls, scores, labels, ridge: float = 0.02):
        """Monotone logistic calibration using damped, projected Newton steps."""
        y = np.asarray(labels, dtype=float)
        if not len(y) or np.unique(y).size != 2:
            raise ValueError("calibration needs both true and false positive candidates")
        X = np.column_stack([logit(scores), np.ones(len(y))])
        if len(X) != len(y) or ridge <= 0:
            raise ValueError("invalid calibration input")
        beta = np.array([1.0, 0.0])
        reg = np.diag([ridge, ridge * 0.1])
        def loss(b):
            z = X @ b
            return float(np.mean(np.logaddexp(0, z) - y * z) + 0.5 * b @ reg @ b)
        for _ in range(80):
            p = sigmoid(X @ beta)
            grad = X.T @ (p - y) / len(y) + reg @ beta
            curvature = p * (1 - p)
            hessian = (X.T * curvature) @ X / len(y) + reg
            step = np.linalg.solve(hessian, grad)
            scale = 1.0
            for _ in range(24):
                candidate = beta - scale * step
                candidate[0] = max(0.0, candidate[0])
                if loss(candidate) <= loss(beta) + 1e-12:
                    break
                scale *= 0.5
            else:
                break
            if np.max(np.abs(candidate - beta)) < 1e-8:
                beta = candidate
                break
            beta = candidate
        return cls(float(beta[0]), float(beta[1]))


def spatial_edges(detections, width, height, radius=0.3, max_neighbors=4):
    """Deterministic nearest-first, degree-bounded graph; normalized center distance.

    Same-class edges are omitted: overlapping duplicates already go through NMS.
    Using the same edge policy at fit and inference avoids a train/test mismatch.
    """
    if width <= 0 or height <= 0 or not 0 < radius <= 1 or max_neighbors < 1:
        raise ValueError("invalid graph settings")
    centers = [((d.box[0] + d.box[2]) / (2 * width),
                (d.box[1] + d.box[3]) / (2 * height)) for d in detections]
    candidates = []
    for i, a in enumerate(centers):
        for j in range(i + 1, len(centers)):
            if detections[i].class_id == detections[j].class_id:
                continue
            b = centers[j]
            dist = math.hypot(a[0] - b[0], a[1] - b[1])
            if dist <= radius:
                candidates.append((dist, i, j))
    degree = [0] * len(centers)
    edges = []
    for _, i, j in sorted(candidates):
        if degree[i] < max_neighbors and degree[j] < max_neighbors:
            degree[i] += 1
            degree[j] += 1
            edges.append((i, j))
    return edges


def pair_key(a, b):
    return f"{min(a, b)}:{max(a, b)}"


@dataclass
class SceneModel:
    calibration: PlattCalibration
    factors: dict[str, list[list[float]]]
    training_groups: list[str]
    radius: float = 0.3
    max_neighbors: int = 4
    min_support: int = 12
    iou_threshold: float = 0.5

    def __post_init__(self):
        if not 0 < self.radius <= 1 or self.max_neighbors < 1 or self.min_support < 1:
            raise ValueError("invalid scene model graph settings")
        if not 0 < self.iou_threshold <= 1:
            raise ValueError("invalid matching IoU")
        for key, value in self.factors.items():
            a, b = map(int, key.split(":"))
            factor = np.asarray(value)
            if not 0 <= a < b < 191 or factor.shape != (2, 2) or not np.all(np.isfinite(factor)):
                raise ValueError(f"invalid factor: {key}")
            if np.max(np.abs(factor)) > 2.000001:
                raise ValueError("factor magnitude exceeds safety bound")

    @classmethod
    def fit(cls, scenes: Iterable[Scene], radius=0.3, max_neighbors=4,
            min_support=12, iou_threshold=0.5, smoothing=1.0):
        """Fit a global calibrator and smoothed pairwise log-lift of correctness.

        A factor describes associations between candidate correctness indicators
        for an observed class pair. It does NOT estimate class occurrence rates
        in the world or encode manually chosen co-occurrence rules.
        """
        scenes = list(scenes)
        if not scenes or smoothing <= 0 or min_support < 1:
            raise ValueError("nonempty fitting scenes, positive smoothing/support required")
        if len({s.image_id for s in scenes}) != len(scenes):
            raise ValueError("duplicate fitting image IDs")
        scores, targets = [], []
        counts = defaultdict(lambda: np.zeros((2, 2), dtype=float))
        for s in scenes:
            labels = match_candidates(s, iou_threshold)
            scores.extend(d.score for d in s.detections)
            targets.extend(labels.tolist())
            for i, j in spatial_edges(s.detections, s.width, s.height, radius, max_neighbors):
                a, b = s.detections[i].class_id, s.detections[j].class_id
                x, y = labels[i], labels[j]
                if a > b:
                    x, y = y, x
                counts[pair_key(a, b)][x, y] += 1
        factors = {}
        for key, table in counts.items():
            if table.sum() < min_support:
                continue
            joint = (table + smoothing) / (table.sum() + 4 * smoothing)
            independent = joint.sum(axis=1)[:, None] * joint.sum(axis=0)[None, :]
            # Shrink sparse class pairs towards independence and bound their leverage.
            shrink = table.sum() / (table.sum() + min_support)
            factors[key] = np.clip(shrink * np.log(joint / independent), -2, 2).tolist()
        return cls(PlattCalibration.fit(scores, targets), factors,
                   sorted({s.group for s in scenes}), radius, max_neighbors, min_support, iou_threshold)

    def to_dict(self):
        return {"schema_version": 1, "calibration": {"slope": self.calibration.slope,
                "intercept": self.calibration.intercept}, "factors": self.factors,
                "training_groups": self.training_groups, "radius": self.radius,
                "max_neighbors": self.max_neighbors, "min_support": self.min_support,
                "iou_threshold": self.iou_threshold}

    @classmethod
    def from_dict(cls, obj):
        if obj.get("schema_version") != 1:
            raise ValueError("unsupported scene model version")
        return cls(PlattCalibration(**obj["calibration"]), obj["factors"],
                   obj["training_groups"], obj["radius"], obj["max_neighbors"],
                   obj["min_support"], obj["iou_threshold"])

    def score(self, detections, width, height, strength=0.7, iterations=30, damping=0.5):
        if not 0 <= strength <= 1:
            raise ValueError("context strength must be in [0, 1]")
        unary = self.calibration.predict([d.score for d in detections])
        edges = []
        if strength:
            for i, j in spatial_edges(detections, width, height, self.radius, self.max_neighbors):
                a, b = detections[i].class_id, detections[j].class_id
                factor = self.factors.get(pair_key(a, b))
                if factor is not None:
                    matrix = np.asarray(factor, dtype=float)
                    edges.append((i, j, strength * (matrix if a < b else matrix.T)))
        posterior, used_iterations, converged = belief_propagation(unary, edges, iterations, damping)
        # If loopy propagation fails to settle, fall back to calibrated unaries.
        return {"raw": [d.score for d in detections], "calibrated": unary.tolist(),
                "context": (posterior if converged else unary).tolist(),
                "edges": len(edges), "iterations": used_iterations, "converged": converged}


def belief_propagation(probabilities, edges, iterations=30, damping=0.5, tolerance=1e-7):
    """Damped sum-product on binary states; exact on trees after convergence."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if iterations < 1 or not 0 <= damping < 1 or tolerance <= 0:
        raise ValueError("invalid inference settings")
    if not edges:
        return p.copy(), 0, True
    p = np.clip(p, EPS, 1 - EPS)
    unary = np.stack([np.log1p(-p), np.log(p)], axis=1)
    incoming = [[] for _ in p]
    factors = {}
    for i, j, log_factor in edges:
        matrix = np.asarray(log_factor, dtype=float)
        if not 0 <= i < len(p) or not 0 <= j < len(p) or i == j or (i, j) in factors:
            raise ValueError("invalid or duplicate edge")
        if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
            raise ValueError("invalid factor")
        factors[i, j], factors[j, i] = matrix, matrix.T
        incoming[i].append(j)
        incoming[j].append(i)
    messages = {edge: np.full(2, -math.log(2.0)) for edge in factors}
    def normalize(v):
        return v - np.logaddexp(v[0], v[1])
    converged = False
    for step in range(1, iterations + 1):
        next_messages = {}
        delta = 0.0
        for (i, j), factor in factors.items():
            cavity = unary[i].copy()
            for k in incoming[i]:
                if k != j:
                    cavity += messages[k, i]
            update = normalize(np.logaddexp(cavity[0] + factor[0], cavity[1] + factor[1]))
            # Damping in probability space, implemented without underflow.
            if damping:
                update = np.logaddexp(math.log(damping) + messages[i, j],
                                      math.log1p(-damping) + update)
            next_messages[i, j] = update
            delta = max(delta, float(np.max(np.abs(np.exp(update) - np.exp(messages[i, j])))))
        messages = next_messages
        if delta < tolerance:
            converged = True
            break
    result = p.copy()
    for i, neighbors in enumerate(incoming):
        if neighbors:
            belief = unary[i].copy()
            for j in neighbors:
                belief += messages[j, i]
            result[i] = np.exp(normalize(belief)[1])
    return result, step, converged


@dataclass
class ExistenceFilter:
    """Two-state Bayesian/HMM existence filter for an already-associated track.

    A calibrated detection posterior is converted to a likelihood ratio using
    the reference calibration prior. A missing observation applies transition
    only (it is not automatically an observed false positive). This helper is
    independent of SORT's motion/association logic.
    """
    probability: float = 0.5
    survival: float = 0.94
    birth: float = 0.04
    reference_prior: float = 0.5

    def __post_init__(self):
        if not all(0 <= x <= 1 for x in (self.probability, self.survival, self.birth)):
            raise ValueError("invalid HMM transition or state probability")
        if not 0 < self.reference_prior < 1:
            raise ValueError("reference prior must be in (0, 1)")

    def update(self, observation: float | None) -> float:
        prior = self.probability * self.survival + (1 - self.probability) * self.birth
        if observation is None:
            self.probability = prior
        else:
            if not 0 <= observation <= 1:
                raise ValueError("observation must be a probability")
            self.probability = float(sigmoid(logit(prior) + logit(observation) - logit(self.reference_prior)))
        return self.probability
