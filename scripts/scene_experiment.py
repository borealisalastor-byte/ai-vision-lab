# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train and evaluate the candidate-level MRF on disjoint annotated scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scene_reasoning import EPS, Scene, SceneModel, iou, match_candidates


def load_scenes(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    scenes = [Scene.from_dict(row) for row in obj["scenes"]]
    if not scenes or len({s.image_id for s in scenes}) != len(scenes):
        raise ValueError("manifest must contain unique image IDs")
    return scenes


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def calibration_metrics(scores, labels, bins=10):
    p = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    if not len(y):
        raise ValueError("evaluation has no candidate detections")
    bounded = np.clip(p, EPS, 1 - EPS)
    assignments = np.minimum((p * bins).astype(int), bins - 1)
    reliability = []
    for index in range(bins):
        mask = assignments == index
        count = int(mask.sum())
        reliability.append({"lower": index / bins, "upper": (index + 1) / bins,
                            "count": count, "mean_score": float(p[mask].mean()) if count else None,
                            "positive_rate": float(y[mask].mean()) if count else None})
    ece = sum(b["count"] * abs(b["mean_score"] - b["positive_rate"])
              for b in reliability if b["count"]) / len(y)
    return {"brier": float(np.mean((p - y) ** 2)),
            "nll": float(-np.mean(y * np.log(bounded) + (1 - y) * np.log1p(-bounded))),
            "ece_10": float(ece), "reliability": reliability}


def detection_metrics(scenes, scene_scores, iou_threshold=0.5, score_threshold=0.5):
    """Micro AP (area under interpolated PR curve) across fixed candidate boxes.

    Unlike calibration labels, matches are recomputed in ranked score order.
    Ground-truth objects without proposed candidates count as false negatives.
    """
    total_truth = sum(len(scene.truth) for scene in scenes)
    if total_truth == 0:
        raise ValueError("evaluation needs annotated ground truth")
    ranked = sorted(((float(score), s, i) for s, scores in enumerate(scene_scores)
                     for i, score in enumerate(scores)), key=lambda x: (-x[0], x[1], x[2]))
    used = [set() for _ in scenes]
    flags = []
    for score, s, i in ranked:
        scene = scenes[s]
        candidate = scene.detections[i]
        matches = [(iou(candidate.box, gt.box), j) for j, gt in enumerate(scene.truth)
                   if gt.class_id == candidate.class_id and j not in used[s]]
        overlap, j = max(matches, default=(0.0, -1))
        matched = int(overlap >= iou_threshold and j >= 0)
        if matched:
            used[s].add(j)
        flags.append(matched)
    tp = np.cumsum(flags, dtype=float)
    recall = tp / total_truth
    precision = tp / np.arange(1, len(tp) + 1)
    # Interpolated precision envelope, integrate over recall steps.
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * envelope))
    n_selected = sum(score >= score_threshold for score, _, _ in ranked)
    selected_tp = int(tp[n_selected - 1]) if n_selected else 0
    return {"micro_ap": ap, "precision_at_threshold": selected_tp / n_selected if n_selected else 0.0,
            "recall_at_threshold": selected_tp / total_truth, "selected": n_selected,
            "matched": selected_tp, "ground_truth": total_truth}


def evaluate(model, scenes, strength=0.7, score_threshold=0.5):
    overlap = set(model.training_groups) & {scene.group for scene in scenes}
    if overlap:
        raise ValueError("fit/evaluation groups overlap: " + ", ".join(sorted(overlap)))
    if not 0 <= score_threshold <= 1:
        raise ValueError("invalid score threshold")
    outputs, labels, timings = [], [], []
    for scene in scenes:
        start = time.perf_counter()
        outputs.append(model.score(scene.detections, scene.width, scene.height, strength))
        timings.append((time.perf_counter() - start) * 1000)
        labels.extend(match_candidates(scene, model.iou_threshold))
    report = {"images": len(scenes), "groups": len({s.group for s in scenes}),
              "candidates": len(labels), "matching_iou": model.iou_threshold,
              "threshold": score_threshold, "context_strength": strength,
              "fitted_pairs": len(model.factors), "active_edges": sum(r["edges"] for r in outputs),
              "nonconverged_images": sum(not r["converged"] for r in outputs),
              "score_latency_ms_mean": float(np.mean(timings)), "variants": {}}
    for name in ("raw", "calibrated", "context"):
        scene_scores = [row[name] for row in outputs]
        flat = [p for scores in scene_scores for p in scores]
        report["variants"][name] = {**calibration_metrics(flat, labels),
                                    **detection_metrics(scenes, scene_scores, model.iou_threshold,
                                                        score_threshold)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("manifest", type=Path)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--min-support", type=int, default=12)
    fit.add_argument("--radius", type=float, default=0.3)
    fit.add_argument("--neighbors", type=int, default=4)
    fit.add_argument("--iou", type=float, default=0.5)
    test = sub.add_parser("evaluate")
    test.add_argument("manifest", type=Path)
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--out", type=Path, required=True)
    test.add_argument("--strength", type=float, default=0.7)
    test.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.command == "fit":
        model = SceneModel.fit(load_scenes(args.manifest), radius=args.radius,
                               max_neighbors=args.neighbors, min_support=args.min_support,
                               iou_threshold=args.iou)
        write_json(args.out, model.to_dict())
        print(f"Fitted {len(model.factors)} class-pair factors -> {args.out}")
    else:
        model = SceneModel.from_dict(json.loads(args.model.read_text(encoding="utf-8")))
        report = evaluate(model, load_scenes(args.manifest), args.strength, args.threshold)
        write_json(args.out, report)
        for name, m in report["variants"].items():
            print(f"{name:11} micro AP {m['micro_ap']:.4f} | Brier {m['brier']:.4f}"
                  f" | ECE {m['ece_10']:.4f} | NLL {m['nll']:.4f}")
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
