# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fuse mapped COCO predictions from YOLO11x and YOLO11m across scales."""

import argparse
import json
from pathlib import Path

from scene_experiment import iou

# Sources in order: X at 640, M at 640, M at 1152.
# Count the medium model once for confidence. Both views inform localization.
SCORE_WEIGHTS = (3, 0, 2)
BOX_WEIGHTS = (2, 1, 2)
SCORE_THRESHOLD = 0.31
MATCH_IOU = 0.55
NMS_IOU = 0.50


def clusters(views, overlap_threshold=MATCH_IOU):
    """Greedily match each seed to at most one unused box from each other view."""
    pool = sorted(
        ((v, i, d) for v, group in enumerate(views) for i, d in enumerate(group)),
        key=lambda item: -item[2]["score"],
    )
    used = set()
    for source, index, seed in pool:
        if (source, index) in used:
            continue
        used.add((source, index))
        matches = {source: seed}
        for v, group in enumerate(views):
            if v == source:
                continue
            overlap, best = max(
                (
                    (iou(seed["box"], d["box"]), i)
                    for i, d in enumerate(group)
                    if (v, i) not in used and d["class_id"] == seed["class_id"]
                ),
                key=lambda pair: pair[0],
                default=(0, 0),
            )
            if overlap >= overlap_threshold:
                used.add((v, best))
                matches[v] = group[best]
        yield seed["class_id"], matches


def fuse(x, m, detail, *, x960=None):
    """Use all source weights for scores and only matched evidence for coordinates."""
    # An empty prediction list is evidence. None means the pass was not run.
    views = (x, m, detail)
    score_weights, box_weights = SCORE_WEIGHTS, BOX_WEIGHTS
    overlap, cutoff = MATCH_IOU, SCORE_THRESHOLD
    if x960 is not None:
        views = (*views, x960)
        score_weights, box_weights = (3, 0, 2, 2), (1, 1, 1, 1)
        overlap, cutoff = 0.50, 0.32

    proposals = []
    for cls, matches in clusters(views, overlap):
        votes = [(box_weights[v] * d["score"], d["box"]) for v, d in matches.items()]
        total = sum(w for w, _ in votes)
        score = sum(score_weights[v] * d["score"] for v, d in matches.items()) / sum(
            score_weights
        )
        if score < cutoff:
            continue
        box = [sum(w * b[i] for w, b in votes) / total for i in range(4)]
        proposals.append({"box": box, "score": score, "class_id": cls})

    kept = []
    for d in sorted(proposals, key=lambda item: -item["score"]):
        if not any(
            a["class_id"] == d["class_id"] and iou(a["box"], d["box"]) >= NMS_IOU
            for a in kept
        ):
            kept.append(d)
    return kept


def photo(path, *, x960=False):
    from dual_detect import detect, model_for

    large = model_for("x")
    x = detect(large, path)
    extra = detect(large, path, imgsz=960, rect=True) if x960 else None
    del large
    medium = model_for("m")
    m = detect(medium, path)
    detail = detect(medium, path, imgsz=1152, rect=True)
    return fuse(x, m, detail, x960=extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument(
        "--x960", action="store_true", help="also run YOLO11x at 960 px"
    )
    args = parser.parse_args()
    print(json.dumps(photo(args.photo, x960=args.x960), indent=2))
