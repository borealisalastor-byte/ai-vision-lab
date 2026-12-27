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


def clusters(views):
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
            if overlap >= MATCH_IOU:
                used.add((v, best))
                matches[v] = group[best]
        yield seed["class_id"], matches


def fuse(x, m, detail):
    """Use all source weights for scores and only matched evidence for coordinates."""
    proposals = []
    for cls, matches in clusters((x, m, detail)):
        votes = [(BOX_WEIGHTS[v] * d["score"], d["box"]) for v, d in matches.items()]
        total = sum(w for w, _ in votes)
        score = sum(SCORE_WEIGHTS[v] * d["score"] for v, d in matches.items()) / sum(
            SCORE_WEIGHTS
        )
        if score < SCORE_THRESHOLD:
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


def photo(path):
    from dual_detect import detect, model_for

    x = detect(model_for("x"), path)
    medium = model_for("m")
    m = detect(medium, path)
    detail = detect(medium, path, imgsz=1152, rect=True)
    return fuse(x, m, detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    print(json.dumps(photo(parser.parse_args().photo), indent=2))
