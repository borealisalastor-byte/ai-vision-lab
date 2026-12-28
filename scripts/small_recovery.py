# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate corroborated additions to YOLO11x without changing its accepted boxes."""

import json
from pathlib import Path

from scene_experiment import Scene, detection_metrics, iou

ROOT = Path("outputs/real-pilot")


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def support(d, group, overlap):
    return max(
        (
            b["score"]
            for b in group
            if b["class_id"] == d["class_id"] and iou(d["box"], b["box"]) >= overlap
        ),
        default=0.0,
    )


def candidates(x, m, low, floor, overlap, max_area):
    """Check the two primary detectors before loading any auxiliary model."""
    for d in sorted(x + m, key=lambda b: -b["score"]):
        if d["score"] < low:
            break
        left, top, right, bottom = d["box"]
        pixels = (right - left) * (bottom - top)
        if (
            0 < pixels <= max_area
            and support(d, x, overlap) >= 0.10
            and support(d, m, overlap) >= floor
        ):
            yield d, pixels


def duplicate(d, kept):
    return support(d, kept, 0.35) > 0 or any(
        iou(d["box"], a["box"]) >= 0.5 for a in kept
    )


def recover(x, groups, low, floor, votes, overlap, area, size, *, strict=False):
    """Keep the YOLO11x prefix. Strict mode needs both 960 px views, in that order last."""
    if strict and len(groups) not in (3, 5):
        raise ValueError("expected YOLO11m and the original and mirrored 960 px views")
    kept = [d for d in x if d["score"] >= 0.37]
    for d, pixels in candidates(x, groups[0], low, floor, overlap, area * size):
        if duplicate(d, kept):
            continue
        if strict:
            cutoff = 0.25 if pixels < 0.001 * size else 0.15
            if not all(support(d, view, overlap) >= cutoff for view in groups[-2:]):
                continue
        elif sum(support(d, g, overlap) >= 0.15 for g in [x, *groups]) < votes:
            continue
        # Keep added boxes below all accepted YOLO11x boxes in ranked matching.
        kept.append(dict(d, score=min(0.369, d["score"])))
    return kept


def load(part):
    rows = {r["image_id"]: r for r in read("candidates")["scenes"]}
    x, m, views = read("x_" + part), read("m_" + part), read(part + "_views")
    return [
        (rows[k], x[k], [m[k], rows[k]["detections"], *views[k]])
        for k in read("report")["split"][part]
    ]


def evaluate(data, config, *, strict=False):
    scenes = [
        Scene.from_dict(
            dict(
                row,
                detections=[d for d in x if d["score"] >= 0.37]
                if config is None
                else recover(
                    x, groups, *config, row["width"] * row["height"], strict=strict
                ),
            )
        )
        for row, x, groups in data
    ]
    m = detection_metrics(
        scenes, [[d.score for d in s.detections] for s in scenes], score_threshold=0
    )
    return m["precision_at_threshold"], m["recall_at_threshold"]


CONFIG = (0.25, 0.25, 3, 0.5, 0.01)


def may_recover(x, size):
    """A new box must overlap a rejected X proposal of at most twice its area.

    IoU cannot exceed smaller area / larger area. An accepted X match would
    also trigger duplicate suppression, so it cannot justify a new detection.
    """
    _, _, _, overlap, area = CONFIG
    for d in x:
        if 0.10 <= d["score"] < 0.37:
            left, top, right, bottom = d["box"]
            if (right - left) * (bottom - top) <= area * size / overlap:
                return True
    return False


def photo(path, *, strict=False):
    from dual_detect import detect, model_for
    from recall import COCO_TO_VESTRA, Detector, HybridDetector, Image, auxiliary

    x = detect(model_for("x"), path)
    with Image.open(path) as image:
        size = image.width * image.height
        kept = [d for d in x if d["score"] >= 0.37]
        if not may_recover(x, size):
            return kept
        m = detect(model_for("m"), path)
        low, floor, _, overlap, area = CONFIG
        pool = candidates(x, m, low, floor, overlap, area * size)
        if not any(not duplicate(d, kept) for d, _ in pool):
            return kept
        large = Detector("models/coco.onnx", size=960, num_threads=2)
        if strict:
            groups = [m, auxiliary(large, image), auxiliary(large, image, True)]
            return recover(x, groups, *CONFIG, size, strict=True)
        hybrid = HybridDetector("models/omni191.onnx", "models/coco.onnx", num_threads=2)
        raw = [
            {"box": d.box, "score": d.score, "class_id": d.class_id}
            for d in hybrid.detect(image, 0.15, 0.45)[0]
            if d.class_id in COCO_TO_VESTRA.values()
            and d.box[2] > d.box[0]
            and d.box[3] > d.box[1]
        ]
        groups = [
            m,
            raw,
            auxiliary(hybrid.coco, image, True),
            auxiliary(large, image),
            auxiliary(large, image, True),
        ]
        return recover(x, groups, *CONFIG, image.width * image.height)


def report(*, strict=False):
    results = {}
    for part in ("dev", "test"):
        data = load(part)
        results[part] = {}
        for name, params in [
            ("baseline", None),
            ("strict" if strict else "recovery", CONFIG),
        ]:
            p, r = evaluate(data, params, strict=strict)
            results[part][name] = {
                "precision": f"{p:.2%}",
                "recall": f"{r:.2%}",
                "miss": f"{1 - r:.2%}",
                "f1": f"{2 * p * r / (p + r) if p + r else 0:.2%}",
            }
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", nargs="?", type=Path)
    parser.add_argument(
        "--strict", action="store_true", help="require both high-resolution views"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            photo(args.photo, strict=args.strict)
            if args.photo
            else report(strict=args.strict),
            indent=2,
        )
    )
