# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare fixed recovery policies on a COCO val2017 small-object sample."""

import argparse
import hashlib
import json
import random
from pathlib import Path


def labels(path, mapping):
    for line in path.read_text().splitlines():
        c, x, y, w, h = map(float, line.split())
        if int(c) in mapping:
            yield mapping[int(c)], x, y, w, h


def sample(root, mapping, *, holdout=False, x960=False):
    files = sorted((root / "labels/val2017").glob("*.txt"))
    eligible = [
        p
        for p in files
        if sum(w * h <= 0.01 for _, _, _, w, h in labels(p, mapping)) >= 2
    ]
    pilot = random.Random(2026).sample(eligible, 48)
    if not (holdout or x960):
        return pilot
    excluded = set(pilot)
    paths = random.Random(2027).sample([p for p in eligible if p not in excluded], 96)
    # Seed 2027 was used to revise the fusion rule after the pilot.
    excluded.update(paths)
    paths = random.Random(2028).sample([p for p in eligible if p not in excluded], 96)
    if x960:
        excluded.update(paths)
        paths = random.Random(2029).sample(
            [p for p in eligible if p not in excluded], 96
        )
    verify_holdout([p.stem + ".jpg" for p in paths], x960=x960)
    return paths


def verify_holdout(names, *, x960=False):
    """Fail before inference or scoring if the fixed sample has changed."""
    digest = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    seed = 2029 if x960 else 2028
    expected = {
        2028: "96d5f88ebbef403a2071b0575d493cd58c027191695a7ebe0ae221fad03e8b4f",
        2029: "8553943c63a642d4f4ab1424ec2309bbe6e807155386fb067fffb354c4879724",
    }
    if digest != expected[seed]:
        raise ValueError(f"expected the complete disjoint seed-{seed} COCO sample")


def collect(root, output, *, holdout=False, x960=False):
    import torch
    from dual_detect import detect, model_for
    from recall import COCO_TO_VESTRA, Detector, HybridDetector, Image, auxiliary

    paths = sample(root, COCO_TO_VESTRA, holdout=holdout, x960=x960)
    xmodel, mmodel = model_for("x"), model_for("m")
    torch.set_num_threads(2)
    if not x960:
        hybrid = HybridDetector(
            "models/omni191.onnx", "models/coco.onnx", num_threads=1
        )
        large = Detector("models/coco.onnx", size=960, num_threads=1)
    records = []
    for label in paths:
        path = root / "images/val2017" / (label.stem + ".jpg")
        if not path.is_file():
            raise FileNotFoundError(path)
        x = detect(xmodel, path)
        m = detect(mmodel, path)
        with Image.open(path) as im:
            width, height = im.size
            truth = [
                {
                    "class_id": c,
                    "box": [
                        (cx - w / 2) * width,
                        (cy - h / 2) * height,
                        (cx + w / 2) * width,
                        (cy + h / 2) * height,
                    ],
                }
                for c, cx, cy, w, h in labels(label, COCO_TO_VESTRA)
            ]
            row = {
                "image_id": path.name,
                "group": path.stem,
                "width": width,
                "height": height,
                "truth": truth,
            }
            if x960:
                detail = detect(mmodel, path, imgsz=1152, rect=True)
                extra = detect(xmodel, path, imgsz=960, rect=True)
                records.append((row, x, m, detail, extra))
                print(path.name, flush=True)
                continue
            raw = [
                {"box": d.box, "score": d.score, "class_id": d.class_id}
                for d in hybrid.detect(im, 0.15, 0.45)[0]
                if d.class_id in COCO_TO_VESTRA.values()
                and d.box[2] > d.box[0]
                and d.box[3] > d.box[1]
            ]
            groups = [
                m,
                raw,
                auxiliary(hybrid.coco, im, True),
                auxiliary(large, im),
                auxiliary(large, im, True),
            ]
        if holdout:
            detail = detect(mmodel, path, imgsz=1152, rect=True)
            records.append((row, x, groups, detail))
        else:
            records.append((row, x, groups))
        print(path.name, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records))
    return records


def compare(data, threshold):
    from small_recovery import CONFIG, Scene, detection_metrics, recover

    report = {}
    for name in ("baseline", "recovery", "strict"):
        scenes = []
        for row, x, groups in data:
            original = [d for d in x if d["score"] >= 0.37]
            boxes = (
                original
                if name == "baseline"
                else recover(
                    x,
                    groups,
                    *CONFIG,
                    row["width"] * row["height"],
                    strict=name == "strict",
                )
            )
            if boxes[: len(original)] != original:
                raise ValueError("baseline detections changed")
            scenes.append(Scene.from_dict(dict(row, detections=boxes)))
        scores = [[d.score for d in s.detections] for s in scenes]
        m = detection_metrics(
            scenes, scores, iou_threshold=threshold, score_threshold=0
        )
        if name == "baseline":
            base = m
        p, r = m["precision_at_threshold"], m["recall_at_threshold"]
        extra = m["selected"] - base["selected"]
        added = (m["matched"] - base["matched"]) / extra if extra else None
        f1 = 2 * m["matched"] / (m["selected"] + m["ground_truth"])
        report[name] = {
            "precision": f"{p:.2%}",
            "recall": f"{r:.2%}",
            "miss": f"{1 - r:.2%}",
            "f1": f"{f1:.2%}",
            "added_precision": None if added is None else f"{added:.2%}",
        }
    return report


def compare_multiscale(data, threshold):
    from multiscale_recovery import fuse
    from small_recovery import CONFIG, recover

    def pairs():
        for row, x, groups, detail in data:
            base = recover(x, groups, *CONFIG, row["width"] * row["height"])
            yield row, base, fuse(x, groups[0], detail)

    return paired_metrics(pairs(), threshold, ("recovery", "multiscale"))


def compare_x960(data, threshold):
    from multiscale_recovery import fuse

    pairs = (
        (row, fuse(x, m, detail), fuse(x, m, detail, x960=extra))
        for row, x, m, detail, extra in data
    )
    return paired_metrics(pairs, threshold, ("multiscale", "x960"))


def paired_metrics(pairs, threshold, names):
    """Re-match each detector independently, then bootstrap paired photos."""
    import numpy as np
    from scene_experiment import Scene

    from scene_reasoning import match_candidates

    counts = []
    for row, base, new in pairs:
        stats = [len(row["truth"])]
        for boxes in (base, new):
            scene = Scene.from_dict(dict(row, detections=boxes))
            stats.extend([len(boxes), match_candidates(scene, threshold).sum()])
        counts.append(stats)
    counts = np.asarray(counts)
    if not len(counts) or counts[:, 0].sum() == 0:
        raise ValueError("evaluation needs annotated ground truth")

    def metrics(totals, start):
        gt, selected, matched = (
            totals[..., 0],
            totals[..., start],
            totals[..., start + 1],
        )
        precision = matched / np.maximum(selected, 1)
        recall = matched / np.maximum(gt, 1)
        f1 = 2 * matched / np.maximum(gt + selected, 1)
        return np.stack([precision, recall, f1], axis=-1)

    labels = ("precision", "recall", "f1")
    report = {}
    for name, start in zip(names, (1, 3)):
        p, r, f = metrics(counts.sum(axis=0), start)
        report[name] = {
            "precision": f"{p:.2%}",
            "recall": f"{r:.2%}",
            "miss": f"{1 - r:.2%}",
            "f1": f"{f:.2%}",
        }

    n = len(counts)
    weights = np.random.default_rng(17).multinomial(n, [1 / n] * n, size=10000)
    samples = weights @ counts
    samples = samples[(samples[:, 0] > 0) & (samples[:, 1] > 0) & (samples[:, 3] > 0)]
    delta = metrics(samples, 3) - metrics(samples, 1)
    report["paired_95pct_interval_pp"] = (
        {
            label: [f"{q:+.2f}" for q in np.quantile(100 * values, [0.025, 0.975])]
            for label, values in zip(labels, delta.T)
        }
        if len(delta)
        else None
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--collect",
        type=Path,
        help="COCO root containing images/val2017 and labels/val2017",
    )
    modes.add_argument(
        "--list-images",
        type=Path,
        help="List the selected image names using the full val2017 labels",
    )
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument(
        "--x960",
        action="store_true",
        help="compare multiscale fusion with and without the 960 px X pass on seed 2029",
    )
    comparisons.add_argument(
        "--holdout",
        action="store_true",
        help="compare Small Recovery and multiscale on the disjoint seed-2028 sample",
    )
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.x960:
        filename, compare_fn = "x960-2029.json", compare_x960
    elif args.holdout:
        filename, compare_fn = "holdout-2028.json", compare_multiscale
    else:
        filename, compare_fn = "val-recovery.json", compare
    cache = args.cache or Path("outputs") / filename
    if args.list_images:
        from recall import COCO_TO_VESTRA

        for path in sample(
            args.list_images, COCO_TO_VESTRA, holdout=args.holdout, x960=args.x960
        ):
            print(path.stem + ".jpg")
        return
    data = (
        collect(args.collect, cache, holdout=args.holdout, x960=args.x960)
        if args.collect
        else json.loads(cache.read_text())
    )
    if args.x960 or args.holdout:
        try:
            verify_holdout([record[0]["image_id"] for record in data], x960=args.x960)
        except (ValueError, IndexError, TypeError, KeyError) as error:
            parser.error(f"invalid sample in {cache} ({error})")
        if args.x960 and any(
            len(record) != 5 or not all(isinstance(group, list) for group in record[1:])
            for record in data
        ):
            parser.error("expected four views for the X960 comparison")
        if args.holdout and any(
            len(record) != 4 or len(record[2]) != 5 for record in data
        ):
            parser.error("expected all model views and high-resolution detections")
    elif len(data) != 48 or len({row["image_id"] for row, _, _ in data}) != 48:
        parser.error("expected the full sample of 48 distinct images")
    print(json.dumps({f"{t:.0%}": compare_fn(data, t) for t in (0.5, 0.75)}, indent=2))


if __name__ == "__main__":
    main()
