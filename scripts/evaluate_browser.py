# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare Studio Fast and Detail on two fixed, disjoint COCO photo sets."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from evaluate_recovery import labels, paired_metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ASSETS = ROOT / "docs" / "assets"


def browser_sample(root, mapping):
    """Exclude the four photo sets used during development, then freeze two more."""
    remaining = [
        p for p in sorted((root / "labels/val2017").glob("*.txt"))
        if sum(w * h <= 0.01 for _, _, _, w, h in labels(p, mapping)) >= 2
    ]
    holdout = []
    for seed, count in [(2026, 48), (2027, 96), (2028, 96), (2029, 96), (2030, 256), (2031, 256)]:
        paths = random.Random(seed).sample(remaining, count)
        if seed >= 2030:
            holdout.extend(paths)
        used = set(paths)
        remaining = [p for p in remaining if p not in used]
    names = sorted(p.stem + ".jpg" for p in holdout)
    digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
    if digest != "41cd86b2ed7ace604d2652fdfac6a07d9a9932004ab1568671c97d0ff84d7836":
        raise ValueError("Expected the complete COCO val2017 YOLO labels for the Studio sample")
    return holdout


def collect(root, paths, mapping):
    import onnxruntime as ort
    from PIL import Image, ImageOps

    from detection.preprocess import letterbox

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(ASSETS / "coco.onnx"), options, providers=["CPUExecutionProvider"]
    )

    def view(image, size):
        tensor, meta = letterbox(image, size)
        output = session.run(None, {"images": tensor})[0]
        # Skip anchors below both decoders' lowest threshold to keep IPC small.
        output = output[:, :, output[0, 4:].max(axis=0) >= 0.05]
        return dict(scale=meta.scale, padX=meta.pad_x, padY=meta.pad_y,
                    dims=output.shape, data=output.ravel().tolist())

    bridge = Path(__file__).with_name("decode_browser.js")
    with subprocess.Popen(
        ["node", str(bridge)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as node:
        for path in paths:
            name = path.stem + ".jpg"
            with Image.open(root / "images/val2017" / name) as image:
                w, h = image.size
                views = [view(image, 640), view(ImageOps.mirror(image), 960)]
            row = dict(image_id=name, group=path.stem, width=w, height=h)
            print(json.dumps(dict(row, views=views), allow_nan=False), file=node.stdin, flush=True)
            fast, detail = json.loads(node.stdout.readline())
            row["truth"] = [
                dict(class_id=c, box=[(x - a / 2) * w, (y - b / 2) * h,
                                      (x + a / 2) * w, (y + b / 2) * h])
                for c, x, y, a, b in labels(path, mapping)
            ]
            yield row, fast, detail
    if node.returncode:
        raise RuntimeError(f"Studio decoder exited with code {node.returncode}")


def small_recall(pairs, column, threshold):
    """Match all objects first, then count matched small ground-truth boxes."""
    from scene_reasoning import iou

    matched = total = 0
    for pair in pairs:
        row, boxes = pair[0], pair[column]
        unused = dict(enumerate(row["truth"]))
        for det in sorted(boxes, key=lambda d: -d["score"]):
            overlap, idx = max(
                ((iou(det["box"], gt["box"]), i) for i, gt in unused.items()
                 if gt["class_id"] == det["class_id"]), default=(0, -1)
            )
            if overlap >= threshold:
                del unused[idx]
        for i, gt in enumerate(row["truth"]):
            x1, y1, x2, y2 = gt["box"]
            if (x2 - x1) * (y2 - y1) <= 0.01 * row["width"] * row["height"]:
                total += 1
                matched += i not in unused
    return f"{matched / total:.2%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="COCO root with YOLO labels/val2017 and images/val2017")
    parser.add_argument("--list-images", action="store_true")
    args = parser.parse_args()
    mapping = {int(k): v for k, v in json.loads((ASSETS / "coco_map.json").read_text()).items()}
    paths = browser_sample(args.root, mapping)
    if args.list_images:
        for path in paths:
            print(path.stem + ".jpg")
        return
    pairs = list(collect(args.root, paths, mapping))
    report = {iou: paired_metrics(pairs, iou, ("fast", "detail")) for iou in (0.5, 0.75)}
    for iou, metrics in report.items():
        for column, name in enumerate(("fast", "detail"), start=1):
            metrics[name]["small_recall"] = small_recall(pairs, column, iou)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
