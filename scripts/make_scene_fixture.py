# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic smoke-test data, not a real detector benchmark.

Generate correlated correctness labels for a pair of nearby candidate classes,
then reverse the relationship in a held-out stress split to expose context bias.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def make_split(rng, name, count, shift=False):
    rows = []
    for i in range(count):
        a = int(rng.random() < 0.6)
        b = (1 - a if shift else a) if rng.random() < 0.85 else (a if shift else 1 - a)
        labels = [a, b]
        boxes = [[10, 10, 34, 34], [37, 10, 55, 27]]
        detections, truth = [], []
        for state, box, class_id in zip(labels, boxes, [91, 95]):
            score = float(np.clip(rng.normal(0.71 + 0.13 * state, 0.16), 0.03, 0.99))
            detections.append({"box": box, "class_id": class_id, "score": score})
            if state:
                truth.append({"box": box, "class_id": class_id})
        rows.append({"image_id": f"{name}-{i:04d}", "group": f"{name}-{i // 10:03d}",
                     "width": 100, "height": 100, "detections": detections, "truth": truth})
    return {"synthetic": True, "scenes": rows}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=Path("outputs/scene-fixture"))
    args.add_argument("--seed", type=int, default=17)
    opts = args.parse_args()
    rng = np.random.default_rng(opts.seed)
    opts.out.mkdir(parents=True, exist_ok=True)
    for name, n, shift in (("fit", 200, False), ("heldout", 100, False), ("shift", 100, True)):
        p = opts.out / f"{name}.json"
        p.write_text(json.dumps(make_split(rng, name, n, shift), indent=2) + "\n", encoding="utf-8")
        print(f"Synthetic {name}: {n} scenes -> {p}")


if __name__ == "__main__":
    main()
