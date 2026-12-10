# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure where a frame's time goes: letterbox, ONNX inference, decode/NMS.

Produces `outputs/bench/latency.json`, `latency.csv` and a stacked-bar figure
that separates preprocessing from inference from postprocessing, because a
single "ms per image" number hides the parts you can actually optimise.

    python scripts/benchmark.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection.detector import Detector  # noqa: E402
from detection.hybrid import HybridDetector  # noqa: E402
from detection.postprocess import decode  # noqa: E402
from detection.preprocess import letterbox  # noqa: E402

CONFIGS = [
    ("COCO 80 · 320", "COCO 320", "coco.onnx", 320),
    ("COCO 80 · 480", "COCO 480", "coco.onnx", 480),
    ("COCO 80 · 640", "COCO 640", "coco.onnx", 640),
    ("191 classes · 480", "191-class 480", "omni191.onnx", 480),
]


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def measure(model: Detector, images: list[Image.Image], repeats: int) -> dict:
    letterbox_ms, infer_ms, decode_ms = [], [], []
    for index in range(repeats):
        image = images[index % len(images)]
        t0 = time.perf_counter()
        tensor, meta = letterbox(image, model.size)
        t1 = time.perf_counter()
        output = model.session.run([model.output_name], {model.input_name: tensor})[0]
        t2 = time.perf_counter()
        decode(output, meta, 0.25, 0.45)
        t3 = time.perf_counter()
        letterbox_ms.append((t1 - t0) * 1000)
        infer_ms.append((t2 - t1) * 1000)
        decode_ms.append((t3 - t2) * 1000)

    total = [a + b + c for a, b, c in zip(letterbox_ms, infer_ms, decode_ms)]
    return {
        "letterbox_ms": round(mean(letterbox_ms), 2),
        "inference_ms": round(mean(infer_ms), 2),
        "decode_ms": round(mean(decode_ms), 2),
        "total_ms": round(mean(total), 2),
        "p95_total_ms": round(percentile(total, 95), 2),
        "fps": round(1000.0 / mean(total), 2) if total else 0.0,
    }


def plot(rows: list[dict], target: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row.get("label", row["config"]) for row in rows]
    parts = [
        ("letterbox", [row["letterbox_ms"] for row in rows], "#93c5fd"),
        ("ONNX inference", [row["inference_ms"] for row in rows], "#2563eb"),
        ("decode + NMS", [row["decode_ms"] for row in rows], "#f59e0b"),
    ]

    fig, (ax_bar, ax_fps) = plt.subplots(
        1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.75, 1]}
    )
    bottom = np.zeros(len(rows))
    for name, values, color in parts:
        ax_bar.bar(labels, values, bottom=bottom, label=name, color=color, width=0.62)
        bottom += np.array(values)

    for index, row in enumerate(rows):
        ax_bar.text(index, bottom[index] + max(bottom) * 0.02, f"{row['total_ms']:.0f} ms",
                    ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0f172a")

    ax_bar.set_ylabel("milliseconds per frame")
    ax_bar.set_title("Where a frame's time goes (CPU, single image)", loc="left", fontweight="bold")
    ax_bar.legend(frameon=False, fontsize=9, loc="upper left")
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.tick_params(axis="x", labelsize=9, rotation=12)
    ax_bar.set_ylim(0, max(bottom) * 1.18)

    fps = [row["fps"] for row in rows]
    bars = ax_fps.barh(labels, fps, color="#10b981", height=0.55)
    for bar, value in zip(bars, fps):
        ax_fps.text(value + max(fps) * 0.03, bar.get_y() + bar.get_height() / 2,
                    f"{value:.0f} fps", va="center", fontsize=9, color="#0f172a")
    ax_fps.set_xlabel("frames per second (single stream)")
    ax_fps.set_title("Throughput", loc="left", fontweight="bold")
    ax_fps.spines[["top", "right"]].set_visible(False)
    ax_fps.set_xlim(0, max(fps) * 1.28)
    ax_fps.invert_yaxis()
    ax_fps.tick_params(axis="y", labelsize=9)

    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark latency components")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--replot", action="store_true", help="redraw the figure from latency.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "bench")
    args = parser.parse_args()

    images = [Image.open(path) for path in sorted((ROOT / "samples").glob("*.jpg"))]

    if args.replot:
        cached = json.loads((args.out / "latency.json").read_text(encoding="utf-8"))
        plot(cached["runs"], args.out / "latency_breakdown.png")
        print(f"replotted -> {args.out / 'latency_breakdown.png'}")
        return

    rows = []
    for name, label, filename, size in CONFIGS:
        model_path = ROOT / "models" / filename
        if not model_path.exists():
            print(f"skip {name}: {model_path.name} missing")
            continue
        detector = Detector(model_path, size=size)
        detector.warmup(2)
        result = measure(detector, images, args.repeats)
        rows.append({"config": name, "label": label, "input": f"{size}x{size}", "model": filename, **result})
        print(f"{name:<20} total {result['total_ms']:>7.2f} ms  "
              f"(pre {result['letterbox_ms']:.2f} / infer {result['inference_ms']:.2f} / "
              f"post {result['decode_ms']:.2f})  {result['fps']:>5.1f} fps")
        # Release this session before the next config: several live ONNX
        # sessions with their own thread pools distort every later number.
        del detector
        gc.collect()

    # End-to-end hybrid pipeline: what `scripts/detect.py` actually pays.
    if (ROOT / "models" / "omni191.onnx").exists() and (ROOT / "models" / "coco.onnx").exists():
        hybrid = HybridDetector(ROOT / "models" / "omni191.onnx", ROOT / "models" / "coco.onnx")
        hybrid.warmup()
        samples = images[:5]
        timings = []
        for image in samples:
            started = time.perf_counter()
            hybrid.detect(image, 0.25, 0.45)
            timings.append((time.perf_counter() - started) * 1000)
        rows.append({
            "config": "Hybrid end-to-end · 480/640",
            "label": "Hybrid 480+640",
            "input": "480 + 640",
            "model": "omni191 + coco",
            "letterbox_ms": 0.0,
            "inference_ms": round(mean(timings), 2),
            "decode_ms": 0.0,
            "total_ms": round(mean(timings), 2),
            "p95_total_ms": round(percentile(timings, 95), 2),
            "fps": round(1000.0 / mean(timings), 2),
        })
        print(f"{'Hybrid end-to-end':<20} total {mean(timings):>7.2f} ms")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latency.json").write_text(
        json.dumps(
            {
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "processor": platform.processor() or platform.machine(),
                },
                "repeats": args.repeats,
                "runs": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (args.out / "latency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot(rows, args.out / "latency_breakdown.png")
    print(f"\n-> {args.out / 'latency.json'}")
    print(f"-> {args.out / 'latency.csv'}")
    print(f"-> {args.out / 'latency_breakdown.png'}")


if __name__ == "__main__":
    main()