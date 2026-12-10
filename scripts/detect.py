# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run object detection on images and save annotated results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.hybrid import HybridDetector
from detection.labels import ZH, NAMES, label_for, color_for

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def load_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def draw_detections(image: Image.Image, detections, bilingual: bool = True) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = load_font(16)

    for detection in detections:
        color = color_for(detection.class_id)
        x1, y1, x2, y2 = detection.box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        text = f"{label_for(detection.class_id, bilingual)} {detection.score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
        label_y = max(0, y1 - text_h - 8)
        draw.rounded_rectangle(
            [x1, label_y, x1 + text_w + 12, label_y + text_h + 8],
            radius=6,
            fill=color,
        )
        draw.text((x1 + 6, label_y + 4), text, fill="white", font=font)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect objects in one or more images")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/omni191.onnx"))
    parser.add_argument("--coco", type=Path, default=Path("models/coco.onnx"))
    parser.add_argument("--out", type=Path, default=Path("outputs/detection"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--no-zh", action="store_true", help="show English labels only")
    args = parser.parse_args()

    if args.coco.exists():
        detector = HybridDetector(args.model, args.coco)
    else:
        from detection import Detector
        detector = Detector(args.model)
    detector.warmup()
    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.images:
        image = Image.open(path)
        detections, elapsed = detector.detect(image, args.conf, args.iou)
        annotated = draw_detections(image, detections, bilingual=not args.no_zh)
        target = args.out / f"{path.stem}_detected.jpg"
        annotated.save(target, quality=92)

        print(f"\n{path.name}  {image.width}x{image.height}  {elapsed:.1f} ms  {len(detections)} objects")
        for detection in detections[:15]:
            print(
                f"  {label_for(detection.class_id, not args.no_zh):<24} "
                f"{detection.score:.2f}  {[round(v) for v in detection.box]}"
            )
        print(f"  -> {target}")


if __name__ == "__main__":
    main()