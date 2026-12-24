# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run object detection on images and save annotated results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.hybrid import HybridDetector
from detection.labels import ZH, NAMES, label_for, color_for
from detection.postprocess import Detection
from scene_reasoning import Candidate, SceneModel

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
    parser.add_argument("--scene-model", type=Path, help="optional experimental learned scene model")
    parser.add_argument("--context-strength", type=float, default=0.7)
    parser.add_argument("--candidate-json", action="store_true",
                        help="export unmodified candidates, dimensions and optional refined scores")
    parser.add_argument("--scene-threshold", type=float, default=None,
                        help="optional filter after scene reasoning; --conf still controls initial proposals")
    args = parser.parse_args()
    if args.scene_threshold is not None and (not args.scene_model or not 0 <= args.scene_threshold <= 1):
        parser.error("--scene-threshold requires --scene-model and a value in [0, 1]")
    if not 0 <= args.context_strength <= 1:
        parser.error("--context-strength must be in [0, 1]")
    scene_model = (SceneModel.from_dict(json.loads(args.scene_model.read_text(encoding="utf-8")))
                   if args.scene_model else None)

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
        # Zero-area boxes can appear when an anchor is clipped at an image boundary.
        raw_candidates = [d for d in detections if d.box[0] < d.box[2] and d.box[1] < d.box[3]]
        refinement = None
        if scene_model is not None:
            candidates = [Candidate(d.box, d.class_id, d.score) for d in raw_candidates]
            refinement = scene_model.score(candidates, image.width, image.height,
                                           strength=args.context_strength)
            threshold = args.scene_threshold if args.scene_threshold is not None else 0.0
            detections = [Detection(d.box, p, d.class_id)
                          for d, p in zip(raw_candidates, refinement["context"]) if p >= threshold]
            detections.sort(key=lambda d: d.score, reverse=True)
        if args.candidate_json or scene_model is not None:
            data = {"image_id": path.name, "width": image.width, "height": image.height,
                    "detections": [{"box": list(d.box), "class_id": d.class_id, "score": d.score}
                                   for d in raw_candidates], "refinement": refinement}
            (args.out / f"{path.stem}_candidates.json").write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
