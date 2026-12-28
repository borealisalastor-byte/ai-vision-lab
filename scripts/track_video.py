# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run detection + multi-object tracking on a video and write an annotated clip.

With --stride N, the detector runs every Nth frame. Between passes the
tracker predicts motion for confirmed objects. Only detector results can
confirm a track or count as a miss.

    python scripts/make_demo_clip.py          # build samples/demo_pan.mp4
    python scripts/track_video.py             # track it, write outputs/tracking/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection.hybrid import HybridDetector  # noqa: E402
from detection.labels import label_for, color_for  # noqa: E402
from detection.tracker import SortTracker  # noqa: E402
from detection.video import H264Writer  # noqa: E402

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def load_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def draw_tracks(
    frame: Image.Image,
    tracks,
    bilingual: bool = True,
    show_trail: bool = True,
    font_size: int = 18,
) -> Image.Image:
    canvas = frame.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = load_font(font_size)

    for track in tracks:
        rgb = hex_to_rgb(color_for(track.class_id))

        if show_trail and len(track.trail) > 1:
            points = list(track.trail)
            for i in range(1, len(points)):
                alpha = int(30 + 170 * i / len(points))
                draw.line([points[i - 1], points[i]], fill=rgb + (alpha,), width=3)

        x1, y1, x2, y2 = (float(v) for v in track.box)
        draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)

        text = f"#{track.track_id} {label_for(track.class_id, bilingual)} {track.score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
        pad = 4
        label_y = max(0.0, y1 - text_h - pad * 2 - 2)
        draw.rounded_rectangle(
            [x1, label_y, x1 + text_w + pad * 2, label_y + text_h + pad * 2],
            radius=5,
            fill=rgb + (235,),
        )
        draw.text((x1 + pad, label_y + pad - 1), text, fill=(255, 255, 255, 255), font=font)

    return canvas


def contact_sheet(frames: list[Image.Image], labels: list[str], columns: int = 2) -> Image.Image:
    """Grid of annotated frames with a caption strip, used as a README figure."""
    if not frames:
        raise ValueError("no frames")
    width, height = frames[0].size
    caption_h = 34
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (width * columns, (height + caption_h) * rows), "#0b1220")
    font = load_font(20)
    draw = ImageDraw.Draw(sheet)
    for index, (frame, label) in enumerate(zip(frames, labels)):
        col, row = index % columns, index // columns
        x = col * width
        y = row * (height + caption_h)
        sheet.paste(frame, (x, y + caption_h))
        draw.text((x + 12, y + 7), label, fill="#e2e8f0", font=font)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and track objects in a video")
    parser.add_argument("--video", type=Path, default=ROOT / "samples" / "demo_pan.mp4")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "omni191.onnx")
    parser.add_argument("--coco", type=Path, default=ROOT / "models" / "coco.onnx")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "tracking")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--stride", type=int, default=1, help="run detection every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-age", type=int, default=12,
                        help="missed detection passes to tolerate before retiring a track")
    parser.add_argument("--no-zh", action="store_true")
    parser.add_argument("--no-trail", action="store_true")
    args = parser.parse_args()

    if not args.video.exists():
        raise SystemExit(f"video not found: {args.video}\nRun `python scripts/make_demo_clip.py` first.")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"could not open {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        frame_count = min(frame_count, args.max_frames)

    detector = HybridDetector(args.model, args.coco) if args.coco.exists() else None
    if detector is None:
        from detection.detector import Detector  # noqa: WPS433

        detector = Detector(args.model)
    detector.warmup()

    tracker = SortTracker(max_age=args.max_age)
    args.out.mkdir(parents=True, exist_ok=True)
    video_out = args.out / "tracked.mp4"

    writer = H264Writer(video_out, fps, int(capture.get(3)), int(capture.get(4)))

    track_history: dict[int, dict] = {}
    burst = []
    burst_labels: list[str] = []
    detect_ms_total = 0.0
    detect_calls = 0
    started = time.perf_counter()
    frame_index = 0

    while frame_index < frame_count:
        ok, bgr = capture.read()
        if not ok:
            break
        frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if frame_index % max(1, args.stride) == 0:
            detections, elapsed = detector.detect(frame, args.conf, args.iou)
            tracks = tracker.update(detections, frame_index=frame_index)
            detect_ms_total += elapsed
            detect_calls += 1
        else:
            tracks = tracker.predict_only(frame_index=frame_index)

        for track in tracks:
            entry = track_history.setdefault(
                track.track_id,
                {"id": track.track_id, "class_id": track.class_id, "first_frame": frame_index,
                 "frames": 0, "predicted_frames": 0, "score": 0.0},
            )
            entry["frames"] += 1
            if track.time_since_update:
                entry["predicted_frames"] += 1
            entry["last_frame"] = frame_index
            entry["score"] = round(float(track.score), 4)

        annotated = draw_tracks(frame, tracks, bilingual=not args.no_zh, show_trail=not args.no_trail)
        writer.write(np.asarray(annotated))

        if frame_index in {int(frame_count * 0.15), int(frame_count * 0.45),
                           int(frame_count * 0.75), int(frame_count * 0.95)}:
            burst.append(annotated.resize((annotated.width // 2, annotated.height // 2)))
            burst_labels.append(f"frame {frame_index:03d}")

        frame_index += 1

    capture.release()
    video_out = writer.close()
    wall = time.perf_counter() - started

    rows = sorted(track_history.values(), key=lambda row: row["first_frame"])
    for row in rows:
        row["class_name"] = label_for(row["class_id"], False)
        row["lifespan"] = row["last_frame"] - row["first_frame"] + 1

    report = {
        "video": str(args.video.name),
        "frames": frame_index,
        "fps": round(fps, 2),
        "stride": args.stride,
        "detection_calls": detect_calls,
        "conf": args.conf,
        "unique_tracks": len(rows),
        "mean_track_frames": round(sum(r["frames"] for r in rows) / max(len(rows), 1), 1),
        "detect_ms_mean": round(detect_ms_total / max(detect_calls, 1), 2),
        "class_histogram": dict(Counter(r["class_name"] for r in rows).most_common()),
        "tracks": rows,
    }
    (args.out / "tracking.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if burst:
        sheet = contact_sheet(burst, burst_labels)
        sheet.save(args.out / "tracking_strip.png")

    print(f"\n{args.video.name}  {frame_index} frames @ {fps:g} fps  stride {args.stride}")
    print(f"  unique tracks {len(rows)}  mean lifetime {report['mean_track_frames']} frames  "
          f"detect {report['detect_ms_mean']} ms/frame  wall {wall:.1f} s")
    for row in rows[:12]:
        print(f"  #{row['id']:<3} {row['class_name']:<18} frames {row['frames']:<4} "
              f"span {row['first_frame']:>3}-{row['last_frame']:<3} score {row['score']:.2f}")
    print(f"  -> {video_out}")
    print(f"  -> {args.out / 'tracking.json'}")


if __name__ == "__main__":
    main()
