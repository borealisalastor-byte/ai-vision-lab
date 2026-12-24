# Vestra Studio · detect, track and batch-scan 191 everyday objects in the browser

**English** | [简体中文](README.zh-CN.md)

[![Live demo](https://img.shields.io/badge/demo-open%20in%20browser-2F6BFF?style=flat-square)](https://borealisalastor-byte.github.io/ai-vision-lab/)
[![Classes](https://img.shields.io/badge/everyday%20classes-191-12B76A?style=flat-square)](#class-list)
[![Modes](https://img.shields.io/badge/modes-image%20%C2%B7%20live%20%C2%B7%20batch-8B5CF6?style=flat-square)](#three-modes)
[![Runtime](https://img.shields.io/badge/runtime-ONNX%20%2B%20WebAssembly-005CED?style=flat-square)](https://onnxruntime.ai/)
[![License](https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square)](LICENSE)

One local model stack, three ways to use it: label a photo, track objects through a camera with
persistent ids, or scan a folder of images and export one CSV. Detection, tracking and export all run
in the browser — no frame ever leaves the device.

**Live demo:** https://borealisalastor-byte.github.io/ai-vision-lab/

> This repository started life as a Fashion-MNIST clothing classifier. Those modules are still in
> `src/` for reference; the project now leads with 191-class detection, multi-object tracking and the
> Studio front-end in `docs/`. The classifier's dependencies are kept in `requirements-legacy.txt`.

---

## High-accuracy photo detection (optional)

This Python command returns original-image boxes, Vestra class IDs and scores for classes shared with COCO. It runs pretrained YOLO11x at 640 px square with a 37% score cutoff. Expect more compute per photo. Browser and CLI defaults stay unchanged. Install the optional dependencies, then run from the repository root.

```bash
python -m pip install -r requirements-highacc.txt
mkdir -p models
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt -o models/yolo11x.pt
python scripts/dual_detect.py samples/bus.jpg
```

| COCO128 | Precision | Recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| Development | 88.35% | 55.15% | 44.85% | 67.91% |
| Test | 93.22% | 74.83% | 25.17% | 83.02% |

We compared YOLO11m, YOLO11x and their fusion on development images, maximizing F1 among configurations with at least 88.30% precision. Matching is one-to-one within class at 50% IoU. The reused test split may overlap pretraining, so validate on independent images. Run real_precision.py as described below first, then reproduce the selection in `outputs/real-pilot/dual.json`.

```bash
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt -o models/yolo11m.pt
python scripts/dual_detect.py /path/to/coco128 --collect m
python scripts/dual_detect.py /path/to/coco128 --collect x
python scripts/dual_detect.py --select
```

## Reducing missed detections on photos

Run the optional Python mode from the repository root with both model files installed.
It writes annotated JPEGs and box JSON to `outputs/recall/`. The browser stays unchanged.

```bash
python -m pip install -r requirements.txt
python scripts/fetch_model.py
python scripts/recall.py samples/bus.jpg
```

Keep `consensus` for the previous precision balance. To minimize misses, run
`python scripts/recall.py --profile extended samples/bus.jpg`. On this pilot,
the miss rate fell **12.50% relative** to consensus at a cost of **4.04 percentage
points of precision**. Use `recall_first` to avoid an extra inference pass.

| COCO128 | Precision | Recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 86.96% | 54.42% | 45.58% | 66.95% |
| Strict | 95.89% | 47.62% | 52.38% | 63.64% |
| Original + mirror | 90.70% | 53.06% | 46.94% | 66.95% |
| `consensus` | 88.30% | 56.46% | 43.54% | 68.88% |
| `recall_first` | 86.14% | 59.18% | 40.82% | 70.16% |
| `verified` | 86.00% | 58.50% | 41.50% | 69.64% |
| `extended` | 84.26% | 61.90% | 38.10% | 71.37% |

Original and strict use 25% and 40% cutoffs. Consensus combines the original,
mirror and high-resolution original. It accepts scores of at least 50% directly.
Otherwise it requires two views with same-class scores of at least 22.5% and
IoU of at least 50%. `recall_first` lowers those limits to 20% and 45%.
`verified` and `extended` add a high-resolution mirror. Below a 45% score,
they require three supporting views at 45% IoU with score floors of 20% and
15%, respectively. Unmapped classes retain the original 25% cutoff.

We match mapped classes one-to-one at 50% IoU or higher. Miss rate equals
100% minus recall. We selected settings on development images and reused the
pilot test split for exploration. COCO train2017 may overlap detector training.
Validate on independent images before generalizing. We use raw scores because
the earlier MRF experiment showed no clear AP gain.

Unpack [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)
and run both commands in order to regenerate `outputs/recall/comparison.json`.

```bash
python scripts/real_precision.py /path/to/coco128
python scripts/recall.py --pilot /path/to/coco128
```

## What changed in v3

| Before (v2) | Now (v3 Studio) |
| --- | --- |
| One image at a time | **Image · Live camera · Batch** modes in one page |
| Static boxes | **Persistent track ids**, motion trails and Kalman prediction in live mode |
| Two models loaded on demand in the page | Detection runs in a **Web Worker**, so the live view keeps painting at 60 fps |
| "ms per image" | **Latency breakdown** (preprocess / inference / decode), class histogram, confidence distribution |
| No way to take results out | **JSON / CSV export** for a single image and for a whole batch |
| Python scripts only ran detection | **SORT tracker**, video tracking script, benchmark script and unit tests |
| 32-thread default sessions | Intra-op threads capped, so two ONNX sessions no longer fight each other |

## Three modes

**Image** — drop a photo or pick a sample. Boxes, labels and per-class counts appear on the canvas;
the analytics panel shows where the time went. `Export JSON` / `Export CSV` write the detections out.

**Live camera** — start your webcam, or use the bundled demo clip if no camera is available. Frames are
read into a canvas on the device, sent to a worker, and analysed while the page keeps rendering at
display refresh rate. Each object gets an id (`#12 Person 0.91`), a fading trail, and keeps that id
through short detection gaps. The HUD reports display fps, detection rate and input resolution
separately, because they are not the same number.

**Batch** — drop several photos, press `Scan all`, and every image is queued, scanned and summarised:
total objects, distinct classes, wall time, per-image latency. One CSV covers the whole set.

## Try it locally

```bash
pip install -r requirements.txt
python scripts/fetch_model.py            # omni191.onnx + coco.onnx, SHA-256 checked

python scripts/detect.py samples/bus.jpg # single image -> outputs/detection/
python tests/test_tracker.py             # 10 tracker tests, no model needed
python scripts/make_demo_clip.py         # builds samples/demo_pan.mp4 (synthetic pan)
python scripts/track_video.py            # tracked.mp4 + tracking.json + contact sheet
python scripts/benchmark.py              # latency.csv/json + latency_breakdown.png
```

`requirements.txt` covers detection, tracking and the CLI scripts. The optional Fashion-MNIST
classifier needs `requirements-legacy.txt`, and the high-accuracy YOLO11m/x workflow needs
`requirements-highacc.txt`.

Browser Studio:

```bash
python -m http.server 8000 -d docs
# open http://localhost:8000
```

The page is **English by default**; the **中文** button at the bottom switches every string, including
object names and the live-mode labels. Eight sample scenes are bundled, plus drag-and-drop upload, a
confidence slider and the upload history (`IndexedDB`, last 24 images, reopen / delete / clear).

## Tracking

![Tracking contact sheet](outputs/tracking/tracking_strip.png)

The Python tracker is a compact SORT variant in [`src/detection/tracker.py`](src/detection/tracker.py):

1. **Constant-velocity Kalman filter** over `(cx, cy, w, h)` predicts the next box for every track.
2. **Hungarian assignment** (`scipy.optimize.linear_sum_assignment`) matches predictions to detections.
3. **Class-aware gating**: a `Cup` detection never inherits a `Bowl` track, which removes the most
   common id switch in open-vocabulary detection.
4. **Lifecycle**: tentative → confirmed after `min_hits` associations, retired after `max_age` missed
   frames, so a one-frame false positive never becomes a stable id.

Running it on the synthetic pan clip (120 frames, 24 fps, both detectors):

```text
demo_pan.mp4  120 frames @ 24 fps  stride 1
  unique tracks 17  mean lifetime 55.8 frames  detect 586.3 ms/frame
  #1   Person     frames 112  span   2-113 score 0.49
  #6   Bus        frames 110  span  10-119 score 0.93
  #9   Person     frames 108  span  13-119 score 0.57
```

`tracking.json` records every track with its class, frame span, hit count and score, and
`tracking_strip.png` is the four-frame contact sheet above.

The browser uses a lighter version of the same idea in [`docs/vcore.js`](docs/vcore.js): class-aware
IoU matching with velocity prediction, plus a per-id display smoother so boxes glide between
detections instead of jumping at 1–3 Hz.

## Measured performance

`scripts/benchmark.py` separates the three costs that a single "ms per image" number hides:

| Configuration | Preprocess | Inference | Decode + NMS | Total | Throughput |
| --- | --- | --- | --- | --- | --- |
| COCO 80 · 320 px | 107 ms | 118 ms | 15 ms | **239 ms** | 4.2 fps |
| COCO 80 · 480 px | 72 ms | 222 ms | 13 ms | **307 ms** | 3.3 fps |
| COCO 80 · 640 px | 93 ms | 349 ms | 16 ms | **458 ms** | 2.2 fps |
| 191 classes · 480 px | 68 ms | 851 ms | 24 ms | **943 ms** | 1.1 fps |
| Hybrid end-to-end (480 + 640) | — | — | — | **1420 ms** | 0.7 fps |

![Latency breakdown](outputs/bench/latency_breakdown.png)

These numbers come from the Windows laptop this repository was developed on **while a background
service was holding about half a core** — the same script measured 3–4× faster on the same machine
when idle (COCO 320 at 34 ms, hybrid at ~0.6 s). Absolute latency is therefore machine- and
load-dependent; the reproducible part is the shape of the breakdown, and the script prints the
environment it ran on into `latency.json`.

In the browser (WebAssembly, single thread) the live view holds **57 fps of drawing** while detection
runs at **~1.2 Hz at 480 px** (≈0.75 s per analysed frame), which is why boxes are interpolated between
detections rather than snapped to each result.

## How it works

![Pipeline](docs/assets/detection_pipeline.png)

1. **Letterbox** — aspect ratio preserved, padded and normalized in a canvas; no server round trip.
2. **Two detectors** — a `YOLO11n` COCO model (11 MB) handles people and common objects; the
   `YOLO-World v2-S` open-vocabulary model (51 MB) covers the 191-class list. Person boxes from the
   COCO model are merged with the world-model output.
3. **Decode + class-aware NMS** — the raw `(1, C, A)` tensor becomes boxes, scores and classes;
   overlaps are suppressed per class, so a mug and a bowl can coexist.
4. **Track** (live mode) — Kalman prediction, Hungarian matching, id lifecycle, motion trail.

The page has three execution paths, all on the same weights: image mode runs on the main thread,
live mode in a worker, batch mode sequentially over a queue with a progress state per image.

## Detection examples

![Bus scene](outputs/detection/bus_en.jpg)

![Desk scene](outputs/detection/desk_en.jpg)

![Workspace](outputs/detection/workspace_en.jpg)

![Fusion comparison](outputs/detection/fusion_comparison.png)

All three are produced by the hybrid detector at confidence 0.25. The chart compares the same scenes
with the world model alone (grey) and with the COCO-fused pipeline (blue): person boxes on the group
photo go from 0 to 18, and every scene gains objects. The group photo itself is not published for
privacy reasons; only its counts are shown.

## Class list

191 classes in total: the 190 requested items (kitchen & dining, appliances, furniture, bedroom,
bathroom, clothing, footwear, bags, electronics, office, cleaning, tools, garden, transport, food,
leisure) plus `Person` so photos with people produce a person box.

| Group | Examples | Count |
| --- | --- | --- |
| Kitchen & dining | plate, bowl, mug, cutting board, pan | 20 |
| Appliances & tools | refrigerator, blender, kettle, can opener | 10 |
| Living room & furniture | sofa, bookshelf, curtain, lamp | 10 |
| Bedroom & sleep | mattress, pillow, duvet, nightstand | 10 |
| Bathroom & care | toothbrush, shampoo, razor, hair dryer | 20 |
| Clothing | t-shirt, sweater, jeans, dress | 10 |
| Footwear & accessories | sneakers, boots, belt, gloves | 10 |
| Bags & carry | wallet, keys, backpack, sunglasses | 10 |
| Electronics | smartphone, monitor, headphones, charger | 10 |
| Home gadgets | router, speaker, camera, flashlight | 10 |
| Office & study | pen, highlighter, stapler, envelope | 20 |
| Cleaning & laundry | mop, vacuum, detergent, trash can | 10 |
| Tools & hardware | hammer, wrench, tape measure, lightbulb | 10 |
| Outdoor & garden | shovel, lawn mower, grill, flowerpot | 10 |
| Transport & travel | car, bicycle, helmet, passport | 10 |
| Food & drink | bread, rice, egg, milk, water bottle | 10 |
| Leisure | book, board game, guitar, yoga mat | 10 |
| Extra | person | 1 |

## Project structure

```text
ai-vision-lab/
├── src/detection/
│   ├── preprocess.py        # letterbox + tensor
│   ├── postprocess.py       # decode + class-aware NMS
│   ├── detector.py          # ONNX session wrapper (thread budget capped)
│   ├── hybrid.py            # COCO + world-model fusion
│   ├── tracker.py           # Kalman + Hungarian multi-object tracker
│   ├── video.py             # H.264 writer via ffmpeg (OpenCV fallback)
│   ├── labels.py            # 191 names + Chinese labels + colours
│   └── coco_map.py          # COCO -> Vestra class mapping
├── scripts/
│   ├── fetch_model.py       # release download + SHA-256
│   ├── detect.py            # single-image CLI
│   ├── make_demo_clip.py    # synthetic pan clip for tracking
│   ├── track_video.py       # detection + tracking -> mp4, JSON, strip
│   └── benchmark.py         # latency breakdown + throughput figure
├── tests/test_tracker.py    # 10 unit tests: ids, occlusion, classes
├── docs/                    # Studio (GitHub Pages)
│   ├── index.html, style.css
│   ├── app.js               # image / live / batch UI, i18n, analytics, export
│   ├── vcore.js             # decode, NMS, tracker (shared with worker)
│   ├── worker.js            # ONNX Runtime Web inference off the main thread
│   └── assets/              # models, labels, samples, demo clip
├── outputs/
│   ├── detection/           # annotated photos
│   ├── tracking/            # tracked.mp4, tracking.json, contact sheet
│   ├── bench/               # latency.csv/json + figure
│   └── figures/             # legacy classifier figures (kept)
└── samples/                 # 10 photos, demo clip, credits
```

## Model & credits

- Detectors: **YOLO-World v2-S** (open vocabulary, 191 baked text prompts) and **YOLO11n** (COCO),
  exported by Ultralytics. Weights are **AGPL-3.0**, so this repository is AGPL-3.0 — see
  [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Both ONNX files are downloaded from this repository's release `v2.0.0` and verified against pinned
  SHA-256 hashes.
- Sample photos: `bus.jpg` / `zidane.jpg` from Ultralytics demo assets; the other eight are Unsplash
  photos, credited in [`samples/credits.json`](samples/credits.json).
- `samples/demo_pan.mp4` is synthetic: a sliding window over those two photos, built by
  `scripts/make_demo_clip.py`.

## Limitations

- **Zero-shot, not fine-tuned.** Open-vocabulary detection is weaker than a supervised detector on
  similar classes (`Cup`/`Mug`/`Glass`, `Sofa`/`Armchair`) and on tiny objects.
- **One model at a time in the tab.** The page keeps the 11 MB COCO model resident and loads the
  51 MB model only when you ask for 191 classes, because a low-memory tab cannot hold both.
- **Single-threaded WebAssembly.** No `SharedArrayBuffer` on GitHub Pages, so the browser path is
  several times slower than the Python path.
- **Tracking is IoU + motion only.** Fast crossings of two objects of the *same* class can swap ids;
  there is no appearance model or re-identification.
- **No segmentation or per-class thresholds.** Live mode uses one global confidence threshold.


## Experimental research: probabilistic scene reasoning

The optional Python research pipeline adds monotone confidence calibration and a learned binary pairwise Markov Random Field on top of existing detections, with damped belief propagation, distribution-shift stress tests and a standalone two-state Bayesian existence filter. It preserves the raw detector and browser behavior. No trained scene model or claim of improved real-image accuracy is bundled.

- [Method, manifest schema, ablations and reproduction commands](research/scene_reasoning.md)
- Run the model-free checks with `python tests/test_scene_reasoning.py`.

## Roadmap

- Fine-tune the open-vocabulary detector on a small curated set (kitchen, desk, wardrobe).
- Distil the 191-class model into a lighter student for sub-second browser inference.
- Add per-class thresholds and a "hide low-confidence" toggle.
- Add an appearance embedding to the tracker for same-class crossings and longer occlusions.
- Export a TFLite build for offline mobile use.
