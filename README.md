<h1 align="center">Vestra Studio</h1>

<p align="center">
  <strong>Detect 191 everyday objects in a photo, track them through a live camera, or scan a whole folder — entirely in your browser.</strong>
</p>

<p align="center">
  <a href="https://borealisalastor-byte.github.io/ai-vision-lab/"><img alt="Live demo" src="https://img.shields.io/badge/demo-open%20in%20browser-2F6BFF?style=flat-square"></a>
  <a href="#class-list"><img alt="191 classes" src="https://img.shields.io/badge/classes-191-12B76A?style=flat-square"></a>
  <a href="https://onnxruntime.ai/"><img alt="ONNX Runtime Web + WebAssembly" src="https://img.shields.io/badge/runtime-ONNX%20%2B%20WebAssembly-005CED?style=flat-square"></a>
  <a href="https://github.com/borealisalastor-byte/ai-vision-lab/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/borealisalastor-byte/ai-vision-lab?style=flat-square&amp;logo=github&amp;color=2F6BFF"></a>
  <a href="https://github.com/borealisalastor-byte/ai-vision-lab/forks"><img alt="GitHub forks" src="https://img.shields.io/github/forks/borealisalastor-byte/ai-vision-lab?style=flat-square&amp;logo=github&amp;color=12B76A"></a>
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <strong>#1 on encoreshao’s Computer Vision list for new repositories</strong> · Dec 9–12, 2026<br>
  <sub>This <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/index.js#L224-L229">independent ranking</a> sorts repositories created in the past 7 days by total stars ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-09.csv">Dec 9</a> ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-10.csv">Dec 10</a> ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-11.csv">Dec 11</a> ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-12.csv">Dec 12</a></sub>
</p>

<p align="center">
  <img src="outputs/tracking/tracking_demo.webp" alt="Animated tracking demo: Person, Bus, Jacket, Coat and Jeans boxes keep persistent IDs across a street scene" width="640">
</p>

<p align="center"><sub>Persistent tracking IDs in motion — a four-second loop from the synthetic pan clip, rendered locally by the Python pipeline.</sub></p>

---

## Overview

Vestra Studio is a local-first computer-vision workbench built around one model stack and three browser workflows. Label a photo, follow objects through a camera with persistent IDs, or scan an entire folder and export one CSV. Detection, tracking and export all run in the browser, and no frame leaves the device.

The repository also contains the Python tooling used to build and evaluate the system: detection and tracking CLIs, COCO128 precision and recall experiments, latency benchmarks, and an optional research pipeline for probabilistic scene reasoning.

| Capability | Detail |
| --- | --- |
| **Classes** | 191 everyday objects, including `Person` |
| **Modes** | Image · Live camera · Batch |
| **Runtime** | ONNX Runtime Web (WebAssembly) — no server round trip |
| **Tracking** | SORT-style, class-aware, persistent IDs |
| **Exports** | JSON and CSV, per image and per batch |
| **License** | AGPL-3.0 |

**Jump to:** [Quick start](#quick-start) · [Three modes](#three-modes) · [How it works](#how-it-works) · [Tracking](#tracking) · [Accuracy and performance](#accuracy-and-performance) · [Class list](#class-list) · [Project structure](#project-structure) · [Roadmap](#roadmap)

## Quick start

### Run the Studio in the browser

**[Open the live demo](https://borealisalastor-byte.github.io/ai-vision-lab/)** — no installation required; the models load on demand.

Or serve the static front end locally:

```bash
python -m http.server 8000 -d docs
# http://localhost:8000
```

The interface is **English by default**; the **中文** button switches every string, including object names and live-mode labels. The page bundles eight sample scenes, drag-and-drop upload, a confidence slider and an IndexedDB history (last 24 images).

### Run the Python tooling

```bash
python -m pip install -r requirements.txt
python scripts/fetch_model.py              # omni191.onnx + coco.onnx, SHA-256 checked

python scripts/detect.py samples/bus.jpg   # single image -> outputs/detection/
python scripts/make_demo_clip.py           # rebuild the synthetic tracking clip
python scripts/track_video.py              # tracked.mp4 + tracking.json + tracking_strip.png
python scripts/benchmark.py                # latency.csv/json + latency_breakdown.png
python tests/test_tracker.py               # 10 tracker tests, no model needed
```

The Python dependencies are split by use case:

| File | Enables |
| --- | --- |
| `requirements.txt` | detection, tracking and the CLI scripts |
| `requirements-highacc.txt` | the optional YOLO11m/x high-accuracy workflow |
| `requirements-legacy.txt` | the legacy Fashion-MNIST classifier |

## Three modes

| Mode | What it does |
| --- | --- |
| **Image** | Drop a photo or pick a sample. Boxes, labels and per-class counts appear on a canvas; an analytics panel breaks down preprocess, inference and decode time. `Export JSON` / `Export CSV` write the results out. |
| **Live camera** | Use a webcam or the bundled demo clip. Frames are analysed in a Web Worker while the page keeps rendering at display refresh rate. Each object gets a persistent ID, a fading motion trail and a display smoother between detections. |
| **Batch** | Queue several photos, press `Scan all`, and watch each image get scanned and summarised: total objects, distinct classes, wall time and per-image latency. One CSV covers the whole batch. |

Choose **Detail** in Image to rescan the current photo. For a batch, select **Detail** and press **Scan all** again. [Compare accuracy and runtime](#detail-mode-for-photos).

## Showcase

These still frames are produced by the hybrid detector at confidence 0.25. The [tracking contact sheet](#tracking) shows how IDs persist through the bus sequence.

| Workspace | Desk |
| :---: | :---: |
| ![Workspace detection](outputs/detection/workspace_en.jpg) | ![Desk detection](outputs/detection/desk_en.jpg) |
| *Hybrid detection at confidence 0.25* | *Hybrid detection at confidence 0.25* |

![Fusion comparison](outputs/detection/fusion_comparison.png)

*Fusion comparison at the same confidence threshold. The chart compares the world model alone (grey) with the COCO-fused pipeline (blue): person boxes on the group photo go from 0 to 18, and every scene gains objects. The group photo itself is not published for privacy reasons; only its counts are shown.*

## How it works

![Detection pipeline](docs/assets/detection_pipeline.png)

1. **Letterbox** — aspect ratio preserved, padded and normalized in a canvas; no server round trip.
2. **Two detectors** — Fast and Detail use `YOLO11n` (11 MB) for the 32 classes shared by COCO and Vestra. Full loads `YOLO-World v2-S` (51 MB) for all 191 classes.
3. **Decode + class-aware NMS** — the raw `(1, C, A)` tensor becomes boxes, scores and classes; overlaps are suppressed per class so a mug and a bowl can coexist.
4. **Track (live mode)** — Kalman prediction, Hungarian matching, ID lifecycle and motion trails.

The three execution paths share the same weights: image mode runs on the main thread, live mode in a worker, and batch mode sequentially over a queue with a progress state per image.

## Tracking

<p align="center">
  <img src="outputs/tracking/tracking_strip.png" alt="Four-frame tracking contact sheet showing persistent Person and Bus IDs across a street scene" width="780">
</p>

The Python tracker is a compact SORT variant in [`src/detection/tracker.py`](src/detection/tracker.py):

1. **Constant-velocity Kalman filter** over `(cx, cy, w, h)` predicts the next box for every track.
2. **Hungarian assignment** (`scipy.optimize.linear_sum_assignment`) matches predictions to detections.
3. **Class-aware gating** — a `Cup` detection never inherits a `Bowl` track, which removes the most common ID switch in open-vocabulary detection.
4. **Lifecycle** — tentative → confirmed after `min_hits` associations, retired after `max_age` missed frames, so a one-frame false positive never becomes a stable ID.

Running it on the synthetic pan clip (120 frames, 24 fps, both detectors):

```text
demo_pan.mp4  120 frames @ 24 fps  stride 1
  unique tracks 17  mean lifetime 55.8 frames  detect 586.3 ms/frame
  #1   Person     frames 112  span   2-113 score 0.49
  #6   Bus        frames 110  span  10-119 score 0.93
  #9   Person     frames 108  span  13-119 score 0.57
```

`tracking.json` records every track with its class, frame span, hit count and score, and `tracking_strip.png` is the four-frame contact sheet above. The animated loop at the top is a four-second excerpt of `tracked.mp4`, saved as `tracking_demo.webp`.

The browser uses a lighter version of the same idea in [`docs/vcore.js`](docs/vcore.js): class-aware IoU matching with velocity prediction, plus a per-ID display smoother so boxes glide between detections instead of jumping at 1–3 Hz.

## Accuracy and performance

All numbers below are produced by scripts in this repository.

### Detail mode for photos

Fast runs once at 640 px. Detail adds a mirrored 960 px pass with the same weights. It pairs boxes of the same class at IoU ≥ 50%, weights their coordinates by confidence and lowers the score when the boxes disagree. A missing view contributes zero. The slider filters the combined scores. JSON exports record the mode. Fast remains the default and live tracking stays single-pass.

| Mode | IoU | Precision | Recall | Small-object recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 50% | 77.75% | 47.00% | 31.17% | 53.00% | 58.59% |
| Detail | 50% | 81.43% | 49.01% | 34.17% | 50.99% | 61.19% |
| Fast | 75% | 60.59% | 36.63% | 21.03% | 63.37% | 45.66% |
| Detail | 75% | 66.65% | 40.11% | 25.42% | 59.89% | 50.08% |

We fixed the score threshold at 25% and matched predictions one-to-one within each class. Each of the 512 COCO val2017 photos contains at least two mapped objects covering at most 1% of the frame each. Small-object recall uses that cutoff. The other metrics cover all mapped objects on these photos. Results apply to this targeted sample.

We excluded the four development sets (seeds 2026–2029) before drawing two disjoint sets with seeds 2030 and 2031. At 50% IoU, paired 95% bootstrap intervals for the gains were +2.63 to +4.78 percentage points for precision and +1.29 to +2.74 for recall (10,000 resamples by photo).

The table uses Pillow, NumPy, CPU ONNX Runtime and the Studio JavaScript decoder in Node.js. A separate Chromium check on the first 32 photos from each set used the Batch UI and WebAssembly. At 50% IoU, precision rose from 78.99% to 83.17% and recall from 46.71% to 51.05%. The batch took 42 s in Fast and 124 s in Detail on the test machine. Timing varies by device.

Put the complete [YOLO labels](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip) in `labels/val2017` and the listed photos in `images/val2017` under the same COCO root.

```bash
node --test tests/test_vcore.js
python scripts/evaluate_browser.py /path/to/coco --list-images
python scripts/evaluate_browser.py /path/to/coco
```

### Latency

`scripts/benchmark.py` separates the three costs hidden by a single "ms per image" number:

| Configuration | Preprocess | Inference | Decode + NMS | Total | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| COCO 80 · 320 px | 107 ms | 118 ms | 15 ms | **239 ms** | 4.2 fps |
| COCO 80 · 480 px | 72 ms | 222 ms | 13 ms | **307 ms** | 3.3 fps |
| COCO 80 · 640 px | 93 ms | 349 ms | 16 ms | **458 ms** | 2.2 fps |
| 191 classes · 480 px | 68 ms | 851 ms | 24 ms | **943 ms** | 1.1 fps |
| Hybrid end-to-end (480 + 640) | — | — | — | **1420 ms** | 0.7 fps |

![Latency breakdown](outputs/bench/latency_breakdown.png)

> **Measurement note.** These timings were captured on the development Windows laptop while a background service held roughly half a core. On an idle machine the same script measured 3–4× faster (COCO 320 at 34 ms, hybrid at ~0.6 s). Absolute latency depends on the machine and load; the reproducible part is the shape of the breakdown, and the script records its environment in `latency.json`.

In the browser (WebAssembly, single thread) the live view holds **57 fps of drawing** while detection runs at **~1.2 Hz at 480 px** (≈0.75 s per analysed frame). That gap is why boxes are interpolated between detections rather than snapped to each result.

### High-accuracy photo detection (optional)

An optional Python path for photos, returning original-image boxes, Vestra class IDs and scores for classes shared with COCO. It runs pretrained YOLO11x at 640 px square with a 37% score cutoff. Expect more compute per photo; the browser and CLI defaults stay unchanged.

```bash
python -m pip install -r requirements-highacc.txt
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt -o models/yolo11x.pt
python scripts/dual_detect.py samples/bus.jpg
```

| COCO128 pilot | Precision | Recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| Development | 88.35% | 55.15% | 44.85% | 67.91% |
| Test | 93.22% | 74.83% | 25.17% | 83.02% |

We compared YOLO11m, YOLO11x and their fusion on development images, maximizing F1 among configurations with at least 88.30% precision. Matching is one-to-one within class at 50% IoU. The reused test split may overlap pretraining, so validate on independent images.

To reproduce the selection, run `real_precision.py` as described below, download YOLO11m, then run:

```bash
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt -o models/yolo11m.pt
python scripts/dual_detect.py /path/to/coco128 --collect m
python scripts/dual_detect.py /path/to/coco128 --collect x
python scripts/dual_detect.py --select
```

The result is written to `outputs/real-pilot/dual.json`.

### Small Recovery (optional)

Use this mode when missing small objects is costly. It keeps the YOLO11x detections and adds corroborated boxes covering at most 1% of the image. Extra passes increase latency and memory use. Added scores are capped at 0.369 for ranking.

Install the dependencies and download both YOLO11x and YOLO11m as described above, then run

```bash
python scripts/fetch_model.py
python scripts/small_recovery.py samples/bus.jpg
```

| YOLO11x → recovery (IoU ≥ 50%) | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| COCO128 test | 93.22% → 93.50% | 74.83% → 78.23% | 83.02% → 85.19% |
| COCO128 fit | 90.00% → 87.96% | 64.54% → 66.93% | 75.17% → 76.02% |
| Penn-Fudan (people) | 67.18% → 67.18% | 98.88% → 98.88% | 80.00% → 80.00% |

The test split was reused. Only 54.55% of added boxes matched annotations on the fit split. The Penn-Fudan sample had no annotated pedestrians within the 1% area limit. Both metrics may not improve on new data. Browser and existing CLI defaults are unchanged.

After the COCO128 evaluation above, reproduce the comparisons below. The last command also requires extracted [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip) data and reuses per-image caches.

```bash
python scripts/cache_views.py /path/to/coco128
python scripts/small_recovery.py
python scripts/check_recovery.py --collect /path/to/coco128 /path/to/PennFudanPed
```

#### Strict recovery and early exits

Run `python scripts/small_recovery.py samples/bus.jpg --strict` to require same-class matches at 50% IoU or higher in both the original and mirrored 960 px views. Each view needs a score of at least 15%, raised to 25% for boxes smaller than 0.1% of the image. Standard recovery remains the default.

Both modes skip YOLO11m when no rejected YOLO11x box can support a new detection. They skip auxiliary ONNX inference when the primary models have no eligible new candidate. On the sample below, 12.50% of photos skipped YOLO11m and 56.25% skipped auxiliary ONNX inference. These overlapping rates measure skipped work, not elapsed time.

| COCO val2017 small-object sample · IoU ≥ 50% | Precision | Recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11x | 85.63% | 65.32% | 34.68% | 74.11% |
| Small Recovery | 83.06% | 69.13% | 30.87% | 75.46% |
| Small Recovery `--strict` | 84.03% | 67.11% | 32.89% | 74.63% |

Strict recovery removed some false positives and some true detections. We fixed the settings before evaluation. From the complete [YOLO labels](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip), we sorted filenames and sampled 48 photos with seed 2026, each containing at least two mapped objects covering at most 1% of the image each. We scored all mapped objects on these photos. This is a targeted sample, not a full COCO benchmark. Place labels under `labels/val2017` and the listed images under `images/val2017`. The last command replays cached predictions.

```bash
python scripts/evaluate_recovery.py --list-images /path/to/coco
python scripts/evaluate_recovery.py --collect /path/to/coco
python scripts/evaluate_recovery.py
```

### Multi-scale fusion (optional)

Run `python scripts/multiscale_recovery.py samples/bus.jpg` with the YOLO11x and YOLO11m weights above. Both detectors run at 640 px. YOLO11m also runs at 1152 px on every photo. Each view contributes at most one same-class box per cluster at IoU ≥ 55%. YOLO11x contributes 60% of the score and the high-resolution view contributes 40%. Missing votes count as zero. The 640 px medium model helps localize the box without voting twice. A 31% score cutoff precedes same-class duplicate suppression. Fusion can move or drop original boxes. The default mode stays unchanged.

| COCO val2017 holdout | Precision | Recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| Small Recovery · IoU ≥ 50% | 77.30% | 61.64% | 38.36% | 68.59% |
| Multi-scale · IoU ≥ 50% | 79.38% | 63.04% | 36.96% | 70.27% |
| Small Recovery · IoU ≥ 75% | 66.49% | 53.02% | 46.98% | 58.99% |
| Multi-scale · IoU ≥ 75% | 68.66% | 54.53% | 45.47% | 60.78% |

At 50% IoU the paired 95% bootstrap intervals for the changes in percentage points were +0.17 to +4.01 for precision and +0.11 to +2.72 for recall. Both intervals exclude zero on this sample.

After tuning on the seed 2026 and 2027 samples, we froze the rule and drew 96 other eligible photos with seed 2028. Both methods ran on the same photos. We matched all mapped classes one-to-one in score order within each class. These results apply to this small-object-enriched sample. Collection requires the COCO files above and the original ONNX weights. Replay uses the saved cache and NumPy.

```bash
python scripts/evaluate_recovery.py --holdout --list-images /path/to/coco
python scripts/evaluate_recovery.py --holdout --collect /path/to/coco
python scripts/evaluate_recovery.py --holdout
```

#### Optional YOLO11x pass at 960 px

Use `--x960` to run a second YOLO11x pass at 960 px with the weights already in memory. This adds computation to every photo. The mode also changes the fusion weights and thresholds, so the comparison measures the combined effect. Omit the flag to keep the original multi-scale output.

| COCO val2017 · separate sample | Precision | Recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| Multi-scale · IoU ≥ 50% | 79.12% | 62.59% | 37.41% | 69.89% |
| Multi-scale + `--x960` · IoU ≥ 50% | 80.10% | 63.75% | 36.25% | 71.00% |
| Multi-scale · IoU ≥ 75% | 69.29% | 54.81% | 45.19% | 61.20% |
| Multi-scale + `--x960` · IoU ≥ 75% | 68.74% | 54.71% | 45.29% | 60.93% |

Both methods use the same photos. We tuned the new mode on the preceding sample, froze the settings and drew 96 other eligible photos with seed 2029. We excluded all three prior samples. We scored all mapped classes. Compare the paired rows here, since the preceding table uses different images.

At 50% IoU, recall for objects covering at most 1% of the image rose from 49.38% to 51.25%. Both precision and recall fell slightly at 75% IoU, so this pass remains optional.

At 50% IoU, paired 95% bootstrap intervals in percentage points were -0.18 to +2.13 for precision and +0.31 to +2.03 for recall. An interval spanning zero leaves the direction of change uncertain.

```bash
python scripts/multiscale_recovery.py samples/bus.jpg --x960
python scripts/evaluate_recovery.py --x960 --list-images /path/to/coco
python scripts/evaluate_recovery.py --x960 --collect /path/to/coco
python scripts/evaluate_recovery.py --x960
```

### Reducing missed detections (optional)

The optional Python mode writes annotated JPEGs and box JSON to `outputs/recall/`; the browser stays unchanged.

```bash
python -m pip install -r requirements.txt
python scripts/fetch_model.py
python scripts/recall.py samples/bus.jpg
```

Keep `consensus` for the previous precision balance. To minimise misses, run `python scripts/recall.py --profile extended samples/bus.jpg`. On this pilot, the miss rate fell **12.50% relative** to consensus at a cost of **4.04 percentage points of precision**. Use `recall_first` when inference time is tighter.

| COCO128 pilot | Precision | Recall | Miss rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 86.96% | 54.42% | 45.58% | 66.95% |
| Strict | 95.89% | 47.62% | 52.38% | 63.64% |
| Original + mirror | 90.70% | 53.06% | 46.94% | 66.95% |
| `consensus` | 88.30% | 56.46% | 43.54% | 68.88% |
| `recall_first` | 86.14% | 59.18% | 40.82% | 70.16% |
| `verified` | 86.00% | 58.50% | 41.50% | 69.64% |
| `extended` | 84.26% | 61.90% | 38.10% | 71.37% |

- `consensus` combines the original, mirrored and high-resolution original views. Scores ≥ 0.50 pass directly; otherwise it requires two views with same-class scores ≥ 0.225 and IoU ≥ 0.50.
- `recall_first` lowers those two floors to 0.20 and IoU 0.45.
- `verified` and `extended` add a high-resolution mirror. Below 0.45 they require three supporting views at 45% IoU, with score floors of 0.20 and 0.15 respectively.
- Unmapped classes retain the original 25% cutoff.

Matching is one-to-one at 50% IoU or higher; miss rate = 100% − recall. Settings were selected on development images and the pilot test split was reused for exploration. COCO train2017 may overlap detector training; validate on independent images before generalising. The earlier MRF experiment showed no clear AP gain, so these modes use raw scores.

Unpack [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) and run:

```bash
python scripts/real_precision.py /path/to/coco128
python scripts/recall.py --pilot /path/to/coco128
```

This regenerates `outputs/recall/comparison.json`.

## Class list

191 classes in total: the 190 requested items (kitchen & dining, appliances, furniture, bedroom, bathroom, clothing, footwear, bags, electronics, office, cleaning, tools, garden, transport, food, leisure) plus `Person`, so photos with people produce a person box.

| Group | Examples | Count |
| --- | --- | ---: |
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
├── docs/                    # Vestra Studio (GitHub Pages)
│   ├── index.html, style.css
│   ├── app.js               # image / live / batch UI, i18n, analytics, export
│   ├── vcore.js             # decode, NMS, tracker (shared with the worker)
│   ├── worker.js            # ONNX Runtime Web inference off the main thread
│   └── assets/              # models, labels, samples, demo clip
├── src/
│   ├── detection/           # Python detection, fusion, tracking and labels
│   │   ├── detector.py
│   │   ├── hybrid.py
│   │   ├── preprocess.py
│   │   ├── postprocess.py
│   │   ├── tracker.py
│   │   ├── video.py
│   │   ├── labels.py
│   │   └── coco_map.py
│   └── ...                  # legacy Fashion-MNIST modules
├── scripts/                 # CLIs, benchmarks and experiments
│   ├── detect.py
│   ├── track_video.py
│   ├── benchmark.py
│   ├── dual_detect.py       # high-accuracy YOLO11m/x workflow
│   ├── recall.py            # multi-view recall profiles
│   ├── real_precision.py
│   ├── scene_experiment.py
│   ├── fetch_model.py
│   └── make_demo_clip.py
├── tests/                   # tracker + scene reasoning tests
├── research/                # probabilistic scene reasoning notes
├── tools/                   # ONNX export and diagram generators
├── outputs/                 # figures, JSON, videos and benchmark artefacts
├── samples/                 # photos, synthetic clip and credits
├── requirements.txt         # detection, tracking and CLI
├── requirements-highacc.txt # optional YOLO11m/x workflow
├── requirements-legacy.txt  # legacy Fashion-MNIST classifier
├── config.py                # legacy classifier configuration
├── run_all.py               # legacy Fashion-MNIST pipeline
└── run_advanced.py          # legacy classifier experiments
```

## Research: probabilistic scene reasoning

The optional Python research pipeline adds monotone confidence calibration and a learned binary pairwise Markov Random Field on top of existing detections, with damped belief propagation, distribution-shift stress tests and a standalone two-state Bayesian existence filter. It preserves the raw detector and browser behaviour. No trained scene model or claim of improved real-image accuracy is bundled.

- [Method, manifest schema, ablations and reproduction commands](research/scene_reasoning.md)
- Run the model-free checks: `python tests/test_scene_reasoning.py`

## Limitations

| Limitation | Impact |
| --- | --- |
| **Zero-shot, not fine-tuned** | Open-vocabulary detection is weaker than a supervised detector on similar classes (`Cup`/`Mug`/`Glass`, `Sofa`/`Armchair`) and on tiny objects. |
| **One model at a time** | The page keeps the 11 MB COCO model resident and loads the 51 MB model only when 191 classes are requested, because a low-memory tab cannot hold both. |
| **Single-threaded WebAssembly** | GitHub Pages has no `SharedArrayBuffer`, so the browser path is several times slower than the Python path. |
| **Tracking is IoU + motion only** | Fast crossings of two objects of the same class can swap IDs; there is no appearance model or re-identification. |
| **No segmentation or per-class thresholds** | Live mode uses one global confidence threshold. |

## Roadmap

- [ ] Fine-tune the open-vocabulary detector on a small curated set (kitchen, desk, wardrobe).
- [ ] Distil the 191-class model into a lighter student for sub-second browser inference.
- [ ] Add per-class thresholds and a "hide low-confidence" toggle.
- [ ] Add an appearance embedding to the tracker for same-class crossings and longer occlusions.
- [ ] Export a TFLite build for offline mobile use.

## Credits and license

- **Detectors** — YOLO-World v2-S (open vocabulary, 191 baked text prompts) and YOLO11n (COCO), exported by Ultralytics. Weights are **AGPL-3.0**, so this repository is AGPL-3.0; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **ONNX checkpoints** — both files are downloaded from this repository's release `v2.0.0` and verified against pinned SHA-256 hashes.
- **Sample photos** — `bus.jpg` and `zidane.jpg` are from Ultralytics demo assets; the other eight are Unsplash photos credited in [`samples/credits.json`](samples/credits.json).
- **Demo clip** — `samples/demo_pan.mp4` is synthetic: a sliding window over those two photos, built by `scripts/make_demo_clip.py`.

<p align="center"><sub>Vestra Studio · local-first vision for the browser</sub></p>

<details>
<summary><strong>What changed in v3</strong></summary>

| Before (v2) | Now (v3 Studio) |
| --- | --- |
| One image at a time | **Image · Live camera · Batch** modes in one page |
| Static boxes | **Persistent track IDs**, motion trails and Kalman prediction in live mode |
| Two models loaded on demand in the page | Detection runs in a **Web Worker**, so the live view keeps painting at 60 fps |
| "ms per image" | **Latency breakdown** (preprocess / inference / decode), class histogram, confidence distribution |
| No way to take results out | **JSON / CSV export** for a single image and for a whole batch |
| Python scripts only ran detection | **SORT tracker**, video tracking script, benchmark script and unit tests |
| 32-thread default sessions | Intra-op threads capped, so two ONNX sessions no longer fight each other |

</details>

<details>
<summary><strong>Legacy Fashion-MNIST classifier</strong></summary>

The repository started as a Fashion-MNIST clothing classifier. Those modules remain under `src/` for reference; their dependencies are in `requirements-legacy.txt`. The active project is the 191-class detection Studio.

</details>
