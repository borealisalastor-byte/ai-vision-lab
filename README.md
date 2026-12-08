# Vestra · 191 everyday objects, detected in your browser

**English** | [简体中文](README.zh-CN.md)

[![Live demo](https://img.shields.io/badge/demo-open%20in%20browser-2F6BFF?style=flat-square)](https://borealisalastor-byte.github.io/ai-vision-lab/)
[![Classes](https://img.shields.io/badge/everyday%20classes-191-12B76A?style=flat-square)](#class-list)
[![Runtime](https://img.shields.io/badge/runtime-ONNX%20%2B%20WebAssembly-005CED?style=flat-square)](https://onnxruntime.ai/)
[![License](https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square)](LICENSE)

Upload a photo of a kitchen, desk, wardrobe or living room, and Vestra draws a box around every everyday object it recognises — 191 classes, from plates and mugs to laptops, drills and yoga mats. Detection runs locally through WebAssembly; images are never uploaded.

**Live demo:** https://borealisalastor-byte.github.io/ai-vision-lab/

> This repository previously hosted a Fashion-MNIST clothing classifier. The classifier code and figures are still in `src/` and `outputs/`, but the project now leads with 191-class object detection.

---

## What changed

| Before | Now |
| --- | --- |
| One clothing item per image | Many objects per photo, each with a box |
| 10 clothing classes | **191 everyday classes** (your 190-item list + `Person`) |
| Classifier only | Detection: boxes, labels, confidence, per-class counts |
| Static result figures | Upload your own photo and see results in the page |

## Try it locally

```bash
pip install -r requirements.txt
python scripts/fetch_model.py            # downloads omni191.onnx (62 MB (YOLO-World 50.8 + COCO 11), SHA-256 checked)
python scripts/detect.py samples/bus.jpg
```

Real output on the bundled bus photo (480 px input, CPU):

```text
bus.jpg  810x1080  63.6 ms  6 objects
  Bus 公交车                  0.79  [17, 226, 802, 760]
  Coat 外套                  0.37  [56, 449, 204, 706]
  Jacket 夹克                0.45  [222, 474, 346, 724]
  Jeans 牛仔裤                0.33  [53, 690, 206, 859]
  Person 人                 0.31  [668, 395, 807, 878]
  Person 人                 0.28  [48, 394, 246, 906]
```

Annotated images are saved to `outputs/detection/`. Options: `--conf 0.4` (stricter), `--no-zh` (English labels only), `--model` (custom ONNX).

Browser demo:

```bash
python -m http.server 8000 -d docs
# open http://localhost:8000
```

The page is **English by default**; the **中文** button at the bottom switches every string, including object names. It ships eight sample scenes, drag-and-drop upload, a confidence slider and per-class counts.

The page starts in **Fast mode** (COCO 80 classes, about 1.3 s, strongest for people) so a low-memory tab is never asked to hold both models. The **Full · 191 classes** button loads the open-vocabulary model on demand (about 3.2 s per image); if that load fails the page stays in fast mode instead of breaking.

## How it works

![Pipeline](docs/assets/detection_pipeline.png)

1. **Letterbox 480×480** — aspect ratio preserved, padded and normalized in the browser.
2. **YOLO-World v2-S ONNX + COCO YOLO11n** — the open-vocabulary detector whose text embeddings already encode the 191 class names (62 MB (YOLO-World 50.8 + COCO 11) fp32, opset 17).
3. **Decode + class-aware NMS** — person boxes from the COCO model are merged with the 191-class output, then raw `(1, 195, 4725)` output becomes boxes; same-class overlaps are suppressed.
4. **Draw and summarise** — boxes are scaled back to the original image, grouped by class with counts and best score.

## Measured performance

| Where | Input | Time per image | Model |
| --- | --- | --- | --- |
| Python + ONNX Runtime (CPU, 32 cores) | 480×480 | 47–64 ms | 62 MB (YOLO-World 50.8 + COCO 11) |
| Browser + WebAssembly (laptop, single thread) | 480×480 | 1.6–3.5 s | 62 MB (YOLO-World 50.8 + COCO 11) |

The browser is slower because an open-vocabulary model has to keep all 191 class embeddings and a heavier backbone. The page shows a loading state; the first inference includes warm-up.

## Detection examples

![Bus scene](outputs/detection/bus_en.jpg)

![Desk scene](outputs/detection/desk_en.jpg)

![Workspace](outputs/detection/workspace_en.jpg)

![Fusion comparison](outputs/detection/fusion_comparison.png)

All three are produced by the hybrid detector at confidence 0.25. The chart compares the same scenes with the world model alone (grey) and with the COCO-fused pipeline (blue): person boxes on the group photo go from 0 to 18, and every scene gains objects. The group photo itself is not published for privacy reasons; only its counts are shown.

## Class list

191 classes in total: the 190 items you listed (kitchen & dining, appliances, furniture, bedroom, bathroom, clothing, footwear, bags, electronics, office, cleaning, tools, garden, transport, food, leisure) plus `Person` so photos with people produce a person box.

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
├── src/detection/          # letterbox, decode/NMS, ONNX wrapper, 191 labels
│   ├── preprocess.py
│   ├── postprocess.py
│   ├── detector.py
│   └── labels.py
├── scripts/
│   ├── fetch_model.py      # release-asset download + SHA-256
│   └── detect.py           # CLI with annotated output
├── docs/                   # browser demo (GitHub Pages)
│   ├── index.html, app.js, style.css
│   └── assets/             # omni191.onnx, classes.json, samples, pipeline
├── tools/make_detection_diagram.py
├── samples/                # 10 photos + credits.json
├── outputs/detection/      # annotated results
└── src/                    # legacy Vestra classifier modules (kept for reference)
```

## Model & credits

- Detector: **YOLO-World v2-S** (open vocabulary) exported by Ultralytics with 191 baked text prompts; weights are **AGPL-3.0**, so this repository is AGPL-3.0 — see [LICENSE](LICENSE).
- Model is downloaded from this repository’s release `v2.0.0` and verified against a pinned SHA-256.
- Sample photos: `bus.jpg`/`zidane.jpg` from Ultralytics demo assets; the other eight are Unsplash photos, credited in [`samples/credits.json`](samples/credits.json).

## Limitations

- **Zero-shot, not fine-tuned.** Open-vocabulary detection is weaker than a supervised detector: expect false positives on similar objects (mug vs cup, wallet vs phone) and misses on tiny items (staples, paperclip, dental floss).
- **51 MB download and 1.6–3.5 s per image in the browser.** The Python path is 47–64 ms.
- Similar classes compete: `Cup`/`Mug`/`Glass`, `Sofa`/`Armchair`, `Shirt`/`T-shirt` are often confused.
- No tracking, segmentation or per-class thresholds.

## Roadmap

- Fine-tune YOLO-World on a small curated set for the classes that matter most (kitchen, desk, wardrobe).
- Distil the 191-class model into a lighter student for sub-second browser inference.
- Add per-class confidence tuning and a “hide low-confidence” toggle.
- Export a TFLite build for mobile offline use.