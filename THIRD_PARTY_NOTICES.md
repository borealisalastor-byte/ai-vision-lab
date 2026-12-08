# Third-party notices

Vestra's own source code is licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`). See [LICENSE](LICENSE). The project depends on the components below; their licenses apply to those components.

| Component | Version / source | License | Used for |
| --- | --- | --- | --- |
| Ultralytics YOLO-World v2-S weights (`yolov8s-worldv2.pt`) | ultralytics/assets release | AGPL-3.0 | Open-vocabulary 191-class detector exported to `omni191.onnx` |
| Ultralytics YOLO11n COCO weights (`yolo11n.onnx`) | ultralytics/assets release | AGPL-3.0 | Person and common-object boxes merged into the 191-class output |
| Ultralytics Python package | 8.4.x | AGPL-3.0 | Model export and prompt embedding |
| ONNX Runtime / ONNX Runtime Web | 1.17+ / 1.23 | MIT | CPU and browser inference |
| NumPy | 1.26+ | BSD-3-Clause | Tensor handling |
| Pillow | 10+ | HPND | Image decoding and drawing |
| Requests | 2.31+ | Apache-2.0 | Model and sample download |
| Sample photos `bus.jpg`, `zidane.jpg` | Ultralytics demo assets | AGPL-3.0 (asset distribution) | Demo scenes |
| Other sample photos | Unsplash | Unsplash License | Demo scenes, credited in `samples/credits.json` |

## Redistribution notes

- The exported ONNX models embed Ultralytics-derived weights, so redistributing them (including via this repository's release assets) keeps them under AGPL-3.0. Downstream users must comply with AGPL-3.0 when they redistribute the models or a modified version of this project.
- Unsplash photos are used under the Unsplash License; author and source links are recorded in `samples/credits.json` and should be preserved when redistributing the sample set.
- If you replace the Ultralytics weights with a permissively licensed detector, you may relicense Vestra's own code, but the notices above must be updated accordingly.
