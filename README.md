# Vestra: Apparel Classification Benchmarks

**English** | [简体中文](README.zh-CN.md)

[![Live demo](https://img.shields.io/badge/demo-try%20in%20browser-2F6BFF?style=flat-square)](https://borealisalastor-byte.github.io/ai-vision-lab/)
[![Accuracy](https://img.shields.io/badge/test%20accuracy-92.28%25-12B76A?style=flat-square)](#results)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?style=flat-square)](https://www.tensorflow.org/)
[![ONNX](https://img.shields.io/badge/inference-ONNX%20%2B%20WebAssembly-005CED?style=flat-square)](https://onnxruntime.ai/)

A garment classifier you can actually try: upload a photo and the model runs **entirely in your browser** through ONNX Runtime Web — no server, no upload, no API key. Behind the demo sits a reproducible benchmark comparing three classical ML baselines with three CNN variants on Fashion-MNIST.

**Try it:** https://borealisalastor-byte.github.io/ai-vision-lab/

---

## Why this project

- **Runs where you are.** The 3.4 MB ONNX model is downloaded once, then every prediction happens locally on your CPU via WebAssembly. Images never leave the device.
- **Not a single-number demo.** Three classical baselines, a base CNN, a fine-tuned CNN, an SE-attention CNN, and a validation-tuned ensemble — all evaluated on the same 10,000-image test split.
- **Reproducible end to end.** One command trains, one command evaluates, one command exports the browser model, and the ONNX export is numerically verified against Keras (max difference < 1e-6).
- **Honest error analysis.** The README shows where the model fails: shirt vs. coat vs. pullover confusion is a resolution problem, not a capacity problem.

## Try the demo locally

```bash
git clone https://github.com/borealisalastor-byte/ai-vision-lab.git
cd ai-vision-lab
python -m http.server 8000 -d docs
# open http://localhost:8000
```

The page loads `docs/assets/vestra.onnx`, renders 12 test-set samples, and accepts drag-and-drop images. Light-background photos are automatically inverted to match the dark-background training distribution.

![Architecture](docs/assets/architecture.png)

## Results

Test split: 10,000 images. Baselines use raw or PCA-reduced pixels; neural models report accuracy with test-time augmentation (TTA) where noted.

| Model | Test accuracy | Macro F1 | Params | Train time (CPU) |
| --- | --- | --- | --- | --- |
| Logistic Regression (PCA-50) | 0.8228 | 0.8218 | — | 183.6 s |
| Linear SVM (PCA-50) | 0.8126 | 0.8081 | — | 27.2 s |
| Random Forest (200 trees) | 0.8762 | 0.8747 | — | 37.4 s |
| CNN (Keras) | 0.9194 | 0.9197 | 871,978 | 1,071.4 s |
| CNN fine-tuned + TTA | 0.9224 | 0.9219 | 871,978 | 372.4 s |
| SE-CNN v2 + TTA | 0.9069 | 0.9078 | 311,466 | 2,243.5 s |
| **Ensemble ft + v2 (TTA)** | **0.9228** | **0.9225** | 1.18 M | — |

- Ensemble weights are selected on the 6,000-image validation split only; the test split is never used for tuning.
- The ensemble beats the original CNN by **+0.34 accuracy points** and the strongest classical baseline by **+4.66 points**.
- Environment: Windows CPU (32 cores), TensorFlow 2.22, batch size 128, Adam.

![Model comparison](outputs/figures/model_comparison.png)

![Training curves](outputs/figures/training_curves.png)

![Ensemble weight search](outputs/figures/ensemble_weight_sweep.png)

## Error analysis

![Confusion matrix](outputs/figures/confusion_matrix_ensemble.png)

Two patterns dominate the remaining errors:

1. **Upper-body garments** — Shirt is confused with T-shirt/top, Pullover and Coat. At 28×28 the silhouettes are nearly identical; collar, buttons and hem length carry most of the signal.
2. **Footwear boundaries** — a small number of Sneaker / Ankle boot / Sandal mixes caused by overlapping outlines.

![Per-class F1](outputs/figures/per_class_f1_ensemble.png)

![Misclassified](outputs/figures/misclassified.png)

## Dataset and splits

Fashion-MNIST: 10 classes of 28×28 grayscale clothing, 60,000 train / 10,000 test, balanced.

| Label | Class | Label | Class |
| --- | --- | --- | --- |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

A 9:1 random validation split is carved from the training set with a fixed seed, giving **54,000 / 6,000 / 10,000**. Pixels are normalized to `[0, 1]`.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
python run_all.py            # EDA + baselines + base CNN + evaluation
python run_advanced.py       # fine-tune + SE-CNN + ensemble + ONNX export
```

> **Windows note**: TensorFlow ships deeply nested headers. If your virtual environment path exceeds 260 characters you will hit `OSError: No such file or directory`; create it at a short path such as `C:\tfenv`.

Run individual stages from the project root:

```bash
python -m src.eda
python -m src.baselines
python -m src.train --epochs 15
python -m src.finetune --epochs 4 --lr 2e-4
python -m src.train_v2 --epochs 18
python -m src.evaluate
python -m src.evaluate_v2
python -m tools.export_onnx
python -m src.predict --index 7
python -m src.predict --image photo.png
```

## Project structure

```text
ai-vision-lab/
├── config.py                 # paths, hyperparameters, class names, seed
├── run_all.py                # baselines + base CNN pipeline
├── run_advanced.py           # fine-tune + SE-CNN + ensemble + ONNX
├── requirements.txt
├── src/
│   ├── data.py               # loading, train/val split, preprocessing
│   ├── eda.py                # dataset overview figures
│   ├── models.py             # base CNN (Keras Functional API)
│   ├── models_v2.py          # SE-attention CNN
│   ├── baselines.py          # logistic regression / linear SVM / random forest
│   ├── train.py              # base CNN training
│   ├── train_v2.py           # SE-CNN training (cosine schedule, label smoothing)
│   ├── finetune.py           # low-LR fine-tuning
│   ├── tta.py                # test-time augmentation
│   ├── evaluate.py           # base evaluation and figures
│   ├── evaluate_v2.py        # ensemble weight search and evaluation
│   ├── predict.py            # single-image inference
│   └── visualize.py          # shared plotting style
├── tools/
│   ├── export_onnx.py        # Keras → ONNX with numerical verification
│   └── make_architecture.py  # architecture diagram
├── docs/                     # static browser demo (GitHub Pages)
│   ├── index.html
│   ├── app.js
│   ├── style.css
│   └── assets/               # vestra.onnx, samples, architecture.png
└── outputs/                  # figures, metrics, predictions, models
```

## How the CNN works

```text
Input (28×28×1)
└─ Augmentation: rotation 0.06 / zoom 0.10 / translation 0.08 / contrast 0.10
   ├─ Conv 3×3 ×32 → BN → ReLU → Conv ×32 → BN → ReLU → SE → MaxPool → Dropout 0.25
   ├─ Conv 3×3 ×64 → BN → ReLU → Conv ×64 → BN → ReLU → SE → MaxPool → Dropout 0.25
   ├─ Conv 3×3 ×128 → BN → ReLU → Conv ×128 → BN → ReLU → SE → MaxPool → Dropout 0.35
   ├─ GlobalAveragePooling → Dense 128 → Dropout 0.40
   └─ Dense 10 → Softmax
```

Vestra v2 uses Squeeze-Excitation channel attention after each convolutional stage, a cosine learning-rate schedule and label smoothing 0.05. The browser demo uses the fine-tuned base CNN (92.10% without TTA); the README headline number (92.28%) comes from the TTA ensemble.

## Reproducibility notes

- `SEED=42` for NumPy splitting and `keras.utils.set_random_seed` for weight init.
- ONNX export is gated: `tools/export_onnx.py` fails if max |ONNX − Keras| exceeds `1e-4`; the current export reports `5.5e-07` and 100% prediction agreement.
- Timings vary with CPU; accuracy may drift by a few hundredths of a point between runs due to floating-point reduction order.

## Roadmap

- Distil the ensemble into a single smaller student model for faster browser inference.
- Add Grad-CAM overlays to the demo so users can see which pixels drive the prediction.
- Expand the benchmark with a small transfer-learning backbone and a calibration study (ECE / reliability curves).
- Ship a TFLite build for on-device mobile inference.

## Data source

Fashion-MNIST: Xiao, Rasul & Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017. Downloaded and cached via `tf.keras.datasets.fashion_mnist`.