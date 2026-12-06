# Vestra: Apparel Classification Benchmarks

**English** | [简体中文](README.zh-CN.md)

A runnable deep-learning starter project on the **Fashion-MNIST** dataset that compares **logistic regression, linear SVM and random forest** against a **convolutional neural network (CNN)** on the same split with an identical evaluation protocol, producing reproducible training curves, confusion matrices, error analyses and inference examples.

Stack: Python · TensorFlow / Keras · scikit-learn · Matplotlib

---

## Highlights

- **End-to-end comparison**: three classical ML baselines and one from-scratch CNN, all trained on 54,000 images and validated/tested on 6,000 / 10,000 images.
- **One-command reproduction**: `python run_all.py` runs EDA, baseline training, CNN training, evaluation and plotting in sequence.
- **Engineering hygiene**: centralized config, fixed random seeds, training callbacks (best-checkpoint saving, early stopping, LR decay, CSV logging).
- **Complete artifacts**: trained model, metrics JSON, classification reports, confusion matrices, per-class F1, misclassified grids and comparison charts.
- **Interpretability beyond accuracy**: the analysis pinpoints which upper-body garment classes get confused with each other and why.

## Dataset and Task

Fashion-MNIST contains 10 classes of 28×28 grayscale clothing images:

| Label | Class | Label | Class |
| --- | --- | --- | --- |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

- Original split: 60,000 train / 10,000 test, perfectly balanced across classes.
- A 9:1 random validation split is carved out of the training set with a fixed seed, giving **54,000 / 6,000 / 10,000**.
- Pixels are normalized to `[0, 1]`; the CNN takes `(28, 28, 1)` inputs, while classical models consume flattened 784-dimensional vectors.

## Project Structure

```text
ai-vision-lab/
├── config.py              # paths, hyperparameters, class names, seed
├── run_all.py             # end-to-end pipeline
├── requirements.txt
├── src/
│   ├── data.py            # loading, train/val split, preprocessing
│   ├── eda.py             # sample grid and class distribution plots
│   ├── models.py          # CNN definition (Keras Functional API)
│   ├── baselines.py       # logistic regression / linear SVM / random forest
│   ├── train.py           # CNN training, callbacks, model and history export
│   ├── evaluate.py        # test metrics, comparison table and all figures
│   ├── predict.py         # inference on test samples or external images
│   └── visualize.py       # shared plotting style and figure helpers
├── data/                  # dataset cache (downloaded by Keras)
└── outputs/
    ├── figures/           # 9 result figures
    ├── metrics/           # metrics.json, history, prediction arrays, results table
    └── models/            # cnn_fashion_mnist.keras
```

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
python run_all.py
```

> **Windows note**: the TensorFlow wheel ships deeply nested header files. If the virtual environment path exceeds the 260-character limit you will hit `OSError: No such file or directory`. Creating the environment at a short path (e.g. `C:\tfenv`) avoids this; this project was trained and verified in `C:\tfenv`.

Run individual stages from the project root:

```bash
python -m src.eda                      # dataset overview figures
python -m src.baselines                # three classical models
python -m src.train --epochs 15        # CNN training
python -m src.evaluate                 # evaluation and comparison figures
python -m src.predict --index 7        # predict test sample #7
python -m src.predict --image foo.png  # predict an external 28x28 grayscale image
```

## Results

Evaluated on the 10,000-image test set with a shared protocol (accuracy / macro-F1):

| Model | Test accuracy | Macro F1 | Train time (CPU) |
| --- | --- | --- | --- |
| Logistic Regression (PCA-50) | 0.8228 | 0.8218 | 183.6 s |
| Linear SVM (PCA-50) | 0.8126 | 0.8081 | 27.2 s |
| Random Forest (200 trees) | 0.8762 | 0.8747 | 37.4 s |
| **CNN (871,978 params)** | **0.9194** | **0.9197** | 1,071.4 s |

- The CNN beats the strongest classical baseline (random forest) by **+4.32 accuracy points** and **+4.50 macro-F1**.
- Environment: Windows CPU (32 cores), TensorFlow 2.22, batch size 128, Adam at 1e-3, 15 epochs, early stopping with patience 4.
- `outputs/metrics/metrics.json` stores per-class precision / recall / F1 and the full confusion matrix; `results_table.md` is a ready-to-cite Markdown table.

![Model comparison](outputs/figures/model_comparison.png)

![Training curves](outputs/figures/training_curves.png)

## Error Analysis

![Confusion matrix](outputs/figures/confusion_matrix.png)

The confusion matrix reveals two typical error patterns:

1. **Upper-body garment confusion**: Shirt is misclassified as T-shirt/top, Pullover or Coat (Shirt has the lowest recall). At 28×28 these silhouettes are nearly identical; the discriminative cues are collars, buttons and garment length.
2. **Footwear boundary confusion**: a small number of Sneaker / Ankle boot / Sandal mixes, driven by overlapping outlines caused by shoe height and viewing angle.

![Per-class F1](outputs/figures/per_class_f1.png)

![Misclassified samples](outputs/figures/misclassified.png)

These errors suggest the bottleneck is not model capacity but **fine-grained detail lost at low resolution**; stronger augmentation, attention modules or transfer learning are natural next steps.

## Methodology

### Classical baselines

| Model | Pipeline | Design rationale |
| --- | --- | --- |
| Logistic Regression | StandardScaler → PCA(50) → multinomial LR | Linear decision-boundary baseline; PCA reduces dimensionality and collinearity |
| Linear SVM | StandardScaler → PCA(50) → LinearSVC(C=0.1) | Large-margin linear classifier, fast and interpretable |
| Random Forest | raw 784 pixels → 200 trees | Non-linear tree baseline without feature engineering |

### CNN architecture

```text
Input (28×28×1)
└─ Augmentation: RandomRotation(0.05) / RandomZoom(0.08) / RandomTranslation(0.05)
   ├─ Conv 3×3 ×32 → BN → ReLU → Conv 3×3 ×32 → BN → ReLU → MaxPool → Dropout 0.25
   ├─ Conv 3×3 ×64 → BN → ReLU → Conv 3×3 ×64 → BN → ReLU → MaxPool → Dropout 0.30
   ├─ Flatten → Dense 256 → BN → ReLU → Dropout 0.50
   └─ Dense 10 → Softmax
```

Training strategy:

- Loss `sparse_categorical_crossentropy`, Adam optimizer, initial learning rate `1e-3`.
- `ModelCheckpoint` saves the best weights by `val_accuracy`; `EarlyStopping` (patience 4) restores the best weights; `ReduceLROnPlateau` (patience 2, factor 0.5) decays the learning rate.
- Augmentation layers live inside the model, are disabled at inference time, and the exported `.keras` file can be used for prediction directly.

### Evaluation protocol

- Primary metrics: test accuracy and macro-F1 (classes are balanced, so macro and weighted scores are close).
- Supporting evidence: per-class classification report, raw and normalized confusion matrices, misclassified sample grids.
- All stochastic steps use `SEED=42` (NumPy splitting plus `keras.utils.set_random_seed`); CPU floating-point reduction order can still shift the last decimal places between runs.

## Roadmap

- Apply transfer learning (a small backbone pretrained on a larger dataset) or knowledge distillation to sharpen fine-grained garment discrimination.
- Add test-time augmentation, label smoothing and cosine LR decay.
- Design dedicated features (edges, collars) or loss weighting for the Shirt/T-shirt/Pullover/Coat confusion cluster.
- Export to TFLite / ONNX and pair with Grad-CAM for visual explanations and on-device deployment.

## Data Source

Vestra-MNIST: Xiao, Rasul & Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017. The dataset is downloaded and cached automatically via `tf.keras.datasets.fashion_mnist`.
