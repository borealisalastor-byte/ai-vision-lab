"""Plotting helpers shared by training, evaluation and prediction scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import config

COLORS = {
    "primary": "#2F6BFF",
    "accent": "#F2994A",
    "muted": "#9AA5B1",
    "dark": "#1F2933",
    "grid": "#E4E7EB",
    "green": "#27AE60",
    "red": "#EB5757",
}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["dark"],
        "axes.titlecolor": COLORS["dark"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": COLORS["dark"],
        "ytick.color": COLORS["dark"],
        "font.size": 9,
        "legend.frameon": False,
    }
)


def _finish(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[figure] {path}")


def plot_class_distribution(y_train: np.ndarray, y_test: np.ndarray, path: str | Path) -> None:
    """Grouped horizontal bars showing per-class sample counts."""
    train_counts = np.bincount(y_train, minlength=config.NUM_CLASSES)
    test_counts = np.bincount(y_test, minlength=config.NUM_CLASSES)
    y_pos = np.arange(config.NUM_CLASSES)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(y_pos - 0.2, train_counts, height=0.4, color=COLORS["primary"], label="train")
    ax.barh(y_pos + 0.2, test_counts, height=0.4, color=COLORS["accent"], label="test")
    ax.set_yticks(y_pos, config.CLASS_NAMES)
    ax.invert_yaxis()
    ax.set_xlabel("samples")
    ax.set_title("Class distribution (balanced: 6000 train / 1000 test per class)")
    ax.legend(loc="lower right")
    for i, count in enumerate(train_counts):
        ax.text(count + 60, i - 0.2, f"{count}", va="center", fontsize=8, color=COLORS["dark"])
    _finish(fig, path)


def plot_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    path: str | Path,
    n: int = 10,
    title: str = "Fashion-MNIST samples",
) -> None:
    """Show one sample per class in a single row."""
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.2))
    for cls, ax in enumerate(axes.ravel()):
        idx = np.where(labels == cls)[0][0]
        ax.imshow(images[idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"{cls}: {config.CLASS_NAMES[cls]}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    _finish(fig, path)


def plot_training_curves(history: dict, path: str | Path) -> None:
    """Accuracy and loss curves for train vs validation."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    axes[0].plot(epochs, history["accuracy"], color=COLORS["primary"], marker="o", ms=3, label="train")
    axes[0].plot(epochs, history["val_accuracy"], color=COLORS["accent"], marker="o", ms=3, label="validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["loss"], color=COLORS["primary"], marker="o", ms=3, label="train")
    axes[1].plot(epochs, history["val_loss"], color=COLORS["accent"], marker="o", ms=3, label="validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    fig.suptitle("CNN training dynamics", fontsize=12, fontweight="bold")
    _finish(fig, path)


def plot_confusion_matrix(
    cm: np.ndarray,
    path: str | Path,
    normalize: bool = False,
    title: str = "Confusion matrix",
) -> None:
    """Heatmap of the confusion matrix, optionally row-normalized."""
    matrix = cm.astype("float32")
    if normalize:
        matrix = matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1, None)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(config.NUM_CLASSES), config.CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(config.NUM_CLASSES), config.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    ax.grid(False)

    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            value = matrix[i, j]
            text = f"{value:.2f}" if normalize else f"{int(value)}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > threshold else COLORS["dark"],
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    _finish(fig, path)


def plot_per_class_f1(report: dict, path: str | Path) -> None:
    """Horizontal bars of per-class F1 score, sorted ascending."""
    names = [name for name in config.CLASS_NAMES if name in report]
    scores = [report[name]["f1-score"] for name in names]
    order = np.argsort(scores)
    names = [names[i] for i in order]
    scores = [scores[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars = ax.barh(names, scores, color=COLORS["primary"], height=0.6)
    for bar, score in zip(bars, scores):
        ax.text(score + 0.005, bar.get_y() + bar.get_height() / 2, f"{score:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("F1 score")
    ax.set_title("CNN per-class F1 score (test set)")
    _finish(fig, path)


def plot_model_comparison(metrics: dict, path: str | Path) -> None:
    """Grouped bars comparing accuracy and macro F1 of all models."""
    entries = dict(metrics.get("baselines", {}))
    palette = {"cnn": "#5B8DEF", "cnn_v2": COLORS["accent"], "ensemble": COLORS["green"]}
    for key in ("cnn", "cnn_v2", "ensemble"):
        if key in metrics:
            entries[key] = metrics[key]
    if not entries:
        return

    labels = [entry.get("display_name", key) for key, entry in entries.items()]
    accuracy = [entry.get("test_accuracy", np.nan) for entry in entries.values()]
    macro_f1 = [entry.get("macro_f1", np.nan) for entry in entries.values()]
    colors = [palette.get(key, COLORS["muted"]) for key in entries]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.bar(x - 0.2, accuracy, width=0.4, color=colors, label="accuracy")
    ax.bar(x + 0.2, macro_f1, width=0.4, color=colors, alpha=0.5, label="macro F1")
    for i, (acc, f1) in enumerate(zip(accuracy, macro_f1)):
        ax.text(i - 0.2, acc + 0.01, f"{acc:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, f1 + 0.01, f"{f1:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, rotation=12)
    ax.set_ylim(max(0.5, min(accuracy + macro_f1) - 0.05), 1.02)
    ax.set_ylabel("score")
    ax.set_title("Classical baselines vs CNN variants (test set)")
    ax.legend(loc="lower right")
    _finish(fig, path)


def plot_weight_sweep(sweep: list[tuple[float, float]], chosen_weight: float, path: str | Path) -> None:
    """Validation accuracy as a function of the ensemble mixing weight."""
    weights = [item[0] for item in sweep]
    scores = [item[1] for item in sweep]

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.plot(weights, scores, color=COLORS["primary"], marker="o", ms=4)
    ax.axvline(
        chosen_weight,
        color=COLORS["accent"],
        linestyle="--",
        label=f"chosen weight = {chosen_weight:.2f}",
    )
    ax.set_xlabel("weight on CNN v1 (remainder goes to v2)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Ensemble weight search on the validation split")
    ax.legend(loc="lower center")
    _finish(fig, path)


def plot_misclassified(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: str | Path,
    n: int = 16,
) -> None:
    """Grid of incorrect predictions with true and predicted labels."""
    wrong = np.where(y_true != y_pred)[0][:n]
    if len(wrong) == 0:
        return

    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(9, 2.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, wrong):
        ax.imshow(images[idx].reshape(28, 28), cmap="gray")
        ax.set_title(
            f"true: {config.CLASS_NAMES[y_true[idx]]}\npred: {config.CLASS_NAMES[y_pred[idx]]}",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle("Misclassified test samples", fontsize=12, fontweight="bold")
    _finish(fig, path)


def plot_prediction_card(
    image: np.ndarray,
    probabilities: np.ndarray,
    path: str | Path,
    true_label: int | None = None,
    top_k: int = 3,
) -> int:
    """Render a single prediction: image on the left, top-k probabilities on the right."""
    pred = int(np.argmax(probabilities))
    order = np.argsort(probabilities)[::-1][:top_k]

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax_img.imshow(image.reshape(28, 28), cmap="gray")
    ax_img.axis("off")
    ax_img.set_title("input image", fontsize=10)

    names = [config.CLASS_NAMES[i] for i in order][::-1]
    scores = [probabilities[i] for i in order][::-1]
    colors = [COLORS["primary"]] * len(scores)
    colors[-1] = COLORS["green"]
    ax_bar.barh(names, scores, color=colors, height=0.6)
    for i, score in enumerate(scores):
        ax_bar.text(score + 0.01, i, f"{score:.2%}", va="center", fontsize=8)
    ax_bar.set_xlim(0, 1.05)
    ax_bar.set_xlabel("probability")
    title = f"prediction: {config.CLASS_NAMES[pred]} ({probabilities[pred]:.2%})"
    if true_label is not None:
        title += f"  |  true: {config.CLASS_NAMES[true_label]}"
    ax_bar.set_title(title, fontsize=10)
    _finish(fig, path)
    return pred