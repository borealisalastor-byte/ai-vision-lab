"""Evaluate the trained CNN and build every comparison artifact."""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras

import config
from src import data as data_mod
from src import visualize
from src.train import load_metrics, save_metrics


def _comparison_rows(metrics: dict) -> list[tuple[str, float, float, float]]:
    rows = []
    for entry in metrics.get("baselines", {}).values():
        rows.append(
            (
                entry["display_name"],
                entry.get("test_accuracy", float("nan")),
                entry.get("macro_f1", float("nan")),
                entry.get("train_time_sec", float("nan")),
            )
        )
    if "cnn" in metrics:
        entry = metrics["cnn"]
        rows.append(
            (
                entry.get("display_name", "CNN"),
                entry.get("test_accuracy", float("nan")),
                entry.get("macro_f1", float("nan")),
                entry.get("train_time_sec", float("nan")),
            )
        )
    return rows


def write_results_table(metrics: dict) -> None:
    """Persist a markdown table that can be embedded in the README."""
    lines = [
        "| Model | Test accuracy | Macro F1 | Train time (s) |",
        "| --- | --- | --- | --- |",
    ]
    for name, acc, f1, seconds in _comparison_rows(metrics):
        lines.append(f"| {name} | {acc:.4f} | {f1:.4f} | {seconds:.1f} |")
    path = config.METRIC_DIR / "results_table.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[table] {path}")


def evaluate(verbose: bool = True) -> dict:
    """Load the CNN, compute test metrics, save figures and return metrics."""
    config.ensure_dirs()
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"model not found: {config.MODEL_PATH}. Run src/train.py first.")

    datasets = data_mod.load_datasets()
    model = keras.models.load_model(str(config.MODEL_PATH))

    test_loss, test_accuracy = model.evaluate(datasets["x_test"], datasets["y_test"], verbose=0)
    probabilities = model.predict(datasets["x_test"], batch_size=256, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    y_test = datasets["y_test"]

    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report = classification_report(
        y_test, y_pred, target_names=config.CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    metrics = load_metrics()
    entry = metrics.setdefault("cnn", {})
    entry.update(
        {
            "display_name": entry.get("display_name", "CNN (Keras)"),
            "test_accuracy": round(float(test_accuracy), 4),
            "test_loss": round(float(test_loss), 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }
    )
    save_metrics(metrics)

    np.savez_compressed(
        config.CNN_PRED_PATH,
        y_test=y_test,
        y_pred=y_pred,
        y_prob=probabilities.astype("float32"),
    )

    visualize.plot_confusion_matrix(cm, config.FIG_DIR / "confusion_matrix.png", normalize=False)
    visualize.plot_confusion_matrix(
        cm, config.FIG_DIR / "confusion_matrix_normalized.png", normalize=True, title="Normalized confusion matrix"
    )
    visualize.plot_per_class_f1(report, config.FIG_DIR / "per_class_f1.png")
    visualize.plot_misclassified(
        datasets["x_test"], y_test, y_pred, config.FIG_DIR / "misclassified.png"
    )
    visualize.plot_model_comparison(metrics, config.FIG_DIR / "model_comparison.png")
    write_results_table(metrics)

    if verbose:
        print("\nModel comparison")
        print(f"{'model':<22}{'accuracy':>10}{'macro F1':>10}{'train(s)':>10}")
        for name, acc, f1, seconds in _comparison_rows(metrics):
            print(f"{name:<22}{acc:>10.4f}{f1:>10.4f}{seconds:>10.1f}")
        print(f"\nCNN accuracy={test_accuracy:.4f}  macro-F1={macro_f1:.4f}  loss={test_loss:.4f}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained CNN")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    evaluate(verbose=not args.quiet)


if __name__ == "__main__":
    main()