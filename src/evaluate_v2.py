"""Evaluate the v2 and fine-tuned CNNs, then build a validation-tuned ensemble."""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras

import config
from src import data as data_mod
from src import visualize
from src.tta import tta_predict
from src.train import load_metrics, save_metrics

MEMBERS = {
    "cnn_ft": config.MODEL_DIR / "cnn_ft.keras",
    "cnn_v2": config.MODEL_DIR / "cnn_v2_se.keras",
}
ENSEMBLE_PRED_PATH = config.METRIC_DIR / "ensemble_predictions.npz"


def search_weight(val_probs: np.ndarray, y_val: np.ndarray) -> tuple[float, list[tuple[float, float]]]:
    """Search the first member's mixing weight on the validation split only."""
    sweep = []
    best_w, best_acc = 0.5, -1.0
    for w in np.arange(0.0, 1.001, 0.05):
        probs = w * val_probs[0] + (1 - w) * val_probs[1]
        acc = accuracy_score(y_val, probs.argmax(axis=1))
        sweep.append((round(float(w), 2), round(float(acc), 4)))
        if acc > best_acc:
            best_w, best_acc = float(w), float(acc)
    return best_w, sweep


def _describe(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "classification_report": classification_report(
            y_true, y_pred, target_names=config.CLASS_NAMES, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def evaluate_ensemble(verbose: bool = True) -> dict:
    config.ensure_dirs()
    for path in MEMBERS.values():
        if not path.exists():
            raise FileNotFoundError(f"missing model: {path}")

    datasets = data_mod.load_datasets()
    models = [keras.models.load_model(str(path)) for path in MEMBERS.values()]

    val_probs = np.stack([tta_predict(model, datasets["x_val"]) for model in models])
    weight, sweep = search_weight(val_probs, datasets["y_val"])

    test_probs = np.stack([tta_predict(model, datasets["x_test"]) for model in models])
    ensemble_probs = weight * test_probs[0] + (1 - weight) * test_probs[1]
    y_test = datasets["y_test"]
    y_pred = ensemble_probs.argmax(axis=1)

    metrics = load_metrics()
    for index, key in enumerate(MEMBERS):
        member_pred = test_probs[index].argmax(axis=1)
        entry = metrics.setdefault(key, {})
        entry.update(_describe(y_test, member_pred))
        entry.setdefault("display_name", key)
        entry["tta"] = True

    metrics["ensemble"] = {
        "display_name": "Ensemble ft+v2 (TTA)",
        "members": list(MEMBERS),
        "first_member_weight": weight,
        "tta": True,
        **_describe(y_test, y_pred),
        "validation_sweep": sweep,
    }
    save_metrics(metrics)

    np.savez_compressed(
        ENSEMBLE_PRED_PATH, y_test=y_test, y_pred=y_pred, y_prob=ensemble_probs.astype("float32")
    )

    visualize.plot_confusion_matrix(
        confusion_matrix(y_test, y_pred),
        config.FIG_DIR / "confusion_matrix_ensemble.png",
        title="Ensemble confusion matrix",
    )
    visualize.plot_per_class_f1(
        metrics["ensemble"]["classification_report"], config.FIG_DIR / "per_class_f1_ensemble.png"
    )
    visualize.plot_model_comparison(metrics, config.FIG_DIR / "model_comparison.png")
    visualize.plot_weight_sweep(sweep, weight, config.FIG_DIR / "ensemble_weight_sweep.png")

    if verbose:
        print(f"\nensemble weight on {MEMBERS and list(MEMBERS)[0]} = {weight:.2f}")
        print(
            f"ensemble test accuracy = {metrics['ensemble']['test_accuracy']:.4f}"
            f" | macro F1 = {metrics['ensemble']['macro_f1']:.4f}"
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the fine-tuned and SE CNNs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    evaluate_ensemble(verbose=not args.quiet)


if __name__ == "__main__":
    main()