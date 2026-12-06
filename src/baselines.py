"""Classical machine-learning baselines for Fashion-MNIST."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config
from src import data as data_mod
from src.train import load_metrics, save_metrics


def build_model(name: str):
    """Return an unfitted scikit-learn estimator for the requested baseline."""
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=50, random_state=config.SEED)),
                ("clf", LogisticRegression(max_iter=3000, random_state=config.SEED)),
            ]
        )
    if name == "linear_svc":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=50, random_state=config.SEED)),
                ("clf", LinearSVC(C=0.1, max_iter=5000, random_state=config.SEED)),
            ]
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=config.SEED,
        )
    raise ValueError(f"unknown baseline: {name}")


BASELINES = {
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVM",
    "random_forest": "Random Forest",
}


def run_baselines(names: list[str] | None = None) -> dict:
    """Train each baseline, persist metrics/predictions and return all metrics."""
    config.ensure_dirs()
    names = names or list(BASELINES)
    datasets = data_mod.load_datasets(flat=True)
    x_train, y_train = datasets["x_train"], datasets["y_train"]
    x_test, y_test = datasets["x_test"], datasets["y_test"]

    metrics = load_metrics()
    metrics.setdefault("baselines", {})
    predictions: dict[str, np.ndarray] = {}

    for name in names:
        print(f"\n=== {BASELINES[name]} ===")
        model = build_model(name)

        started = time.perf_counter()
        model.fit(x_train, y_train)
        train_seconds = time.perf_counter() - started

        started = time.perf_counter()
        y_pred = model.predict(x_test)
        predict_seconds = time.perf_counter() - started

        accuracy = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
        report = classification_report(
            y_test, y_pred, target_names=config.CLASS_NAMES, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred)

        metrics["baselines"][name] = {
            "display_name": BASELINES[name],
            "model": type(model[-1] if isinstance(model, Pipeline) else model).__name__,
            "train_time_sec": round(train_seconds, 1),
            "predict_time_sec": round(predict_seconds, 2),
            "test_accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }
        predictions[f"y_pred_{name}"] = y_pred

        print(f"accuracy={accuracy:.4f}  macro-F1={macro_f1:.4f}  train={train_seconds:.1f}s")

    np.savez_compressed(config.BASELINE_PRED_PATH, y_test=y_test, **predictions)
    save_metrics(metrics)
    print(f"\n[metrics] saved to {config.METRICS_PATH}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classical ML baselines")
    parser.add_argument("--models", nargs="*", choices=list(BASELINES), default=list(BASELINES))
    args = parser.parse_args()
    run_baselines(args.models)


if __name__ == "__main__":
    main()