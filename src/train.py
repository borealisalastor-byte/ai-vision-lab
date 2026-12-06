"""Train the Keras CNN on Fashion-MNIST and persist model, history and metrics."""

from __future__ import annotations

import argparse
import json
import time

from tensorflow import keras

import config
from src import data as data_mod
from src import visualize
from src.models import build_cnn


def load_metrics() -> dict:
    if config.METRICS_PATH.exists():
        with open(config.METRICS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {"dataset": "Fashion-MNIST", "num_classes": config.NUM_CLASSES}


def save_metrics(metrics: dict) -> None:
    config.METRIC_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)


def build_callbacks() -> list[keras.callbacks.Callback]:
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(config.METRIC_DIR / "training_log.csv")),
    ]


def train(epochs: int | None = None, batch_size: int | None = None, verbose: int = 2) -> dict:
    """Train the CNN, save artifacts and return the updated metrics dictionary."""
    config.ensure_dirs()
    epochs = config.EPOCHS if epochs is None else epochs
    batch_size = config.BATCH_SIZE if batch_size is None else batch_size

    keras.utils.set_random_seed(config.SEED)
    datasets = data_mod.load_datasets()

    model = build_cnn()
    model.summary()

    started = time.perf_counter()
    history = model.fit(
        datasets["x_train"],
        datasets["y_train"],
        validation_data=(datasets["x_val"], datasets["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=build_callbacks(),
        verbose=verbose,
    )
    train_seconds = time.perf_counter() - started

    model.save(str(config.MODEL_PATH))
    history_dict = {key: [float(v) for v in values] for key, values in history.history.items()}
    with open(config.HISTORY_PATH, "w", encoding="utf-8") as fh:
        json.dump(history_dict, fh, ensure_ascii=False, indent=2)

    test_loss, test_accuracy = model.evaluate(datasets["x_test"], datasets["y_test"], verbose=0)

    metrics = load_metrics()
    metrics["cnn"] = {
        "display_name": "CNN (Keras)",
        "params": int(model.count_params()),
        "epochs_run": len(history_dict["loss"]),
        "train_time_sec": round(train_seconds, 1),
        "best_val_accuracy": round(max(history_dict["val_accuracy"]), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "test_loss": round(float(test_loss), 4),
        "model_path": str(config.MODEL_PATH.relative_to(config.PROJECT_ROOT)),
    }
    save_metrics(metrics)
    visualize.plot_training_curves(history_dict, config.FIG_DIR / "training_curves.png")

    print(f"\nCNN trained in {train_seconds:.1f}s | test accuracy = {test_accuracy:.4f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Fashion-MNIST CNN")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--quiet", action="store_true", help="disable per-epoch progress output")
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, verbose=0 if args.quiet else 2)


if __name__ == "__main__":
    main()