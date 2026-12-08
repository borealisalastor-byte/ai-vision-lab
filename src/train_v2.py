"""Train the Vestra v2 SE-attention CNN."""

from __future__ import annotations

import argparse
import json
import math
import time

from tensorflow import keras

import config
from src import data as data_mod
from src import visualize
from src.models_v2 import build_se_cnn
from src.train import load_metrics, save_metrics

V2_MODEL_PATH = config.MODEL_DIR / "cnn_v2_se.keras"
V2_HISTORY_PATH = config.METRIC_DIR / "cnn_v2_history.json"


def train_v2(epochs: int = 18, batch_size: int | None = None, verbose: int = 2) -> dict:
    config.ensure_dirs()
    batch_size = config.BATCH_SIZE if batch_size is None else batch_size

    keras.utils.set_random_seed(config.SEED)
    datasets = data_mod.load_datasets()
    steps = math.ceil(len(datasets["x_train"]) / batch_size)

    model = build_se_cnn(epochs=epochs, steps_per_epoch=steps)
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(V2_MODEL_PATH), monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.CSVLogger(str(config.METRIC_DIR / "training_v2_log.csv")),
    ]

    started = time.perf_counter()
    history = model.fit(
        datasets["x_train"],
        datasets["y_train"],
        validation_data=(datasets["x_val"], datasets["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    seconds = time.perf_counter() - started

    model.save(str(V2_MODEL_PATH))
    history_dict = {k: [float(v) for v in values] for k, values in history.history.items()}
    with open(V2_HISTORY_PATH, "w", encoding="utf-8") as fh:
        json.dump(history_dict, fh, ensure_ascii=False, indent=2)

    loss, accuracy = model.evaluate(datasets["x_test"], datasets["y_test"], verbose=0)

    metrics = load_metrics()
    metrics["cnn_v2"] = {
        "display_name": "SE-CNN v2",
        "params": int(model.count_params()),
        "epochs_run": len(history_dict["loss"]),
        "train_time_sec": round(seconds, 1),
        "best_val_accuracy": round(max(history_dict["val_accuracy"]), 4),
        "test_accuracy": round(float(accuracy), 4),
        "test_loss": round(float(loss), 4),
        "model_path": str(V2_MODEL_PATH.relative_to(config.PROJECT_ROOT)),
    }
    save_metrics(metrics)
    visualize.plot_training_curves(history_dict, config.FIG_DIR / "training_v2_curves.png")

    print(f"\nSE-CNN v2 trained in {seconds:.1f}s | test accuracy = {accuracy:.4f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Vestra v2 SE-attention CNN")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    train_v2(epochs=args.epochs, verbose=0 if args.quiet else 2)


if __name__ == "__main__":
    main()