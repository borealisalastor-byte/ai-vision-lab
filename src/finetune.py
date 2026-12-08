"""Fine-tune the trained CNN at a low learning rate (calibration-style boost)."""

from __future__ import annotations

import argparse
import json
import time

from tensorflow import keras

import config
from src import data as data_mod
from src.train import load_metrics, save_metrics

FT_MODEL_PATH = config.MODEL_DIR / "cnn_ft.keras"
FT_HISTORY_PATH = config.METRIC_DIR / "cnn_ft_history.json"


def fine_tune(epochs: int = 4, learning_rate: float = 2e-4, verbose: int = 2) -> dict:
    config.ensure_dirs()
    keras.utils.set_random_seed(config.SEED)
    ds = data_mod.load_datasets()

    model = keras.models.load_model(str(config.MODEL_PATH))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(FT_MODEL_PATH), monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=2, restore_best_weights=True, verbose=1
        ),
    ]

    started = time.perf_counter()
    history = model.fit(
        ds["x_train"],
        ds["y_train"],
        validation_data=(ds["x_val"], ds["y_val"]),
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=verbose,
    )
    seconds = time.perf_counter() - started

    model.save(str(FT_MODEL_PATH))
    history_dict = {k: [float(v) for v in values] for k, values in history.history.items()}
    with open(FT_HISTORY_PATH, "w", encoding="utf-8") as fh:
        json.dump(history_dict, fh, ensure_ascii=False, indent=2)

    loss, accuracy = model.evaluate(ds["x_test"], ds["y_test"], verbose=0)

    metrics = load_metrics()
    metrics["cnn_ft"] = {
        "display_name": "CNN fine-tuned",
        "params": int(model.count_params()),
        "epochs_run": len(history_dict["loss"]),
        "train_time_sec": round(seconds, 1),
        "best_val_accuracy": round(max(history_dict["val_accuracy"]), 4),
        "test_accuracy": round(float(accuracy), 4),
        "test_loss": round(float(loss), 4),
        "model_path": str(FT_MODEL_PATH.relative_to(config.PROJECT_ROOT)),
    }
    save_metrics(metrics)
    print(f"\nfine-tuned in {seconds:.1f}s | test accuracy = {accuracy:.4f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the trained CNN")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    fine_tune(epochs=args.epochs, learning_rate=args.lr, verbose=0 if args.quiet else 2)


if __name__ == "__main__":
    main()