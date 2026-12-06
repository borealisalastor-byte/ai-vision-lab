"""Data loading, splitting and preprocessing utilities for Fashion-MNIST."""

from __future__ import annotations

import numpy as np
from tensorflow import keras

import config


def load_datasets(flat: bool = False) -> dict[str, np.ndarray]:
    """Load Fashion-MNIST and return normalized train/val/test splits.

    Args:
        flat: when True, images are flattened to (n, 784) for scikit-learn models.

    Returns:
        Dictionary with x_train, y_train, x_val, y_val, x_test, y_test.
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    if flat:
        x_train = x_train.reshape(len(x_train), -1)
        x_test = x_test.reshape(len(x_test), -1)
    else:
        x_train = x_train[..., np.newaxis]
        x_test = x_test[..., np.newaxis]

    (x_tr, y_tr), (x_val, y_val) = split_validation(x_train, y_train)
    return {
        "x_train": x_tr,
        "y_train": y_tr,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
    }


def split_validation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    ratio: float | None = None,
    seed: int | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Split the training set into train/validation subsets with a fixed seed."""
    ratio = config.VALIDATION_RATIO if ratio is None else ratio
    seed = config.SEED if seed is None else seed

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x_train))
    val_size = int(len(x_train) * ratio)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return (x_train[train_idx], y_train[train_idx]), (x_train[val_idx], y_train[val_idx])


def describe() -> None:
    """Print a compact dataset summary."""
    ds = load_datasets()
    print(f"train: {ds['x_train'].shape}  val: {ds['x_val'].shape}  test: {ds['x_test'].shape}")
    print(f"pixel range: [{ds['x_train'].min():.2f}, {ds['x_train'].max():.2f}]")
    counts = np.bincount(ds["y_train"], minlength=config.NUM_CLASSES)
    for name, count in zip(config.CLASS_NAMES, counts):
        print(f"  {name:<12} {count}")


if __name__ == "__main__":
    describe()