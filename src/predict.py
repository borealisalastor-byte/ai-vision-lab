"""Run inference with the trained CNN on test samples or custom images."""

from __future__ import annotations

import argparse

import numpy as np
from tensorflow import keras

import config
from src import data as data_mod
from src import visualize


def load_model() -> keras.Model:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"model not found: {config.MODEL_PATH}. Run src/train.py first.")
    return keras.models.load_model(str(config.MODEL_PATH))


def predict_index(index: int = 0, top_k: int = 3) -> int:
    """Predict a single image from the Fashion-MNIST test split."""
    datasets = data_mod.load_datasets()
    image = datasets["x_test"][index]
    true_label = int(datasets["y_test"][index])

    model = load_model()
    probabilities = model.predict(image[np.newaxis, ...], verbose=0)[0]
    pred = visualize.plot_prediction_card(
        image,
        probabilities,
        config.FIG_DIR / "prediction_sample.png",
        true_label=true_label,
        top_k=top_k,
    )

    order = np.argsort(probabilities)[::-1][:top_k]
    print(f"\nSample #{index}")
    for rank, cls in enumerate(order, start=1):
        print(f"  {rank}. {config.CLASS_NAMES[cls]:<12} {probabilities[cls]:.2%}")
    print(f"  prediction: {config.CLASS_NAMES[pred]}  |  true: {config.CLASS_NAMES[true_label]}")
    return pred


def predict_image(path: str, top_k: int = 3) -> int:
    """Predict an external 28x28 grayscale image (PNG/JPG)."""
    image = keras.utils.load_img(path, color_mode="grayscale", target_size=(28, 28))
    array = np.asarray(image, dtype="float32") / 255.0

    model = load_model()
    probabilities = model.predict(array[np.newaxis, ..., np.newaxis], verbose=0)[0]
    pred = visualize.plot_prediction_card(
        array,
        probabilities,
        config.FIG_DIR / "prediction_external.png",
        true_label=None,
        top_k=top_k,
    )
    print(f"\n{pred}: {config.CLASS_NAMES[pred]} ({probabilities[pred]:.2%})")
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a Fashion-MNIST image")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--index", type=int, default=0, help="test-set index")
    group.add_argument("--image", type=str, help="path to a 28x28 grayscale image")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.image:
        predict_image(args.image, top_k=args.top_k)
    else:
        predict_index(args.index, top_k=args.top_k)


if __name__ == "__main__":
    main()