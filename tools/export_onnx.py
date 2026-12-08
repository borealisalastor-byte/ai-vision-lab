# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export the trained CNN to ONNX for in-browser inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf2onnx
from tensorflow import keras

import config
from src import data as data_mod
from src.models import build_cnn

INFERENCE_MODEL_PATH = config.MODEL_DIR / "cnn_inference.keras"
ONNX_PATH = config.PROJECT_ROOT / "docs" / "assets" / "vestra.onnx"


def build_inference_model(weights_path: Path) -> keras.Model:
    """Rebuild the CNN without augmentation layers and copy the trained weights."""
    trained = keras.models.load_model(str(weights_path))
    inference = build_cnn(augment=False)

    copied = 0
    for layer in inference.layers:
        source = trained.get_layer(layer.name)
        weights = source.get_weights()
        if weights:
            layer.set_weights(weights)
            copied += 1
    print(f"copied weights for {copied} layers")
    return inference


def verify(onnx_path: Path, keras_model: keras.Model, samples: int = 200) -> float:
    """Compare ONNX and Keras predictions, return the max absolute difference."""
    import onnxruntime as ort

    ds = data_mod.load_datasets()
    x = ds["x_test"][:samples].astype("float32")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_prob = session.run(None, {input_name: x})[0]
    keras_prob = keras_model.predict(x, verbose=0)

    diff = float(np.max(np.abs(onnx_prob - keras_prob)))
    onnx_pred = onnx_prob.argmax(axis=1)
    keras_pred = keras_prob.argmax(axis=1)
    agree = float((onnx_pred == keras_pred).mean())
    print(f"max |onnx - keras| = {diff:.2e} | prediction agreement = {agree:.4f}")
    return diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained CNN to ONNX")
    parser.add_argument("--weights", type=Path, default=config.MODEL_DIR / "cnn_ft.keras")
    parser.add_argument("--output", type=Path, default=ONNX_PATH)
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    model = build_inference_model(args.weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    spec = (tf.TensorSpec((None, 28, 28, 1), tf.float32, name="image"),)
    tf2onnx.convert.from_keras(
        model,
        input_signature=spec,
        opset=args.opset,
        output_path=str(args.output),
    )
    size_mb = args.output.stat().st_size / 1e6
    print(f"[onnx] {args.output} ({size_mb:.2f} MB)")

    diff = verify(args.output, model)
    if diff > 1e-4:
        raise SystemExit("ONNX output diverges from Keras, export rejected")


if __name__ == "__main__":
    main()