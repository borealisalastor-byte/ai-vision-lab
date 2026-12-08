"""Vestra v2: Squeeze-Excitation CNN with a global-average-pooling head."""

from __future__ import annotations

import config
from tensorflow import keras
from tensorflow.keras import layers


def se_block(x, ratio: int = 8, name: str = "se"):
    """Squeeze-and-Excitation: channel-wise attention via global context."""
    channels = int(x.shape[-1])
    squeeze = max(channels // ratio, 8)
    scale = layers.GlobalAveragePooling2D(name=f"{name}_squeeze")(x)
    scale = layers.Dense(squeeze, activation="relu", name=f"{name}_fc1")(scale)
    scale = layers.Dense(channels, activation="sigmoid", name=f"{name}_fc2")(scale)
    scale = layers.Reshape((1, 1, channels), name=f"{name}_reshape")(scale)
    return layers.Multiply(name=f"{name}_scale")([x, scale])


def build_se_cnn(
    input_shape: tuple[int, int, int] = config.IMAGE_SHAPE,
    num_classes: int = config.NUM_CLASSES,
    augment: bool = True,
    dropout_rate: float = 0.4,
    label_smoothing: float = 0.05,
    learning_rate: float = 1e-3,
    steps_per_epoch: int = 422,
    epochs: int = 18,
) -> keras.Model:
    """Three convolutional blocks, each followed by SE attention."""
    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs

    if augment:
        x = keras.Sequential(
            [
                layers.RandomRotation(0.06, fill_mode="nearest"),
                layers.RandomZoom(0.10, fill_mode="nearest"),
                layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
                layers.RandomContrast(0.10),
            ],
            name="augmentation",
        )(x)

    for stage, filters in enumerate((32, 64, 128), start=1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{stage}_1")(x)
        x = layers.BatchNormalization(name=f"bn{stage}_1")(x)
        x = layers.Activation("relu", name=f"relu{stage}_1")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{stage}_2")(x)
        x = layers.BatchNormalization(name=f"bn{stage}_2")(x)
        x = layers.Activation("relu", name=f"relu{stage}_2")(x)
        x = se_block(x, name=f"se{stage}")
        x = layers.MaxPooling2D(pool_size=2, name=f"pool{stage}")(x)
        x = layers.Dropout(0.25 if stage < 3 else 0.35, name=f"drop{stage}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout_rate, name="drop_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="vestra_se_cnn")

    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=learning_rate,
        decay_steps=max(epochs * steps_per_epoch, 1),
        alpha=0.02,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=schedule),
        loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    build_se_cnn().summary()