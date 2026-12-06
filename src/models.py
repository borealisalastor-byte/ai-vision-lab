"""CNN architecture definitions built with the Keras functional API."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

import config


def build_cnn(
    input_shape: tuple[int, int, int] = config.IMAGE_SHAPE,
    num_classes: int = config.NUM_CLASSES,
    augment: bool = True,
    dropout_rate: float = 0.5,
) -> keras.Model:
    """Build a compact VGG-style CNN for 28x28 grayscale images.

    Two convolutional blocks (Conv-BN-Conv-BN-Pool-Dropout) followed by a
    dense classifier head. Optional augmentation layers are active only during
    training, so the exported model can be used directly for inference.
    """
    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs

    if augment:
        x = keras.Sequential(
            [
                layers.RandomRotation(0.05, fill_mode="nearest"),
                layers.RandomZoom(0.08, fill_mode="nearest"),
                layers.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
            ],
            name="augmentation",
        )(x)

    # Block 1
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv1_1")(x)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.Activation("relu", name="relu1_1")(x)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv1_2")(x)
    x = layers.BatchNormalization(name="bn1_2")(x)
    x = layers.Activation("relu", name="relu1_2")(x)
    x = layers.MaxPooling2D(pool_size=2, name="pool1")(x)
    x = layers.Dropout(0.25, name="drop1")(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.Activation("relu", name="relu2_1")(x)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv2_2")(x)
    x = layers.BatchNormalization(name="bn2_2")(x)
    x = layers.Activation("relu", name="relu2_2")(x)
    x = layers.MaxPooling2D(pool_size=2, name="pool2")(x)
    x = layers.Dropout(0.3, name="drop2")(x)

    # Classifier head
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, use_bias=False, name="fc1")(x)
    x = layers.BatchNormalization(name="bn_fc1")(x)
    x = layers.Activation("relu", name="relu_fc1")(x)
    x = layers.Dropout(dropout_rate, name="drop_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="fashion_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    build_cnn().summary()