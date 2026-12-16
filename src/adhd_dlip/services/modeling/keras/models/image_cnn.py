"""Encode each trial separately, then pool symmetrically across valid rows."""

import keras
from keras import layers

from adhd_dlip.services.modeling.keras.config import (
    ImageCNNConfig,
)


def build_image_cnn(config: ImageCNNConfig) -> keras.Model:
    if not 1 <= config.n_layers <= min(len(config.filters), len(config.kernel_sizes)):
        raise ValueError("CNN layers must fit the filter and kernel profiles.")
    if config.pool_size < 1 or config.pool_size**config.n_layers > config.input_length:
        raise ValueError("CNN pooling must fit the sample axis.")
    if config.input_channels != 2:
        raise ValueError("Image CNN requires pupil values and a missingness channel.")
    inputs = keras.Input(
        shape=(config.input_height, config.input_length, config.input_channels),
        name="heatmap",
    )
    trial_mask = keras.Input(
        shape=(config.input_height,), dtype="bool", name="trial_mask"
    )
    valid = keras.ops.cast(
        trial_mask[:, :, None, None], "float32"
    ) * keras.ops.ones_like(inputs[..., :1])
    features = keras.ops.where(valid > 0, inputs, 0)
    for filters, kernel in zip(
        config.filters[: config.n_layers],
        config.kernel_sizes[: config.n_layers],
        strict=True,
    ):
        features = layers.Conv2D(
            filters, (1, kernel), padding="same", activation=config.activation
        )(features)
        # Zero invalid activations before the next convolution; keep them out
        # of max pooling even when real activations are negative.
        features = keras.ops.where(valid > 0, features, float("-inf"))
        padding = (
            (0, 0),
            (0, 0),
            (0, -int(features.shape[2]) % config.pool_size),
            (0, 0),
        )
        # Pad only the sample axis; independent trials never share a window.
        features = keras.ops.pad(features, padding, constant_values=float("-inf"))
        valid = keras.ops.pad(valid, padding, constant_values=0)
        pool = layers.MaxPooling2D((1, config.pool_size))
        features, valid = pool(features), pool(valid)
        features = keras.ops.where(valid > 0, features, 0)
    features = keras.ops.sum(features, axis=(1, 2)) / keras.ops.maximum(
        keras.ops.sum(valid, axis=(1, 2)), 1
    )
    features = layers.Dropout(config.dropout)(features)
    probability = layers.Dense(1, activation="sigmoid")(features)
    model = keras.Model((inputs, trial_mask), probability, name="image_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model
