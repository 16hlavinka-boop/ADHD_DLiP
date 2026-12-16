"""A small 2D CNN classifying one numeric participant heatmap at a time."""

import keras
from keras import layers

from adhd_dlip.services.modeling.keras.config import (
    ImageCNNConfig,
)


def build_image_cnn(config: ImageCNNConfig) -> keras.Model:
    if not 1 <= config.n_layers <= min(len(config.filters), len(config.kernel_sizes)):
        raise ValueError("CNN layers must fit the filter and kernel profiles.")
    if config.pool_size < 1 or config.pool_size**config.n_layers > min(
        config.input_height, config.input_length
    ):
        raise ValueError("CNN pooling must fit both image axes.")
    if config.input_channels != 2:
        raise ValueError("Image CNN requires pupil values and a missingness channel.")
    inputs = keras.Input(
        shape=(config.input_height, config.input_length, config.input_channels)
    )
    features = inputs
    for filters, kernel in zip(
        config.filters[: config.n_layers],
        config.kernel_sizes[: config.n_layers],
        strict=True,
    ):
        features = layers.Conv2D(
            filters, kernel, padding="same", activation=config.activation
        )(features)
        features = layers.MaxPooling2D(config.pool_size)(features)
    features = layers.GlobalAveragePooling2D()(features)
    features = layers.Dropout(config.dropout)(features)
    probability = layers.Dense(1, activation="sigmoid")(features)
    model = keras.Model(inputs, probability, name="image_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model
