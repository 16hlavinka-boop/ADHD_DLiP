"""Build a CNN participant-bag classifier."""

import keras
from keras import layers

from adhd_dlip.services.modeling.keras.config import CNNConfig
from adhd_dlip.services.modeling.keras.models.pooling import build_mil_classifier


def build_cnn(config: CNNConfig) -> keras.Model:
    if not 1 <= config.n_layers <= min(len(config.filters), len(config.kernel_sizes)):
        raise ValueError("CNN layer count must fit the filter and kernel profiles.")
    if config.pool_size < 1 or config.pool_size**config.n_layers > config.input_length:
        raise ValueError("CNN pooling must leave at least one sample.")
    trial_input = keras.Input(shape=(config.input_length, config.input_channels))
    encoded_trial = trial_input

    # Convolutional blocks
    for filters, kernel_size in zip(
        config.filters[: config.n_layers],
        config.kernel_sizes[: config.n_layers],
        strict=True,
    ):
        encoded_trial = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            activation=config.activation,
            padding="same",
        )(encoded_trial)
        encoded_trial = layers.MaxPooling1D(pool_size=config.pool_size)(encoded_trial)

    trial_encoder = keras.Model(
        trial_input,
        layers.GlobalAveragePooling1D()(encoded_trial),
        name="cnn_trial_encoder",
    )
    return build_mil_classifier(
        trial_encoder,
        input_length=config.input_length,
        input_channels=config.input_channels,
        pooling=config.pooling,
        dropout=config.dropout,
        learning_rate=config.learning_rate,
        name="cnn_mil",
    )
