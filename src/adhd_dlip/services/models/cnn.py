"""Build, train, and evaluate a CNN multiple-instance model."""

from pathlib import Path

import keras
from keras import layers

from adhd_dlip.services.experiments import RunResult, TuningResult
from adhd_dlip.services.models.config import CNNConfig
from adhd_dlip.services.models.mil import build_mil_classifier
from adhd_dlip.services.models.training import run_sequence_model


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
        dropout=config.dropout,
        learning_rate=config.learning_rate,
        name="cnn_mil",
    )


def train_cnn(
    input_dir: Path = Path("data/cleaned"), *, config: CNNConfig | None = None
) -> keras.Model:
    """Train with participant-separated validation and log test-set metrics."""
    model, _ = run_cnn(input_dir, config=config)
    return model


def run_cnn(
    input_dir: Path = Path("data/cleaned"),
    *,
    config: CNNConfig | None = None,
    tuning: TuningResult | None = None,
) -> tuple[keras.Model, RunResult]:
    """Train the CNN using manual or compatible saved parameters."""
    return run_sequence_model(
        input_dir,
        config=config or CNNConfig(),
        build_model=build_cnn,
        model_name="1D CNN",
        include_missingness_mask=True,
        tuning=tuning,
    )
