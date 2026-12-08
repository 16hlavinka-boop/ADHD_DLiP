"""Build, train, and evaluate a baseline CNN on cleaned pupil data."""

from pathlib import Path

import keras
from keras import layers

from adhd_dlip.services.experiments import RunResult, TuningResult
from adhd_dlip.services.models.config import CNNConfig
from adhd_dlip.services.models.training import run_sequence_model


def build_cnn(config: CNNConfig) -> keras.Sequential:

    model = keras.Sequential()

    # Input layer
    model.add(keras.Input(shape=(config.input_length, config.input_channels)))

    # Convolutional blocks
    for filters, kernel_size in zip(config.filters, config.kernel_sizes, strict=True):
        model.add(
            layers.Conv1D(
                filters=filters,
                kernel_size=kernel_size,
                activation=config.activation,
                padding="same",
            )
        )

        model.add(layers.MaxPooling1D(pool_size=config.pool_size))

    # Summarize the feature maps
    model.add(layers.GlobalAveragePooling1D())

    # Reduce overfitting
    model.add(layers.Dropout(config.dropout))

    # Binary classification
    model.add(layers.Dense(1, activation="sigmoid"))

    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    return model


def train_cnn(
    input_dir: Path = Path("data/cleaned"), *, config: CNNConfig | None = None
) -> keras.Sequential:
    """Train with participant-separated validation and log test-set metrics."""
    model, _ = run_cnn(input_dir, config=config)
    return model


def run_cnn(
    input_dir: Path = Path("data/cleaned"),
    *,
    config: CNNConfig | None = None,
    tuning: TuningResult | None = None,
) -> tuple[keras.Sequential, RunResult]:
    """Train the CNN using manual or compatible saved parameters."""
    return run_sequence_model(
        input_dir,
        config=config or CNNConfig(),
        build_model=build_cnn,
        model_name="1D CNN",
        tuning=tuning,
    )
