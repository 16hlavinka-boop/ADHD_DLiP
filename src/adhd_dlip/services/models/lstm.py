"""A single-layer LSTM baseline for cleaned pupil sequences."""

from pathlib import Path

import keras
from keras import layers

from adhd_dlip.services.experiments import RunResult
from adhd_dlip.services.models.config import LSTMConfig
from adhd_dlip.services.models.training import run_sequence_model


def build_lstm(config: LSTMConfig) -> keras.Sequential:
    """Classify a trial from the final LSTM output."""
    model = keras.Sequential(
        [
            keras.Input(shape=(config.input_length, config.input_channels)),
            layers.LSTM(config.units),
            layers.Dropout(config.dropout),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def run_lstm(
    input_dir: Path = Path("data/cleaned"), *, config: LSTMConfig | None = None
) -> tuple[keras.Sequential, RunResult]:
    """Train the LSTM with the same evaluation protocol as the CNN."""
    return run_sequence_model(
        input_dir,
        config=config or LSTMConfig(),
        build_model=build_lstm,
        model_name="LSTM",
    )
