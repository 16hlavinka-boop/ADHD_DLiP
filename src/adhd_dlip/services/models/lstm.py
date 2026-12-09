"""An LSTM classifier with configurable recurrent depth."""

from pathlib import Path

import keras
from keras import layers

from adhd_dlip.services.experiments import RunResult, TuningResult
from adhd_dlip.services.models.config import LSTMConfig
from adhd_dlip.services.models.training import run_sequence_model


def build_lstm(config: LSTMConfig) -> keras.Sequential:
    """Classify a trial from the final LSTM output."""
    if config.n_layers < 1:
        raise ValueError("LSTM layer count must be positive.")
    model = keras.Sequential(
        [keras.Input(shape=(config.input_length, config.input_channels))]
    )
    for index in range(config.n_layers):
        model.add(
            layers.LSTM(config.units, return_sequences=index < config.n_layers - 1)
        )
    model.add(layers.Dropout(config.dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def run_lstm(
    input_dir: Path = Path("data/cleaned"),
    *,
    config: LSTMConfig | None = None,
    tuning: TuningResult | None = None,
) -> tuple[keras.Sequential, RunResult]:
    """Train the LSTM using manual or compatible saved parameters."""
    return run_sequence_model(
        input_dir,
        config=config or LSTMConfig(),
        build_model=build_lstm,
        model_name="LSTM",
        tuning=tuning,
    )
