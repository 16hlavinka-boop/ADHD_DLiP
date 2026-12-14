"""An LSTM classifier with configurable recurrent depth."""

from pathlib import Path

import keras
from keras import layers

from adhd_dlip.services.experiments import RunResult, TuningResult
from adhd_dlip.services.models.config import LSTMConfig
from adhd_dlip.services.models.mil import build_mil_classifier
from adhd_dlip.services.models.training import run_sequence_model


def build_lstm(config: LSTMConfig) -> keras.Model:
    """Encode each trial and pool its participant's trial features."""
    if config.n_layers < 1:
        raise ValueError("LSTM layer count must be positive.")
    trial_input = keras.Input(shape=(config.input_length, config.input_channels))
    encoded_trial = trial_input
    for index in range(config.n_layers):
        encoded_trial = layers.LSTM(
            config.units, return_sequences=index < config.n_layers - 1
        )(encoded_trial)
    trial_encoder = keras.Model(trial_input, encoded_trial, name="lstm_trial_encoder")
    return build_mil_classifier(
        trial_encoder,
        input_length=config.input_length,
        input_channels=config.input_channels,
        pooling=config.pooling,
        dropout=config.dropout,
        learning_rate=config.learning_rate,
        name="lstm_mil",
    )


def run_lstm(
    input_dir: Path = Path("data/cleaned"),
    *,
    config: LSTMConfig | None = None,
    tuning: TuningResult | None = None,
) -> tuple[keras.Model, RunResult]:
    """Train the LSTM using manual or compatible saved parameters."""
    return run_sequence_model(
        input_dir,
        config=config or LSTMConfig(),
        build_model=build_lstm,
        model_name="LSTM",
        tuning=tuning,
    )
