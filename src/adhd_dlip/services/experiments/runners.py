"""Library entry points shared by notebooks and dashboard adapters."""

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from adhd_dlip.models.config import CNNConfig, LSTMConfig
from adhd_dlip.services.experiments.records import (
    NestedCVRunResult,
    RunResult,
    TuningResult,
)

if TYPE_CHECKING:
    import keras

# Keras seeds and session state are shared across dashboard sessions.
_training_lock = Lock()


def _build_model(config: CNNConfig | LSTMConfig) -> "keras.Model":
    if isinstance(config, CNNConfig):
        from adhd_dlip.models.cnn import build_cnn

        return build_cnn(config)
    from adhd_dlip.models.lstm import build_lstm

    return build_lstm(config)


def run_experiment(
    input_dir: Path,
    *,
    config: CNNConfig | LSTMConfig,
    tuning: TuningResult | None = None,
) -> RunResult:
    """Fit a sequence model and return its held-out participant evaluation."""
    from adhd_dlip.services.training.sequence import run_sequence_model

    with _training_lock:
        _, result = run_sequence_model(
            input_dir,
            config=config,
            build_model=_build_model,
            model_name="1D CNN" if isinstance(config, CNNConfig) else "LSTM",
            tuning=tuning,
        )
    return result


def run_nested_experiment(
    input_dir: Path,
    *,
    config: CNNConfig | LSTMConfig,
    outer_folds: int = 5,
    inner_folds: int = 3,
    n_trials: int = 10,
) -> NestedCVRunResult:
    """Tune and evaluate a sequence model with nested participant folds."""
    from adhd_dlip.services.training.validation import run_nested_sequence_cv

    with _training_lock:
        return run_nested_sequence_cv(
            input_dir,
            config=config,
            build_model=_build_model,
            model_name="1D CNN" if isinstance(config, CNNConfig) else "LSTM",
            outer_folds=outer_folds,
            inner_folds=inner_folds,
            n_trials=n_trials,
        )


def tune_experiment(
    input_dir: Path,
    *,
    config: CNNConfig | LSTMConfig,
    n_trials: int = 10,
) -> TuningResult:
    """Select reusable parameters on validation participants without testing."""
    from adhd_dlip.services.training.tuning import tune_sequence_model

    with _training_lock:
        return tune_sequence_model(
            input_dir,
            config=config,
            build_model=_build_model,
            model_name="1D CNN" if isinstance(config, CNNConfig) else "LSTM",
            n_trials=n_trials,
        )
