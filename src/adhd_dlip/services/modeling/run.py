"""Library entry points shared by notebooks and dashboard adapters."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TRIALS,
)
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    CNNSearchSpace,
    LSTMConfig,
    LSTMSearchSpace,
)
from adhd_dlip.services.modeling.sklearn.config import BaselineGrid

if TYPE_CHECKING:
    import keras

    from adhd_dlip.services.experiments.records import (
        NestedCVRunResult,
        RunResult,
        TuningResult,
    )

# Keras seeds and session state are shared across dashboard sessions.
_training_lock = Lock()


def _build_model(config: CNNConfig | LSTMConfig) -> keras.Model:
    if isinstance(config, CNNConfig):
        from adhd_dlip.services.modeling.keras.models.cnn import build_cnn

        return build_cnn(config)
    from adhd_dlip.services.modeling.keras.models.lstm import build_lstm

    return build_lstm(config)


def run_experiment(
    input_dir: Path,
    *,
    config: CNNConfig | LSTMConfig,
    tuning: TuningResult | None = None,
) -> RunResult:
    """Fit a sequence model and return its held-out participant evaluation."""
    from adhd_dlip.services.modeling.keras.fit import run_sequence_model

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
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    n_trials: int = DEFAULT_TRIALS,
    search_space: CNNSearchSpace | LSTMSearchSpace | None = None,
) -> NestedCVRunResult:
    """Tune and evaluate a sequence model with nested participant folds."""
    from adhd_dlip.services.modeling.keras.validate import run_nested_sequence_cv

    with _training_lock:
        return run_nested_sequence_cv(
            input_dir,
            config=config,
            build_model=_build_model,
            model_name="1D CNN" if isinstance(config, CNNConfig) else "LSTM",
            outer_folds=outer_folds,
            inner_folds=inner_folds,
            n_trials=n_trials,
            search_space=search_space,
        )


def tune_experiment(
    input_dir: Path,
    *,
    config: CNNConfig | LSTMConfig,
    n_trials: int = DEFAULT_TRIALS,
    search_space: CNNSearchSpace | LSTMSearchSpace | None = None,
) -> TuningResult:
    """Select reusable parameters on validation participants without testing."""
    from adhd_dlip.services.modeling.keras.tune import tune_sequence_model

    with _training_lock:
        return tune_sequence_model(
            input_dir,
            config=config,
            build_model=_build_model,
            model_name="1D CNN" if isinstance(config, CNNConfig) else "LSTM",
            n_trials=n_trials,
            search_space=search_space,
        )


def run_baseline_experiment(
    input_dir: Path,
    *,
    classifiers: tuple[str, ...] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, RunResult]:
    """Fit selected classical models and return records ready to save or compare."""
    from adhd_dlip.services.data.provenance import feature_dataset_fingerprint
    from adhd_dlip.services.experiments.compatibility import package_versions
    from adhd_dlip.services.experiments.records import RunResult
    from adhd_dlip.services.modeling.sklearn.fit import run_baseline_models

    fingerprint = feature_dataset_fingerprint(input_dir)
    results = run_baseline_models(
        input_dir, classifiers=classifiers, random_state=random_state
    )
    if feature_dataset_fingerprint(input_dir) != fingerprint:
        raise ValueError("Dataset files changed during training; run again.")
    versions = package_versions()
    return {
        classifier: RunResult(
            model=result.model,
            dataset_id=fingerprint,
            dataset_path=str(input_dir.resolve()),
            source_id=result.source_id,
            parameters={
                "classifier": classifier,
                "random_state": random_state,
                "feature_aggregation": "mean_of_trial_features",
            },
            split=result.split,
            metrics=result.metrics,
            confusion=result.confusion,
            history={},
            y_true=result.y_true,
            y_prob=result.y_prob,
            versions=versions,
            evaluation_unit="participant",
            aggregation_method="mean_pooling",
            evaluation_ids=result.evaluation_ids,
        )
        for classifier, result in results.items()
    }


def run_nested_baseline_experiment(
    input_dir: Path,
    *,
    classifiers: tuple[str, ...] | None = None,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    parameter_grids: dict[str, BaselineGrid] | None = None,
) -> dict[str, NestedCVRunResult]:
    """Tune and evaluate classical models on nested participant folds."""
    from adhd_dlip.services.modeling.sklearn.validate import run_nested_baseline_models

    return run_nested_baseline_models(
        input_dir,
        classifiers=classifiers,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        random_state=random_state,
        parameter_grids=parameter_grids,
    )
