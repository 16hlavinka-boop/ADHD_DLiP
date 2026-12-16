"""Library entry points shared by notebooks and dashboard adapters."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_REFITS,
    DEFAULT_TRIALS,
    DEFAULT_WORKERS,
)
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    ImageCNNConfig,
    KerasConfig,
    SearchSpace,
    model_name,
)
from adhd_dlip.services.modeling.progress import ProgressCallback
from adhd_dlip.services.modeling.sklearn.config import BaselineGrid
from adhd_dlip.services.modeling.timee.config import TimEEConfig

if TYPE_CHECKING:
    import keras

    from adhd_dlip.services.experiments.records import NestedCVRunResult

# Keras seeds and session state are shared across dashboard sessions.
_training_lock = Lock()


def _build_model(config: KerasConfig) -> keras.Model:
    if isinstance(config, ImageCNNConfig):
        from adhd_dlip.services.modeling.keras.models.image_cnn import build_image_cnn

        return build_image_cnn(config)
    if isinstance(config, CNNConfig):
        from adhd_dlip.services.modeling.keras.models.cnn import build_cnn

        return build_cnn(config)
    from adhd_dlip.services.modeling.keras.models.lstm import build_lstm

    return build_lstm(config)


def run_nested_experiment(
    input_dir: Path,
    *,
    config: KerasConfig,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    n_trials: int = DEFAULT_TRIALS,
    refits: int = DEFAULT_REFITS,
    workers: int = DEFAULT_WORKERS,
    search_space: SearchSpace | None = None,
    checkpoint_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
) -> NestedCVRunResult:
    """Tune and evaluate a Keras model with nested participant folds.

    Parameters in ``search_space`` are tuned on inner folds; the others keep
    their ``config`` values. ``None`` uses the default search and ``{}``
    evaluates the fixed configuration once per outer fold. ``on_progress``
    receives transient fold, trial, and epoch updates on the calling thread.
    ``refits`` trains each fold's winner that many times with different seeds and
    averages their predictions. ``workers`` runs up to four outer folds in
    separate processes by default; use 1 for sequential execution. Each fold's
    Optuna trials remain sequential. ``checkpoint_dir`` keeps finished trials and
    refits, so the same call after an interruption continues there and gives the same
    result; delete the folder once the returned run is saved.
    """
    from adhd_dlip.services.modeling.keras.validate import run_nested_keras_cv

    with _training_lock:
        return run_nested_keras_cv(
            input_dir,
            config=config,
            build_model=_build_model,
            model_name=model_name(config),
            outer_folds=outer_folds,
            inner_folds=inner_folds,
            n_trials=n_trials,
            refits=refits,
            workers=workers,
            search_space=search_space,
            checkpoint_dir=checkpoint_dir,
            on_progress=on_progress,
        )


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


def run_timee_experiment(
    input_dir: Path,
    *,
    config: TimEEConfig,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    output_dir: Path = Path("results"),
    weights_dir: Path = Path("data/timee"),
    on_status: Callable[[str, float], None] | None = None,
) -> NestedCVRunResult:
    """Choose TimEE's inputs and examples on inner folds and evaluate the outer folds.

    The pretrained network itself is not trained. A saved run in ``output_dir`` with
    the same data, settings, and code is reused. The weights are downloaded once to
    ``weights_dir``. ``on_status`` receives a message and the finished share.
    """
    from adhd_dlip.services.modeling.timee.validate import run_timee_cv

    return run_timee_cv(
        input_dir,
        config=config,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        output_dir=output_dir,
        weights_dir=weights_dir,
        on_status=on_status,
    )
