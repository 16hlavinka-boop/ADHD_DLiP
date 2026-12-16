"""Optuna parameter search; callers own the validation strategy."""

import math
from collections.abc import Callable
from dataclasses import asdict, replace
from typing import Any

import optuna

from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    CNNSearchSpace,
    LSTMConfig,
    LSTMSearchSpace,
    cnn_filter_profile,
)


def tune_parameters[Config: CNNConfig | LSTMConfig](
    config: Config,
    score: Callable[[Config], float],
    *,
    n_trials: int,
    search_space: CNNSearchSpace | LSTMSearchSpace | None = None,
) -> tuple[Config, dict[str, Any]]:
    """Minimize a caller-supplied validation loss, independently of data splits.

    The scorer aggregates inner-fold validation losses in nested CV.
    It must not use test participants. Model fitting and final evaluation belong
    to the caller; only candidate configurations and scores cross this boundary.
    On entry, input_length is the full-resolution length; candidates contain
    the model input length after their selected subsampling factor.
    """
    if n_trials < 1:
        raise ValueError("Optuna requires at least one trial.")
    space = search_space or (
        CNNSearchSpace() if isinstance(config, CNNConfig) else LSTMSearchSpace()
    )
    if (isinstance(config, CNNConfig) and not isinstance(space, CNNSearchSpace)) or (
        isinstance(config, LSTMConfig) and not isinstance(space, LSTMSearchSpace)
    ):
        raise ValueError("Search space must match the model configuration.")
    minimum_length = (
        config.pool_size ** space.n_layers[0] if isinstance(config, CNNConfig) else 1
    )
    factors = [
        factor
        for factor in space.subsample_factor
        if factor <= config.input_length
        and (config.input_length + factor - 1) // factor >= minimum_length
    ]
    if not factors:
        raise ValueError("Input is too short for the selected subsampling search.")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=config.random_state, n_startup_trials=space.startup_trials
        ),
    )
    candidates: dict[int, Config] = {}

    def objective(trial: optuna.Trial) -> float:
        factor = trial.suggest_categorical("subsample_factor", factors)
        parameters: dict[str, Any] = {
            "subsample_factor": factor,
            "input_length": (config.input_length + factor - 1) // factor,
            "learning_rate": trial.suggest_float(
                "learning_rate", *space.learning_rate, log=True
            ),
            "dropout": trial.suggest_float(
                "dropout", *space.dropout, step=space.dropout_step
            ),
            "batch_size": trial.suggest_categorical("batch_size", space.batch_size),
        }
        if isinstance(space, CNNSearchSpace):
            assert isinstance(config, CNNConfig)
            width = trial.suggest_categorical("base_filters", space.base_filters)
            max_layers = sum(
                config.pool_size**depth <= parameters["input_length"]
                for depth in range(
                    1, min(space.n_layers[1], len(config.kernel_sizes)) + 1
                )
            )
            if max_layers < space.n_layers[0]:
                raise ValueError(
                    "CNN tuning requires room for the minimum selected depth."
                )
            parameters["n_layers"] = trial.suggest_int(
                "n_layers", space.n_layers[0], max_layers
            )
            parameters["filters"] = cnn_filter_profile(width, len(config.kernel_sizes))
        else:
            parameters["units"] = trial.suggest_categorical("units", space.units)
            parameters["n_layers"] = trial.suggest_int("n_layers", *space.n_layers)
        candidate = replace(config, **parameters)
        candidates[trial.number] = candidate
        value = float(score(candidate))
        if not math.isfinite(value):
            raise ValueError("Validation loss must be finite for Optuna tuning.")
        return value

    study.optimize(objective, n_trials=n_trials, n_jobs=1, gc_after_trial=True)
    return candidates[study.best_trial.number], {
        "method": "optuna",
        "sampler": "TPESampler",
        "search_space": asdict(space),
        "seed": config.random_state,
        "direction": "minimize",
        "n_trials": len(study.trials),
        "best_trial": study.best_trial.number,
        "best_validation_loss": study.best_value,
        "trials": [
            {"trial": trial.number, "validation_loss": trial.value, **trial.params}
            for trial in study.trials
        ],
    }
