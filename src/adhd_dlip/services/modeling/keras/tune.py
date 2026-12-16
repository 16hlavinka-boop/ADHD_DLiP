"""Optuna parameter search; callers own the validation strategy."""

import math
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import keras
import numpy as np
import optuna

from adhd_dlip.services.data.provenance import dataset_fingerprint
from adhd_dlip.services.experiments.compatibility import tuning_conditions
from adhd_dlip.services.experiments.records import TuningResult
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    CNNSearchSpace,
    LSTMConfig,
    LSTMSearchSpace,
    cnn_filter_profile,
)
from adhd_dlip.services.modeling.keras.fit import fit_sequence_model
from adhd_dlip.services.modeling.keras.inputs import (
    load_sequence_data,
    make_subject_bags,
    prepare_sequence_inputs,
)
from adhd_dlip.services.modeling.split import split_subjects


def tune_parameters[Config: CNNConfig | LSTMConfig](
    config: Config,
    score: Callable[[Config], float],
    *,
    n_trials: int,
    search_space: CNNSearchSpace | LSTMSearchSpace | None = None,
) -> tuple[Config, dict[str, Any]]:
    """Minimize a caller-supplied validation loss, independently of data splits.

    The scorer may use a holdout or aggregate inner-fold losses in nested CV.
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


def tune_sequence_model[Config: CNNConfig | LSTMConfig](
    input_dir: Path,
    *,
    config: Config,
    build_model: Callable[[Config], keras.Model],
    model_name: str,
    n_trials: int,
    search_space: CNNSearchSpace | LSTMSearchSpace | None = None,
) -> TuningResult:
    """Select parameters on holdout validation without fitting a final test model."""
    dataset_id = dataset_fingerprint(input_dir)
    X, y, groups = load_sequence_data(input_dir)
    config = replace(
        config,
        input_length=X.shape[1],
        input_channels=2 if config.include_missingness_mask else 1,
    )
    partitions = split_subjects(y, groups, config.random_state)
    train_rows = np.isin(groups, partitions[0])
    val_rows = np.isin(groups, partitions[1])
    split = {
        name: ids.tolist()
        for name, ids in zip(("train", "validation", "test"), partitions, strict=True)
    }
    conditions = tuning_conditions(config, model_name, split)

    def score(candidate: Config) -> float:
        X_train, train_mask, y_train = make_subject_bags(
            prepare_sequence_inputs(
                X[train_rows],
                candidate.subsample_factor,
                include_missingness_mask=candidate.include_missingness_mask,
            ),
            y[train_rows],
            groups[train_rows],
            partitions[0],
        )
        X_val, val_mask, y_val = make_subject_bags(
            prepare_sequence_inputs(
                X[val_rows],
                candidate.subsample_factor,
                include_missingness_mask=candidate.include_missingness_mask,
            ),
            y[val_rows],
            groups[val_rows],
            partitions[1],
        )
        _, history = fit_sequence_model(
            candidate,
            build_model,
            (X_train, train_mask),
            y_train,
            (X_val, val_mask),
            y_val,
        )
        return min(history["val_loss"])

    selected, study = tune_parameters(
        config, score, n_trials=n_trials, search_space=search_space
    )
    if dataset_fingerprint(input_dir) != dataset_id:
        raise ValueError("Dataset files changed during tuning; run again.")
    if conditions != tuning_conditions(config, model_name, split):
        raise ValueError("Training conditions changed during tuning; run again.")
    return TuningResult(
        model=model_name,
        dataset_id=dataset_id,
        dataset_path=str(input_dir),
        parameters=asdict(selected),
        conditions=conditions,
        study=study,
    )
