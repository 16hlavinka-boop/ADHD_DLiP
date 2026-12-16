"""Optuna parameter search; callers own the validation strategy."""

import math
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import optuna

from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    ImageCNNConfig,
    KerasConfig,
    SearchSpace,
    make_candidate,
    resolve_search_space,
    search_specification,
)
from adhd_dlip.services.modeling.progress import TrialCallback, TrialState


def sample_parameters(
    trial: optuna.Trial,
    config: KerasConfig,
    space: SearchSpace,
    values: dict[str, Any],
) -> None:
    """Sample model values, retaining readable choices in result metadata."""
    # Depth depends on the other choices; the rest have a canonical order.
    for name in sorted(
        space, key=lambda parameter: (parameter == "n_layers", parameter)
    ):
        spec = dict(space[name])
        kind = spec.pop("type")
        if (
            name == "n_layers"
            and kind == "int"
            and isinstance(config, (CNNConfig, ImageCNNConfig))
        ):
            parameters = asdict(config) | values
            if isinstance(config, ImageCNNConfig):
                length = min(
                    config.input_height,
                    (config.input_length + parameters["subsample_factor"] - 1)
                    // parameters["subsample_factor"],
                )
            else:
                factor = parameters["subsample_factor"]
                length = (config.input_length + factor - 1) // factor
            depth = len(parameters["kernel_sizes"])
            if "base_filters" not in values:
                depth = min(depth, len(parameters["filters"]))
            maximum = sum(
                parameters["pool_size"] ** index <= length
                for index in range(1, depth + 1)
            )
            spec["high"] = min(spec["high"], maximum)
            if spec["low"] > spec["high"]:
                raise ValueError("No valid CNN depth for this candidate.")
        if kind == "categorical":
            # Indices also support JSON arrays such as complete filter profiles.
            index = trial.suggest_categorical(name, list(range(len(spec["choices"]))))
            values[name] = spec["choices"][index]
        elif kind == "int":
            values[name] = trial.suggest_int(name, **spec)
        else:
            values[name] = trial.suggest_float(name, **spec)


def tune_parameters[Config: KerasConfig](
    config: Config,
    score: Callable[[Config], float],
    *,
    n_trials: int,
    search_space: SearchSpace | None = None,
    on_trial: TrialCallback | None = None,
) -> tuple[Config, dict[str, Any]]:
    """Minimize a caller-supplied validation loss, independently of data splits.

    The scorer aggregates inner-fold validation losses in nested CV.
    It must not use test participants. Model fitting and final evaluation belong
    to the caller; only candidate configurations and scores cross this boundary.
    On entry, input_length is the full-resolution length; candidates contain
    the model input length after their selected subsampling factor. An empty
    search evaluates the fixed configuration once without an Optuna study.
    """
    if n_trials < 1:
        raise ValueError("Optuna requires at least one trial.")
    space = resolve_search_space(config, search_space)
    specification = search_specification(config, space)

    def report_trial(number: int, state: TrialState) -> None:
        if on_trial is not None:
            on_trial(number, state)

    def evaluate(candidate: Config) -> float:
        value = float(score(candidate))
        if not math.isfinite(value):
            raise ValueError("Validation loss must be finite for parameter selection.")
        return value

    if not space:
        candidate = make_candidate(config, {})
        report_trial(1, "running")
        value = evaluate(candidate)
        report_trial(1, "complete")
        return candidate, {
            "method": "fixed",
            "seed": config.random_state,
            "specification": specification,
            "direction": "minimize",
            "n_trials": 1,
            "best_trial": 0,
            "best_validation_loss": value,
            "trials": [{"trial": 0, "state": "COMPLETE", "validation_loss": value}],
        }

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=config.random_state, n_startup_trials=3
        ),
    )
    candidates: dict[int, Config] = {}
    values_by_trial: dict[int, dict[str, Any]] = {}

    def objective(trial: optuna.Trial) -> float:
        report_trial(trial.number + 1, "running")
        values: dict[str, Any] = {}
        values_by_trial[trial.number] = values
        try:
            sample_parameters(trial, config, space, values)
            candidate = make_candidate(config, values)
        except ValueError as error:
            trial.set_user_attr("reason", str(error))
            report_trial(trial.number + 1, "pruned")
            raise optuna.TrialPruned(str(error)) from error
        candidates[trial.number] = candidate
        value = evaluate(candidate)
        report_trial(trial.number + 1, "complete")
        return value

    study.optimize(objective, n_trials=n_trials, n_jobs=1, gc_after_trial=True)
    if not any(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
    ):
        raise ValueError("No valid parameter combinations completed the search.")
    return candidates[study.best_trial.number], {
        "method": "optuna",
        "sampler": "TPESampler",
        "seed": config.random_state,
        "specification": specification,
        "direction": "minimize",
        "n_trials": len(study.trials),
        "best_trial": study.best_trial.number,
        "best_validation_loss": study.best_value,
        "trials": [
            {
                "trial": trial.number,
                "state": trial.state.name,
                "validation_loss": trial.value,
                **values_by_trial[trial.number],
                **trial.user_attrs,
            }
            for trial in study.trials
        ],
    }
