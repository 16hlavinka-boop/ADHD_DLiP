"""Model parameters, defaults, and search specifications for Keras classifiers."""

import json
import math
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

from optuna.distributions import FloatDistribution, IntDistribution

from adhd_dlip.services.data.heatmaps import HEATMAP_BIN_SIZE
from adhd_dlip.services.modeling.config import DEFAULT_RANDOM_STATE


class TrialPooling(StrEnum):
    attention = "attention"
    mean = "mean"


def cnn_filter_profile(base_filters: int, layers: int) -> tuple[int, ...]:
    """Double convolutional width per block, capped at 128 filters."""
    return tuple(min(base_filters * 2**index, 128) for index in range(layers))


@dataclass
class TrainingConfig:
    """Optimization and stopping settings shared by Keras classifiers."""

    dropout: float = 0.3
    learning_rate: float = 0.001
    batch_size: int = 1
    epochs: int = 50
    patience: int = 5
    random_state: int = DEFAULT_RANDOM_STATE


@dataclass
class SequenceConfig(TrainingConfig):
    """Sequence input and participant-bag settings."""

    input_length: int = 1600
    input_channels: int = 2
    subsample_factor: int = 5
    include_missingness_mask: bool = True
    pooling: TrialPooling = TrialPooling.attention

    def __post_init__(self) -> None:
        self.input_channels = 2 if self.include_missingness_mask else 1
        self.pooling = TrialPooling(self.pooling)


@dataclass
class CNNConfig(SequenceConfig):
    """Convolutional architecture and shared fitting defaults."""

    n_layers: int = 3
    filters: tuple[int, ...] = cnn_filter_profile(16, 10)
    kernel_sizes: tuple[int, ...] = (7, 5) + (3,) * 8
    activation: str = "relu"
    pool_size: int = 2


@dataclass
class LSTMConfig(SequenceConfig):
    """Recurrent architecture and shared fitting defaults."""

    n_layers: int = 1
    units: int = 32


@dataclass
class ImageCNNConfig(TrainingConfig):
    """A trial-by-sample pupil plane with a missingness channel."""

    input_length: int = 1600
    input_height: int = 151
    input_channels: int = 2
    subsample_factor: int = HEATMAP_BIN_SIZE
    n_layers: int = 3
    filters: tuple[int, ...] = (8, 16, 32)
    kernel_sizes: tuple[int, ...] = (3, 3, 3)
    activation: str = "relu"
    pool_size: int = 2


MODEL_CONFIGS = {"1D CNN": CNNConfig, "LSTM": LSTMConfig, "Image CNN": ImageCNNConfig}
type KerasConfig = CNNConfig | LSTMConfig | ImageCNNConfig


def model_name(config: KerasConfig) -> str:
    return next(name for name, kind in MODEL_CONFIGS.items() if type(config) is kind)


type SearchSpace = dict[str, dict[str, Any]]

_DERIVED = {"input_length", "input_channels", "input_height"}
_CONTROLS = {"epochs", "random_state"}


def default_search_space(config: KerasConfig) -> SearchSpace:
    """Return the standard search ranges for this model and source length."""
    space: SearchSpace = {
        "learning_rate": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
        "dropout": {"type": "float", "low": 0.1, "high": 0.5, "step": 0.1},
        "batch_size": {"type": "categorical", "choices": [1, 2, 4]},
    }
    factors = [
        factor
        for factor in (
            (8, 16, 32) if isinstance(config, ImageCNNConfig) else (5, 16, 20)
        )
        if factor <= config.input_length
        and (config.input_length + factor - 1) // factor
        >= (config.pool_size if isinstance(config, (CNNConfig, ImageCNNConfig)) else 1)
    ]
    if not factors:
        raise ValueError("Input is too short for the subsampling search.")
    space["subsample_factor"] = {"type": "categorical", "choices": factors}
    if isinstance(config, (CNNConfig, ImageCNNConfig)):
        space["filters"] = {
            "type": "categorical",
            "choices": [
                list(cnn_filter_profile(width, len(config.kernel_sizes)))
                for width in (8, 16, 32)
            ],
        }
        space["n_layers"] = {
            "type": "int",
            "low": 1,
            "high": min(10, len(config.kernel_sizes)),
        }
    else:
        space["units"] = {"type": "categorical", "choices": [16, 32, 64]}
        space["n_layers"] = {"type": "int", "low": 1, "high": 5}
    return space


def _check_value(name: str, value: Any) -> None:
    if name in {
        "batch_size",
        "subsample_factor",
        "n_layers",
        "pool_size",
        "units",
        "base_filters",
        "patience",
    }:
        valid = type(value) is int and value >= 1
    elif name in {"learning_rate", "dropout"}:
        valid = type(value) in {int, float} and math.isfinite(value)
        valid = valid and (value > 0 if name == "learning_rate" else 0 <= value < 1)
    elif name == "include_missingness_mask":
        valid = type(value) is bool
    elif name == "pooling":
        valid = isinstance(value, str) and value in {
            member.value for member in TrialPooling
        }
    elif name in {"filters", "kernel_sizes"}:
        valid = (
            isinstance(value, (list, tuple))
            and bool(value)
            and all(type(item) is int and item >= 1 for item in value)
        )
    else:
        valid = isinstance(value, str) and bool(value)
    if not valid:
        raise ValueError(f"Invalid value for model parameter {name}: {value!r}")


def resolve_search_space(config: KerasConfig, space: SearchSpace | None) -> SearchSpace:
    """Validate a space; omitted parameters remain fixed in the model config."""
    resolved: SearchSpace = json.loads(
        json.dumps(
            default_search_space(config) if space is None else space, allow_nan=False
        )
    )
    if not isinstance(resolved, dict):
        raise ValueError("Search space must be an object.")
    allowed = set(asdict(config)) - _DERIVED - _CONTROLS
    if isinstance(config, (CNNConfig, ImageCNNConfig)):
        allowed.add("base_filters")
    if set(resolved) - allowed:
        raise ValueError(
            f"Cannot tune these parameters: {sorted(set(resolved) - allowed)}"
        )
    if "filters" in resolved and "base_filters" in resolved:
        raise ValueError("Choose either filters or base_filters for the search.")
    for name, spec in resolved.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
            raise ValueError(f"Provide a search-space object with a type for {name}.")
        kind = spec["type"]
        if kind == "categorical":
            if (
                set(spec) != {"type", "choices"}
                or not isinstance(spec["choices"], list)
                or not spec["choices"]
            ):
                raise ValueError(f"Provide a non-empty choices list for {name}.")
            values = spec["choices"]
        elif kind in {"int", "float"}:
            if not {"low", "high"} <= spec.keys() or set(spec) - {
                "type",
                "low",
                "high",
                "step",
                "log",
            }:
                raise ValueError(
                    f"Provide low/high bounds and valid settings for {name}."
                )
            if "log" in spec and type(spec["log"]) is not bool:
                raise ValueError(f"The log setting for {name} must be a boolean.")
            values = [spec["low"], spec["high"]]
            numeric_type = (int,) if kind == "int" else (int, float)
            numeric_values = list(values)
            if spec.get("step") is not None:
                numeric_values.append(spec["step"])
            if any(
                type(value) not in numeric_type or not math.isfinite(value)
                for value in numeric_values
            ):
                raise ValueError(f"Invalid numeric range for {name}.")
            arguments = {key: value for key, value in spec.items() if key != "type"}
            distribution = IntDistribution if kind == "int" else FloatDistribution
            distribution(**arguments)
            if kind == "float" and name not in {"learning_rate", "dropout"}:
                raise ValueError(f"{name} does not accept a floating-point range.")
        else:
            raise ValueError(f"Unknown search type for {name}: {kind}")
        for value in values:
            _check_value(name, value)

    ignored = _DERIVED | _CONTROLS | set(resolved)
    if "base_filters" in resolved:
        ignored.add("filters")
    for name, value in asdict(config).items():
        if name not in ignored:
            _check_value(name, value)
    for name, lower, upper in (
        ("epochs", 1, None),
        ("random_state", 0, 2**32 - 1),
    ):
        value = getattr(config, name)
        if (
            type(value) is not int
            or value < lower
            or (upper is not None and value > upper)
        ):
            raise ValueError(f"Invalid {name}: {value!r}")
    if isinstance(config, ImageCNNConfig) and (
        config.input_channels != 2
        or type(config.input_height) is not int
        or config.input_height < 1
    ):
        raise ValueError("Image CNN requires a positive trial height and two channels.")
    if type(config.input_length) is not int or config.input_length < 1:
        raise ValueError("Invalid sequence length.")
    if (
        "subsample_factor" not in resolved
        and config.subsample_factor > config.input_length
    ):
        raise ValueError("Subsample factor cannot exceed the sequence length.")
    if isinstance(config, (CNNConfig, ImageCNNConfig)):
        if "n_layers" not in resolved:
            for name in ("filters", "kernel_sizes"):
                if name not in ignored and config.n_layers > len(getattr(config, name)):
                    raise ValueError(
                        "CNN layers must fit their filter and kernel profiles."
                    )
        if {
            "n_layers",
            "pool_size",
            "subsample_factor",
        }.isdisjoint(resolved):
            length = (
                min(
                    config.input_height,
                    (config.input_length + config.subsample_factor - 1)
                    // config.subsample_factor,
                )
                if isinstance(config, ImageCNNConfig)
                else (config.input_length + config.subsample_factor - 1)
                // config.subsample_factor
            )
            if config.pool_size**config.n_layers > length:
                raise ValueError("CNN pooling must fit the subsampled input.")
    return resolved


def search_specification(config: KerasConfig, space: SearchSpace) -> dict[str, Any]:
    """Describe the fixed values, search spaces, and derived model fields."""
    derived = (set(asdict(config)) & _DERIVED) | (
        {"filters"} if "base_filters" in space else set()
    )
    return {
        "fixed": {
            name: value
            for name, value in asdict(config).items()
            if name not in space and name not in derived
        },
        "search": space,
        "derived": sorted(derived),
    }


def make_candidate[Config: KerasConfig](
    config: Config, values: dict[str, Any]
) -> Config:
    """Resolve dimensions and reject combinations without changing fixed values."""
    parameters = asdict(config) | values
    if "base_filters" in parameters:
        width = parameters.pop("base_filters")
        parameters["filters"] = cnn_filter_profile(
            width, len(parameters["kernel_sizes"])
        )
    for name in ("filters", "kernel_sizes"):
        if name in parameters:
            parameters[name] = tuple(parameters[name])
    for name, value in parameters.items():
        if name not in _DERIVED | _CONTROLS:
            _check_value(name, value)
    factor = parameters["subsample_factor"]
    if factor > config.input_length:
        raise ValueError("Subsample factor cannot exceed the sequence length.")
    parameters["input_length"] = (config.input_length + factor - 1) // factor
    parameters["learning_rate"] = float(parameters["learning_rate"])
    candidate = replace(config, **parameters)
    if isinstance(candidate, (CNNConfig, ImageCNNConfig)) and (
        candidate.n_layers > min(len(candidate.filters), len(candidate.kernel_sizes))
        or candidate.pool_size**candidate.n_layers
        > (
            min(candidate.input_height, candidate.input_length)
            if isinstance(candidate, ImageCNNConfig)
            else candidate.input_length
        )
    ):
        raise ValueError("CNN layers and pooling must fit the input and profiles.")
    return candidate


def validate_selection(
    parameters: dict[str, Any],
    study: dict[str, Any],
    model: str,
    input_samples: int,
    input_height: int | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check a saved winner against its recorded specification and trial values."""
    specification = study["specification"]
    config_type = MODEL_CONFIGS[model]
    dimensions = {"input_length": input_samples}
    if config_type is ImageCNNConfig:
        if input_height is None:
            raise ValueError("Image CNN selection requires the derived trial height.")
        dimensions["input_height"] = input_height
    config = config_type(**(specification["fixed"] | dimensions))
    space = resolve_search_space(config, specification["search"])
    if json.dumps(search_specification(config, space), sort_keys=True) != json.dumps(
        specification, sort_keys=True
    ):
        raise ValueError("Invalid parameter search specification.")
    trials = study["trials"]
    if (
        study["method"] != ("optuna" if space else "fixed")
        or study["direction"] != "minimize"
        or study["n_trials"] < 1
        or (not space and study["n_trials"] != 1)
        or [trial["trial"] for trial in trials] != list(range(study["n_trials"]))
        or any(trial["state"] not in {"COMPLETE", "PRUNED"} for trial in trials)
    ):
        raise ValueError("Incomplete parameter search.")
    completed = [trial for trial in trials if trial["state"] == "COMPLETE"]
    if not completed or not all(
        math.isfinite(trial["validation_loss"]) for trial in completed
    ):
        raise ValueError("Parameter search requires finite completed scores.")
    best: dict[str, Any] = min(completed, key=lambda trial: trial["validation_loss"])
    if (
        study["best_trial"] != best["trial"]
        or study["best_validation_loss"] != best["validation_loss"]
    ):
        raise ValueError("Selected trial does not match the tuning scores.")
    values = {name: best[name] for name in space}
    for name, value in values.items():
        spec = space[name]
        if spec["type"] == "categorical":
            valid = value in spec["choices"]
        elif spec["type"] == "int":
            valid = (
                type(value) is int
                and spec["low"] <= value <= spec["high"]
                and (value - spec["low"]) % spec.get("step", 1) == 0
            )
        else:
            valid = spec["low"] <= value <= spec["high"]
            if valid and spec.get("step") is not None:
                steps = (value - spec["low"]) / spec["step"]
                valid = math.isclose(steps, round(steps), abs_tol=1e-8)
        if not valid:
            raise ValueError(f"Selected {name} is outside its search space.")
    expected = asdict(make_candidate(config, values)) | (overrides or {})
    if json.dumps(expected, sort_keys=True) != json.dumps(parameters, sort_keys=True):
        raise ValueError(
            "Selected parameters do not match fixed values and search choices."
        )
    return best
