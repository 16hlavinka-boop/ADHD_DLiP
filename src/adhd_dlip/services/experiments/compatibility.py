"""Conditions, validation, and reuse of saved tuning parameters."""

import hashlib
import json
import math
import platform
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq

from adhd_dlip.models.config import (
    CNNConfig,
    LSTMConfig,
    TrialPooling,
    cnn_filter_profile,
)
from adhd_dlip.services.training.split import split_subjects

if TYPE_CHECKING:
    from adhd_dlip.services.experiments.records import TuningResult


def package_versions() -> dict[str, str]:
    """Record the runtime used for this experiment."""
    return {
        "python": platform.python_version(),
        **{
            name: version(name)
            for name in ("tensorflow", "keras", "numpy", "scikit-learn", "optuna")
        },
    }


def _fixed_parameters(parameters: dict[str, Any], model: str) -> dict[str, Any]:
    searched = {
        "learning_rate",
        "dropout",
        "batch_size",
        "n_layers",
        "subsample_factor",
        "input_length",  # Derived from the chosen subsampling factor.
    }
    searched.add("filters" if model == "1D CNN" else "units")
    return {key: value for key, value in parameters.items() if key not in searched}


def tuning_conditions(
    config: CNNConfig | LSTMConfig, model: str, split: dict[str, list[int]]
) -> dict[str, Any]:
    """Describe the current holdout fitting conditions conservatively.

    Hash model, loader, configuration, fitting, and split code so changes cannot
    silently reuse stale parameters. This describes standalone holdout tuning;
    nested searches select parameters separately within each outer training fold.
    """
    model_file = {"1D CNN": "cnn.py", "LSTM": "lstm.py"}[model]
    digest = hashlib.sha256()
    for name in (
        f"models/{model_file}",
        "models/mil.py",
        "services/data/loading.py",
        "services/data/preprocessing/transforms.py",
        "services/training/inputs.py",
        "models/config.py",
        "services/training/sequence.py",
        "services/training/split.py",
        "services/training/tuning.py",
        "services/experiments/compatibility.py",
        "services/data/preprocessing/cleaning.py",
    ):
        digest.update(name.encode())
        digest.update((Path(__file__).parents[2] / name).read_bytes())
    return {
        "input_samples": config.input_length,
        "fixed_parameters": _fixed_parameters(asdict(config), model),
        "split": {key: sorted(ids) for key, ids in split.items()},
        "validation": {
            "strategy": "participant_holdout",
            "objective": "minimum_validation_loss",
        },
        "implementation_id": digest.hexdigest(),
        "versions": package_versions(),
    }


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _validate_tuning(result: "TuningResult") -> None:
    if result.schema_version != 1 or result.model not in {"1D CNN", "LSTM"}:
        raise ValueError("Unsupported tuning result format.")
    TrialPooling(result.parameters["pooling"])
    include_mask = result.parameters["include_missingness_mask"]
    if type(include_mask) is not bool or result.parameters["input_channels"] != (
        2 if include_mask else 1
    ):
        raise ValueError("Missingness setting must match the model input channels.")
    required = {
        "input_samples",
        "fixed_parameters",
        "split",
        "validation",
        "implementation_id",
        "versions",
    }
    if not required <= result.conditions.keys():
        raise ValueError("Incomplete tuning conditions.")
    if result.study["method"] != "optuna" or result.study["direction"] != "minimize":
        raise ValueError("Unsupported tuning objective.")
    trials = result.study["trials"]
    if not trials or result.study["n_trials"] != len(trials):
        raise ValueError("Incomplete tuning trials.")
    if not all(math.isfinite(trial["validation_loss"]) for trial in trials):
        raise ValueError("Invalid tuning scores.")
    best = min(trials, key=lambda trial: trial["validation_loss"])
    factor = result.parameters["subsample_factor"]
    samples = result.conditions["input_samples"]
    if (
        type(factor) is not int
        or not 1 <= factor <= samples
        or result.parameters["input_length"] != (samples + factor - 1) // factor
    ):
        raise ValueError("Invalid subsampling factor or model input length.")
    n_layers = result.parameters["n_layers"]
    if not isinstance(n_layers, int) or n_layers < 1 or n_layers != best["n_layers"]:
        raise ValueError("Selected layer count does not match the winning trial.")
    if (
        result.study["best_trial"] != best["trial"]
        or result.study["best_validation_loss"] != best["validation_loss"]
        or any(
            result.parameters[key] != best[key]
            for key in ("learning_rate", "dropout", "batch_size", "subsample_factor")
        )
    ):
        raise ValueError("Selected parameters do not match tuning scores.")
    if result.model == "1D CNN":
        if n_layers > min(
            len(result.parameters["filters"]), len(result.parameters["kernel_sizes"])
        ):
            raise ValueError("Selected CNN depth exceeds its filter or kernel profile.")
        expected = cnn_filter_profile(
            best["base_filters"], len(result.parameters["kernel_sizes"])
        )
        if tuple(result.parameters["filters"]) != expected:
            raise ValueError("Selected filters do not match the winning trial.")
    elif result.parameters["units"] != best["units"]:
        raise ValueError("Selected units do not match the winning trial.")
    if _canonical(_fixed_parameters(result.parameters, result.model)) != _canonical(
        result.conditions["fixed_parameters"]
    ):
        raise ValueError("Selected parameters do not match the tuning conditions.")


def apply_tuning[Config: CNNConfig | LSTMConfig](
    result: "TuningResult",
    *,
    config: Config,
    model: str,
    dataset_id: str,
    split: dict[str, list[int]],
) -> Config:
    """Reject incompatible artifacts before fitting or test-set evaluation."""
    errors = tuning_compatibility_errors(
        result, config=config, model=model, dataset_id=dataset_id, split=split
    )
    if errors:
        raise ValueError(f"Saved tuning cannot be reused; {' '.join(errors)}")
    parameters = dict(result.parameters)
    if isinstance(config, CNNConfig):
        for key in ("filters", "kernel_sizes"):
            parameters[key] = tuple(parameters[key])
    return replace(config, **parameters)


def tuning_compatibility_errors(
    result: "TuningResult",
    *,
    config: CNNConfig | LSTMConfig,
    model: str,
    dataset_id: str,
    split: dict[str, list[int]],
) -> list[str]:
    """Return the same tuning-reuse rejection reasons for selection and fitting."""
    try:
        _validate_tuning(result)
        if result.model != model or result.dataset_id != dataset_id:
            return ["Model or dataset contents do not match."]
        expected = tuning_conditions(config, model, split)
        names = {
            "input_samples": "Input sample count",
            "fixed_parameters": "Fixed parameters",
            "split": "Participant splits",
            "validation": "Validation strategy",
            "implementation_id": "Model or training code",
            "versions": "Runtime versions",
        }
        return [
            f"{names[name]} changed."
            for name, value in expected.items()
            if _canonical(value) != _canonical(result.conditions[name])
        ]
    except (OSError, ValueError, TypeError, KeyError) as error:
        return [str(error)]


def compatible_tunings(
    results: list["TuningResult"],
    input_dir: Path,
    *,
    model: str,
    dataset_id: str,
    settings: dict[str, Any],
) -> tuple[dict[str, "TuningResult"], dict[str, list[str]]]:
    """Check saved settings against current data and requested parameter overrides.

    Return eligible artifacts and rejection reasons for this model and dataset.
    Read array dimensions and participant metadata without loading pupil traces.
    """
    candidates = [
        result
        for result in results
        if result.model == model and result.dataset_id == dataset_id
    ]
    if not candidates:
        return {}, {}
    config_types: dict[str, type[CNNConfig] | type[LSTMConfig]] = {
        "1D CNN": CNNConfig,
        "LSTM": LSTMConfig,
    }
    config_type = config_types[model]
    signals = np.load(input_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    if signals.ndim != 2 or not signals.shape[1]:
        raise ValueError("Tuning reuse requires non-empty 2D pupil signals.")
    trials = pq.read_table(
        input_dir / "trials.parquet", columns=["adhd_label", "subject_id"]
    )
    labels = trials["adhd_label"].to_numpy()
    groups = trials["subject_id"].to_numpy()
    matching = {}
    rejected = {}
    for result in candidates:
        try:
            config = replace(
                config_type(**{**result.parameters, **settings}),
                input_length=signals.shape[1],
            )
            partitions = split_subjects(labels, groups, config.random_state)
            split = {
                name: ids.tolist()
                for name, ids in zip(
                    ("train", "validation", "test"), partitions, strict=True
                )
            }
            errors = tuning_compatibility_errors(
                result, config=config, model=model, dataset_id=dataset_id, split=split
            )
        except (ValueError, TypeError, KeyError) as error:
            errors = [str(error)]
        if errors:
            rejected[result.tuning_id] = errors
        else:
            matching[result.tuning_id] = result
    return matching, rejected
