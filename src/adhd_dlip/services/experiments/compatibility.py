"""Runtime identity and reuse checks for saved nested-CV runs."""

import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from adhd_dlip.services.modeling.config import DEFAULT_REFITS
from adhd_dlip.services.modeling.keras.config import (
    ImageCNNConfig,
    KerasConfig,
    SearchSpace,
    search_specification,
)
from adhd_dlip.services.modeling.sklearn.config import (
    BASELINE_CLASSIFIERS,
    BaselineGrid,
)
from adhd_dlip.services.modeling.sklearn.tune import baseline_search_space

if TYPE_CHECKING:
    from adhd_dlip.services.experiments.records import NestedCVRunResult


def package_versions() -> dict[str, str]:
    """Record the runtime used for this experiment."""
    return {
        "python": platform.python_version(),
        **{
            name: version(name)
            for name in ("tensorflow", "keras", "numpy", "scikit-learn", "optuna")
        },
    }


def implementation_fingerprint(model: str) -> str:
    """Identify the model, input transforms, fitting, search and evaluation code.

    Code changes then prevent saved runs from being reused automatically.
    """
    model_file = {"1D CNN": "cnn.py", "LSTM": "lstm.py", "Image CNN": "image_cnn.py"}[
        model
    ]
    digest = hashlib.sha256()
    for name in (
        f"services/modeling/keras/models/{model_file}",
        "services/modeling/keras/models/pooling.py",
        "services/data/loading.py",
        "services/data/preprocessing/transforms.py",
        "services/modeling/keras/inputs.py",
        "services/modeling/keras/config.py",
        "services/modeling/keras/fit.py",
        "services/modeling/keras/tune.py",
        "services/modeling/keras/validate.py",
        "services/modeling/keras/parallel.py",
        "services/modeling/keras/checkpoint.py",
        "services/modeling/split.py",
        "services/modeling/config.py",
        "services/experiments/compatibility.py",
        "services/data/preprocessing/cleaning.py",
    ):
        digest.update(name.encode())
        digest.update((Path(__file__).parents[2] / name).read_bytes())
    if model == "Image CNN":
        for name in (
            "services/modeling/keras/image_inputs.py",
            "services/data/heatmaps.py",
        ):
            digest.update(name.encode())
            digest.update((Path(__file__).parents[2] / name).read_bytes())
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def find_nested_run(
    records: list["NestedCVRunResult"],
    *,
    config: KerasConfig,
    search_space: SearchSpace,
    model: str,
    dataset_id: str,
    outer_folds: int,
    inner_folds: int,
    n_trials: int,
    refits: int = DEFAULT_REFITS,
) -> "NestedCVRunResult | None":
    """Match the whole nested protocol, including the search and per-fold budget."""
    versions = package_versions()
    implementation_id = implementation_fingerprint(model)
    specification = search_specification(config, search_space)
    for record in records:
        if (
            record.model != model
            or record.dataset_id != dataset_id
            or record.versions != versions
            or record.implementation_id != implementation_id
            or record.evaluation_unit != "participant"
            or record.threshold != 0.5
            or record.parameters["outer_folds"] != outer_folds
            or record.parameters["inner_folds"] != inner_folds
            or record.parameters["n_trials"] != (n_trials if search_space else 1)
            or record.parameters["refits"] != refits
            or (record.parameters["input_length"] != config.input_length)
            or (
                isinstance(config, ImageCNNConfig)
                and record.parameters.get("input_height") != config.input_height
            )
        ):
            continue
        saved = type(config)(
            **{name: record.parameters[name] for name in asdict(config)}
        )
        if _canonical(
            search_specification(saved, record.parameters["search_space"])
        ) == _canonical(specification):
            return record
    return None


def find_baseline_run(
    records: list["NestedCVRunResult"],
    *,
    classifier: str,
    dataset_id: str,
    outer_folds: int,
    inner_folds: int,
    random_state: int,
    grid: BaselineGrid | None = None,
) -> "NestedCVRunResult | None":
    """Match a baseline protocol, including the grid each fold searched."""
    versions = package_versions()
    candidates = _canonical(baseline_search_space(classifier, grid=grid))
    for record in records:
        if (
            record.model != BASELINE_CLASSIFIERS[classifier]
            or record.dataset_id != dataset_id
            or record.versions != versions
            or record.parameters.get("model_family") != "baseline"
            or record.parameters["outer_folds"] != outer_folds
            or record.parameters["inner_folds"] != inner_folds
            or record.parameters["random_state"] != random_state
        ):
            continue
        if all(
            _canonical([trial["parameters"] for trial in fold.study["trials"]])
            == candidates
            for fold in record.folds
        ):
            return record
    return None
