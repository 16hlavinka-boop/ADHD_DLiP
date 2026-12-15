"""Shared experiment records and evaluation for comparable model runs."""

import hashlib
import json
import math
import platform
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median, stdev
from threading import Lock
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

from adhd_dlip.services.models.config import CNNConfig, LSTMConfig, TrialPooling

_training_lock = Lock()


@dataclass
class RunResult:
    """A model-independent record with predictions at its declared evaluation unit."""

    model: str
    dataset_id: str
    dataset_path: str
    parameters: dict[str, Any]
    split: dict[str, list[int]]
    metrics: dict[str, float]
    confusion: list[list[int]]
    history: dict[str, list[float]]
    y_true: list[int]
    y_prob: list[float]
    versions: dict[str, str]
    tuning_id: str | None = None
    evaluation_unit: str = "trial"
    aggregation_method: str | None = None
    evaluation_ids: list[int] | None = None
    threshold: float = 0.5
    schema_version: int = 1
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def comparison_key(self) -> str:
        """Group only identical data, participant partitions, and evaluation rules."""
        split = {name: sorted(ids) for name, ids in self.split.items()}
        protocol = [
            self.dataset_id,
            split,
            self.evaluation_unit,
            self.threshold,
        ]
        return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


@dataclass
class NestedCVFoldResult:
    """Ordered participant predictions, selected parameters, and inner search."""

    outer_fold: int
    train_subjects: list[int]
    test_subjects: list[int]
    inner_best_epochs: list[int]
    selected_epochs: int
    metrics: dict[str, float]
    confusion: list[list[int]]
    y_true: list[int]
    y_prob: list[float]
    parameters: dict[str, Any]
    study: dict[str, Any]


@dataclass
class NestedCVRunResult:
    """Nested participant-level cross-validation results for one model."""

    model: str
    dataset_id: str
    dataset_path: str
    parameters: dict[str, Any]
    folds: list[NestedCVFoldResult]
    versions: dict[str, str]
    evaluation_unit: str = "participant"
    threshold: float = 0.5
    schema_version: int = 1
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def comparison_key(self) -> str:
        """Group runs only when their dataset and outer participant folds match."""
        folds = [
            {"fold": fold.outer_fold, "test": sorted(fold.test_subjects)}
            for fold in sorted(self.folds, key=lambda value: value.outer_fold)
        ]
        protocol = [self.dataset_id, folds, self.evaluation_unit, self.threshold]
        return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()

    @property
    def metrics_summary(self) -> dict[str, tuple[float, float]]:
        """Return the mean and sample standard deviation across outer folds."""
        names = ("Accuracy", "Balanced accuracy", "ROC-AUC")
        return {
            name: (
                mean(fold.metrics[name] for fold in self.folds),
                stdev(fold.metrics[name] for fold in self.folds),
            )
            for name in names
        }


def dataset_fingerprint(input_dir: Path) -> str:
    """Hash the actual signal and metadata files, independently of their location."""
    return _fingerprint_files(input_dir, ("X.npy", "trials.parquet"))


def feature_dataset_fingerprint(input_dir: Path) -> str:
    """Hash the saved hand-engineered feature table."""
    return _fingerprint_files(input_dir, ("features.parquet",))


def _fingerprint_files(input_dir: Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode())
        with (input_dir / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def evaluate_predictions(
    y_true: NDArray[np.int64], y_prob: NDArray[np.floating[Any]]
) -> tuple[dict[str, float], list[list[int]]]:
    """Evaluate binary probabilities consistently across models at threshold 0.5."""
    if (
        y_prob.ndim != 1
        or y_true.shape != y_prob.shape
        or not np.array_equal(np.unique(y_true), [0, 1])
        or not np.isfinite(y_prob).all()
        or not ((y_prob >= 0) & (y_prob <= 1)).all()
    ):
        raise ValueError("Evaluation requires both classes and finite probabilities.")
    predicted = (y_prob >= 0.5).astype(int)
    metrics = {
        "Accuracy": float(accuracy_score(y_true, predicted)),
        "Balanced accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
    }
    matrix: list[list[int]] = confusion_matrix(
        y_true, predicted, labels=[0, 1]
    ).tolist()
    return metrics, matrix


def package_versions() -> dict[str, str]:
    """Record the runtime used for this experiment."""
    return {
        "python": platform.python_version(),
        **{
            name: version(name)
            for name in ("tensorflow", "keras", "numpy", "scikit-learn", "optuna")
        },
    }


def save_run(result: RunResult, output_dir: Path) -> Path:
    """Save one JSON record per run without overwriting an earlier result."""
    _validate_run(result)
    payload = json.dumps(asdict(result), indent=2, allow_nan=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.run_id}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return path


def _validate_run(result: RunResult) -> None:
    if (
        result.schema_version != 1
        or result.evaluation_unit not in {"trial", "participant"}
        or result.threshold != 0.5
    ):
        raise ValueError("Unsupported result format.")
    if set(result.split) != {"train", "validation", "test"}:
        raise ValueError("Incomplete participant split.")
    partitions = [set(ids) for ids in result.split.values()]
    if any(not ids for ids in partitions) or any(
        left & right for i, left in enumerate(partitions) for right in partitions[:i]
    ):
        raise ValueError("Participant splits must be non-empty and disjoint.")
    if result.evaluation_unit == "participant":
        if (
            result.aggregation_method
            not in {"attention_pooling", "mean_pooling", "mean_probability"}
            or result.evaluation_ids is None
            or len(result.evaluation_ids) != len(result.y_true)
            or len(set(result.evaluation_ids)) != len(result.evaluation_ids)
            or set(result.evaluation_ids) != set(result.split["test"])
        ):
            raise ValueError("Invalid participant-level evaluation record.")
    elif result.aggregation_method is not None or result.evaluation_ids is not None:
        raise ValueError("Trial-level records cannot contain participant aggregation.")
    if set(result.metrics) != {"Accuracy", "Balanced accuracy", "ROC-AUC"}:
        raise ValueError("Incomplete metrics.")
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in result.metrics.values()):
        raise ValueError("Invalid metrics.")
    metrics, matrix = evaluate_predictions(
        np.asarray(result.y_true), np.asarray(result.y_prob, dtype=np.float64)
    )
    if matrix != result.confusion or any(
        not math.isclose(value, result.metrics[name], abs_tol=1e-6)
        for name, value in metrics.items()
    ):
        raise ValueError("Metrics do not match saved predictions.")


def save_nested_cv_run(result: NestedCVRunResult, output_dir: Path) -> Path:
    """Save a nested-CV record separately from single-split run records."""
    _validate_nested_cv_run(result)
    nested_dir = output_dir / "nested-cv"
    nested_dir.mkdir(parents=True, exist_ok=True)
    path = nested_dir / f"{result.run_id}.json"
    payload = json.dumps(asdict(result), indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return path


def load_nested_cv_runs(
    output_dir: Path,
) -> tuple[list[NestedCVRunResult], list[str]]:
    """Load nested-CV records and report unreadable files."""
    nested_dir = output_dir / "nested-cv"
    runs = []
    errors = []
    for path in sorted(nested_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["folds"] = [NestedCVFoldResult(**fold) for fold in payload["folds"]]
            result = NestedCVRunResult(**payload)
            _validate_nested_cv_run(result)
            runs.append(result)
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    return sorted(runs, key=lambda run: run.created_at, reverse=True), errors


def _validate_nested_cv_run(result: NestedCVRunResult) -> None:
    if result.schema_version != 1 or result.evaluation_unit != "participant":
        raise ValueError("Unsupported nested-CV result format.")
    if result.threshold != 0.5:
        raise ValueError("Unsupported nested-CV prediction threshold.")
    is_baseline = result.parameters.get("model_family") == "baseline"
    outer_folds = result.parameters.get("outer_folds")
    inner_folds = result.parameters.get("inner_folds")
    max_epochs = result.parameters.get("epochs")
    n_trials = result.parameters.get("n_trials")
    if (
        not isinstance(outer_folds, int)
        or outer_folds < 2
        or len(result.folds) != outer_folds
        or not isinstance(inner_folds, int)
        or inner_folds < 2
        or type(n_trials) is not int
        or n_trials < 1
        or (
            is_baseline
            and result.parameters.get("classifier")
            not in {
                "naive_bayes",
                "logistic_regression",
                "support_vector_machine",
            }
        )
        or (not is_baseline and (not isinstance(max_epochs, int) or max_epochs < 1))
    ):
        raise ValueError("Invalid nested-CV parameters.")

    fold_numbers = {fold.outer_fold for fold in result.folds}
    if fold_numbers != set(range(1, outer_folds + 1)):
        raise ValueError("Outer fold numbers must be complete and unique.")
    all_subjects = set(result.folds[0].train_subjects) | set(
        result.folds[0].test_subjects
    )
    held_out_subjects: set[int] = set()
    for fold in result.folds:
        train_subjects = set(fold.train_subjects)
        test_subjects = set(fold.test_subjects)
        if (
            not train_subjects
            or not test_subjects
            or train_subjects & test_subjects
            or train_subjects | test_subjects != all_subjects
            or held_out_subjects & test_subjects
            or len(test_subjects) != len(fold.test_subjects)
            or len(fold.y_true) != len(fold.test_subjects)
            or (is_baseline and (fold.inner_best_epochs or fold.selected_epochs != 0))
            or (
                not is_baseline
                and (
                    not isinstance(max_epochs, int)
                    or max_epochs < 1
                    or len(fold.inner_best_epochs) != inner_folds
                    or type(fold.selected_epochs) is not int
                    or not 1 <= fold.selected_epochs <= max_epochs
                    or any(
                        type(epoch) is not int or not 1 <= epoch <= max_epochs
                        for epoch in fold.inner_best_epochs
                    )
                )
            )
        ):
            raise ValueError("Invalid or overlapping participant folds.")
        if is_baseline:
            _validate_nested_baseline_search(result, fold)
        else:
            _validate_nested_tuning(result, fold)
        held_out_subjects.update(test_subjects)
        metrics, matrix = evaluate_predictions(
            np.asarray(fold.y_true),
            np.asarray(fold.y_prob, dtype=np.float64),
        )
        if matrix != fold.confusion or any(
            not math.isclose(value, fold.metrics[name], abs_tol=1e-6)
            for name, value in metrics.items()
        ):
            raise ValueError("Fold metrics do not match saved predictions.")
    if held_out_subjects != all_subjects:
        raise ValueError("Outer test folds must cover every participant exactly once.")


def _validate_nested_baseline_search(
    result: NestedCVRunResult, fold: NestedCVFoldResult
) -> None:
    if not isinstance(fold.study, dict) or not isinstance(fold.parameters, dict):
        raise ValueError("Invalid baseline nested search metadata.")
    study = fold.study
    trials = study.get("trials")
    if (
        study.get("method") != "grid_search"
        or study.get("direction") != "maximize"
        or study.get("objective") != "mean_inner_roc_auc"
        or study.get("n_trials") != result.parameters["n_trials"]
        or not isinstance(trials, list)
        or len(trials) != result.parameters["n_trials"]
        or not all(isinstance(trial, dict) for trial in trials)
        or [trial.get("trial") for trial in trials] != list(range(len(trials)))
        or not all(
            isinstance(trial, dict)
            and isinstance(trial.get("parameters"), dict)
            and isinstance(trial.get("validation_score"), (int, float))
            and math.isfinite(trial["validation_score"])
            and 0 <= trial["validation_score"] <= 1
            for trial in trials
        )
    ):
        raise ValueError("Incomplete or invalid baseline nested search.")
    best = max(trials, key=lambda trial: trial["validation_score"])
    if (
        study.get("best_trial") != best["trial"]
        or study.get("best_validation_score") != best["validation_score"]
        or fold.parameters != best["parameters"]
    ):
        raise ValueError("Baseline parameters do not match the inner-CV winner.")


def _validate_nested_tuning(
    result: NestedCVRunResult, fold: NestedCVFoldResult
) -> None:
    if not isinstance(fold.study, dict) or not isinstance(fold.parameters, dict):
        raise ValueError("Invalid nested tuning metadata.")
    study = fold.study
    trials = study["trials"]
    if (
        study["method"] != "optuna"
        or study["direction"] != "minimize"
        or study["objective"] != "mean_minimum_inner_validation_loss"
        or not trials
        or study["n_trials"] != result.parameters["n_trials"]
        or [trial["trial"] for trial in trials] != list(range(study["n_trials"]))
        or not all(math.isfinite(trial["validation_loss"]) for trial in trials)
    ):
        raise ValueError("Incomplete or invalid nested tuning study.")
    best = min(trials, key=lambda trial: trial["validation_loss"])
    if (
        study["best_trial"] != best["trial"]
        or study["best_validation_loss"] != best["validation_loss"]
        or fold.inner_best_epochs != best["inner_best_epochs"]
        or fold.selected_epochs != math.ceil(median(fold.inner_best_epochs))
        or fold.parameters["epochs"] != fold.selected_epochs
        or any(
            fold.parameters[name] != best[name]
            for name in (
                "learning_rate",
                "dropout",
                "batch_size",
                "subsample_factor",
                "n_layers",
            )
        )
    ):
        raise ValueError(
            "Selected parameters or epochs do not match the winning trial."
        )
    factor = fold.parameters["subsample_factor"]
    samples = result.parameters["input_length"]
    if (
        type(factor) is not int
        or not 1 <= factor <= samples
        or fold.parameters["input_length"] != (samples + factor - 1) // factor
    ):
        raise ValueError("Invalid nested model input length.")
    if result.model == "1D CNN":
        expected = [
            min(best["base_filters"] * 2**index, 128)
            for index in range(len(fold.parameters["kernel_sizes"]))
        ]
        if list(fold.parameters["filters"]) != expected:
            raise ValueError("Selected filters do not match the winning trial.")
    elif fold.parameters["units"] != best["units"]:
        raise ValueError("Selected units do not match the winning trial.")
    fixed = _fixed_parameters(fold.parameters, result.model)
    for name in ("epochs", "random_state"):
        fixed.pop(name)
    if any(
        _canonical(value) != _canonical(result.parameters[name])
        for name, value in fixed.items()
    ):
        raise ValueError("Nested tuning changed fixed model settings.")


def load_runs(output_dir: Path) -> tuple[list[RunResult], list[str]]:
    """Read saved runs and report unreadable records instead of hiding them."""
    runs = []
    errors = []
    for path in sorted(output_dir.glob("*.json")):
        try:
            result = RunResult(**json.loads(path.read_text()))
            _validate_run(result)
            runs.append(result)
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    return sorted(runs, key=lambda run: run.created_at, reverse=True), errors


@dataclass
class TuningResult:
    """Reusable parameter selection, independent of any evaluated model run."""

    model: str
    dataset_id: str
    dataset_path: str
    parameters: dict[str, Any]
    conditions: dict[str, Any]
    study: dict[str, Any]
    schema_version: int = 1
    tuning_id: str = field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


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
    silently reuse stale parameters. Future nested validation must describe its
    own strategy and folds here; the Optuna search itself does not own splits.
    """
    model_file = {"1D CNN": "cnn.py", "LSTM": "lstm.py"}[model]
    digest = hashlib.sha256()
    for name in (
        model_file,
        "mil.py",
        "data.py",
        "config.py",
        "training.py",
        "split.py",
        "tuning.py",
    ):
        digest.update(name.encode())
        digest.update((Path(__file__).parent / "models" / name).read_bytes())
    digest.update(
        (
            Path(__file__).parent / "preprocessing" / "missing_values_clean.py"
        ).read_bytes()
    )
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


def _validate_tuning(result: TuningResult) -> None:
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
        expected = [
            min(best["base_filters"] * 2**i, 128)
            for i in range(len(result.parameters["kernel_sizes"]))
        ]
        if list(result.parameters["filters"]) != expected:
            raise ValueError("Selected filters do not match the winning trial.")
    elif result.parameters["units"] != best["units"]:
        raise ValueError("Selected units do not match the winning trial.")
    if _canonical(_fixed_parameters(result.parameters, result.model)) != _canonical(
        result.conditions["fixed_parameters"]
    ):
        raise ValueError("Selected parameters do not match the tuning conditions.")


def save_tuning(result: TuningResult, output_dir: Path) -> Path:
    """Save a standalone JSON artifact without overwriting an earlier study."""
    _validate_tuning(result)
    payload = json.dumps(asdict(result), indent=2, allow_nan=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.tuning_id}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return path


def load_tunings(output_dir: Path) -> tuple[list[TuningResult], list[str]]:
    results = []
    errors = []
    for path in sorted(output_dir.glob("*.json")):
        try:
            results.append(load_tuning(path))
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    return sorted(results, key=lambda result: result.created_at, reverse=True), errors


def load_tuning(path: Path) -> TuningResult:
    """Read and validate one saved tuning artifact."""
    result = TuningResult(**json.loads(path.read_text()))
    _validate_tuning(result)
    return result


def apply_tuning[Config: CNNConfig | LSTMConfig](
    result: TuningResult,
    *,
    config: Config,
    model: str,
    dataset_id: str,
    split: dict[str, list[int]],
) -> Config:
    """Reject incompatible artifacts before fitting or test-set evaluation."""
    _validate_tuning(result)
    if result.model != model or result.dataset_id != dataset_id:
        raise ValueError("Saved tuning requires the same model and dataset contents.")
    expected = tuning_conditions(config, model, split)
    changed = [
        key
        for key, value in expected.items()
        if _canonical(value) != _canonical(result.conditions[key])
    ]
    if changed:
        raise ValueError(
            f"Saved tuning cannot be reused; changed: {', '.join(changed)}."
        )
    parameters = dict(result.parameters)
    if isinstance(config, CNNConfig):
        for key in ("filters", "kernel_sizes"):
            parameters[key] = tuple(parameters[key])
    return replace(config, **parameters)


def run_cnn_experiment(
    input_dir: Path, parameters: dict[str, Any], *, tuning: TuningResult | None = None
) -> RunResult:
    """Run the CNN baseline while serializing shared Keras state."""
    from adhd_dlip.services.models.cnn import run_cnn
    from adhd_dlip.services.models.config import CNNConfig

    # Keras seeds and session state are shared across dashboard sessions.
    with _training_lock:
        _, result = run_cnn(input_dir, config=CNNConfig(**parameters), tuning=tuning)
    return result


def run_nested_cnn_experiment(
    input_dir: Path, parameters: dict[str, Any], *, n_trials: int = 10
) -> NestedCVRunResult:
    """Run nested participant-level CV for the CNN under the shared Keras lock."""
    from adhd_dlip.services.models.cnn import build_cnn
    from adhd_dlip.services.models.config import CNNConfig
    from adhd_dlip.services.models.nested_cv import run_nested_sequence_cv

    config = CNNConfig(
        **{
            name: value
            for name, value in parameters.items()
            if name not in {"outer_folds", "inner_folds"}
        }
    )
    with _training_lock:
        return run_nested_sequence_cv(
            input_dir,
            config=config,
            build_model=build_cnn,
            model_name="1D CNN",
            outer_folds=int(parameters["outer_folds"]),
            inner_folds=int(parameters["inner_folds"]),
            n_trials=n_trials,
        )


def run_nested_lstm_experiment(
    input_dir: Path, parameters: dict[str, Any], *, n_trials: int = 10
) -> NestedCVRunResult:
    """Run nested participant-level CV for the LSTM under the shared Keras lock."""
    from adhd_dlip.services.models.config import LSTMConfig
    from adhd_dlip.services.models.lstm import build_lstm
    from adhd_dlip.services.models.nested_cv import run_nested_sequence_cv

    config = LSTMConfig(
        **{
            name: value
            for name, value in parameters.items()
            if name not in {"outer_folds", "inner_folds"}
        }
    )
    with _training_lock:
        return run_nested_sequence_cv(
            input_dir,
            config=config,
            build_model=build_lstm,
            model_name="LSTM",
            outer_folds=int(parameters["outer_folds"]),
            inner_folds=int(parameters["inner_folds"]),
            n_trials=n_trials,
        )


def run_lstm_experiment(
    input_dir: Path, parameters: dict[str, Any], *, tuning: TuningResult | None = None
) -> RunResult:
    """Run the LSTM baseline under the same Keras lock as the CNN."""
    from adhd_dlip.services.models.config import LSTMConfig
    from adhd_dlip.services.models.lstm import run_lstm

    with _training_lock:
        _, result = run_lstm(input_dir, config=LSTMConfig(**parameters), tuning=tuning)
    return result


def run_cnn_tuning(
    input_dir: Path, parameters: dict[str, Any], *, n_trials: int
) -> TuningResult:
    from adhd_dlip.services.models.cnn import build_cnn
    from adhd_dlip.services.models.tuning import tune_sequence_model

    with _training_lock:
        return tune_sequence_model(
            input_dir,
            config=CNNConfig(**parameters),
            build_model=build_cnn,
            model_name="1D CNN",
            n_trials=n_trials,
        )


def run_lstm_tuning(
    input_dir: Path, parameters: dict[str, Any], *, n_trials: int
) -> TuningResult:
    from adhd_dlip.services.models.lstm import build_lstm
    from adhd_dlip.services.models.tuning import tune_sequence_model

    with _training_lock:
        return tune_sequence_model(
            input_dir,
            config=LSTMConfig(**parameters),
            build_model=build_lstm,
            model_name="LSTM",
            n_trials=n_trials,
        )
