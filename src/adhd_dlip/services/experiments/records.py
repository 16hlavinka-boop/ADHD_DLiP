"""Shared experiment records and evaluation for comparable model runs."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median, stdev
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

from adhd_dlip.services.experiments.compatibility import _canonical
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    LSTMConfig,
    resolve_search_space,
    search_specification,
    validate_selection,
)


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
    histories: list[dict[str, Any]] = field(default_factory=list)
    """Per-epoch losses of each inner fit and the refit (``inner_fold`` is None)."""


@dataclass
class NestedCVRunResult:
    """Nested participant-level cross-validation results for one model."""

    model: str
    dataset_id: str
    dataset_path: str
    parameters: dict[str, Any]
    folds: list[NestedCVFoldResult]
    versions: dict[str, str]
    source_id: str | None = None
    implementation_id: str | None = None
    evaluation_unit: str = "participant"
    threshold: float = 0.5
    schema_version: int = 1
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def source_key(self) -> str:
        """Group runs evaluated on the same source data, participants, and labels."""
        labels = sorted(
            {
                (subject, label)
                for fold in self.folds
                for subject, label in zip(fold.test_subjects, fold.y_true, strict=True)
            }
        )
        protocol = [
            self.source_id or self.dataset_id,
            labels,
            self.evaluation_unit,
            self.threshold,
        ]
        return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()

    @property
    def comparison_key(self) -> str:
        """Identify runs whose dataset and outer participant folds both match."""
        folds = [
            {
                "fold": fold.outer_fold,
                "test": sorted(fold.test_subjects),
                "labels": sorted(zip(fold.test_subjects, fold.y_true, strict=True)),
            }
            for fold in sorted(self.folds, key=lambda value: value.outer_fold)
        ]
        protocol = [
            self.source_id or self.dataset_id,
            folds,
            self.evaluation_unit,
            self.threshold,
        ]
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


def save_nested_cv_run(result: NestedCVRunResult, output_dir: Path) -> Path:
    """Save a nested-CV record with its per-fold predictions and studies."""
    payload = record_json(result)
    nested_dir = output_dir / "nested-cv"
    nested_dir.mkdir(parents=True, exist_ok=True)
    path = nested_dir / f"{result.run_id}.json"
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
    if not is_baseline and (
        not isinstance(result.implementation_id, str)
        or len(result.implementation_id) != 64
        or any(
            character not in "0123456789abcdef"
            for character in result.implementation_id
        )
    ):
        raise ValueError("Invalid training implementation fingerprint.")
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
        if not isinstance(fold.histories, list) or not all(
            isinstance(history, dict)
            and isinstance(history.get("loss"), list)
            and isinstance(history.get("val_loss"), list)
            for history in fold.histories
        ):
            raise ValueError("Invalid loss histories.")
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
    config_type = {"1D CNN": CNNConfig, "LSTM": LSTMConfig}[result.model]
    config = config_type(
        **{field.name: result.parameters[field.name] for field in fields(config_type)}
    )
    space = resolve_search_space(config, result.parameters["search_space"])
    outer_index = fold.outer_fold - 1
    specification = search_specification(
        replace(config, random_state=(config.random_state + outer_index) % 2**32),
        space,
    )
    if _canonical(fold.study["specification"]) != _canonical(specification):
        raise ValueError("Fold search specification does not match the run settings.")
    best = validate_selection(
        fold.parameters,
        fold.study,
        result.model,
        config.input_length,
        overrides={
            "epochs": fold.selected_epochs,
            "random_state": (
                config.random_state
                + (outer_index + 1) * result.parameters["inner_folds"]
            )
            % 2**32,
        },
    )
    if (
        fold.study["objective"] != "mean_minimum_inner_validation_loss"
        or fold.study["n_trials"] != result.parameters["n_trials"]
        or fold.inner_best_epochs != best["inner_best_epochs"]
        or fold.selected_epochs != math.ceil(median(fold.inner_best_epochs))
    ):
        raise ValueError("Selected epochs or search budget do not match the study.")


def record_json(result: NestedCVRunResult) -> str:
    """Validate and serialize an experiment record for storage or download."""
    _validate_nested_cv_run(result)
    return json.dumps(asdict(result), indent=2, allow_nan=False)
