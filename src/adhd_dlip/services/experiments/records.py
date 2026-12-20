"""Shared experiment records and evaluation for comparable model runs."""

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any
from uuid import uuid4

import numpy as np

from adhd_dlip.services.experiments.compatibility import _canonical
from adhd_dlip.services.experiments.evaluation import (
    evaluate_predictions as evaluate_predictions,
)
from adhd_dlip.services.experiments.evaluation import (
    evaluation_keys,
    summarize_metrics,
)
from adhd_dlip.services.modeling.keras.config import (
    MODEL_CONFIGS,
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
    """Per-epoch losses of each inner fit and the first refit (no ``inner_fold``)."""
    refit_probs: list[list[float]] = field(default_factory=list)
    """Each network refit's own predictions; ``y_prob`` is their mean."""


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
    def grid_search(self) -> bool:
        """Baselines and TimEE compare a grid by inner ROC-AUC; networks are trained."""
        return self.parameters.get("model_family") in {"baseline", "timee"}

    @property
    def source_key(self) -> str:
        """Group runs evaluated on the same source data, participants, and labels."""
        return self._evaluation_keys()[0]

    @property
    def comparison_key(self) -> str:
        """Identify runs whose dataset and outer participant folds both match."""
        return self._evaluation_keys()[1]

    def _evaluation_keys(self) -> tuple[str, str]:
        return evaluation_keys(
            self.source_id or self.dataset_id,
            [(fold.outer_fold, fold.test_subjects, fold.y_true) for fold in self.folds],
            self.evaluation_unit,
            self.threshold,
        )

    @property
    def metrics_summary(self) -> dict[str, tuple[float, float]]:
        """Return the mean and sample standard deviation across outer folds."""
        return summarize_metrics([fold.metrics for fold in self.folds])


def save_nested_cv_run(result: NestedCVRunResult, output_dir: Path) -> Path:
    """Save a nested-CV record with its per-fold predictions and studies."""
    payload = record_json(result)
    nested_dir = output_dir / "nested-cv"
    nested_dir.mkdir(parents=True, exist_ok=True)
    path = nested_dir / f"{result.run_id}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return path


def load_nested_cv_run(path: Path) -> NestedCVRunResult:
    """Load and validate one nested-CV record."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["folds"] = [NestedCVFoldResult(**fold) for fold in payload["folds"]]
    result = NestedCVRunResult(**payload)
    _validate_nested_cv_run(result)
    return result


def load_nested_cv_runs(
    output_dir: Path,
) -> tuple[list[NestedCVRunResult], list[str]]:
    """Load nested-CV records and report unreadable files."""
    nested_dir = output_dir / "nested-cv"
    runs = []
    errors = []
    for path in sorted(nested_dir.glob("*.json")):
        try:
            runs.append(load_nested_cv_run(path))
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    return sorted(runs, key=lambda run: run.created_at, reverse=True), errors


def _validate_nested_cv_run(result: NestedCVRunResult) -> None:
    if result.schema_version != 1 or result.evaluation_unit != "participant":
        raise ValueError("Unsupported nested-CV result format.")
    if result.threshold != 0.5:
        raise ValueError("Unsupported nested-CV prediction threshold.")
    if not result.grid_search and (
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
            result.parameters.get("model_family") == "baseline"
            and result.parameters.get("classifier")
            not in {
                "naive_bayes",
                "logistic_regression",
                "support_vector_machine",
            }
        )
        or (
            not result.grid_search
            and (not isinstance(max_epochs, int) or max_epochs < 1)
        )
    ):
        raise ValueError("Invalid nested-CV parameters.")

    if {"workers", "threads_per_worker"} & result.parameters.keys():
        workers = result.parameters.get("workers")
        threads = result.parameters.get("threads_per_worker")
        if (
            type(workers) is not int
            or not 1 <= workers <= outer_folds
            or "threads_per_worker" not in result.parameters
            or (workers == 1 and threads is not None)
            or (workers > 1 and (type(threads) is not int or threads < 1))
        ):
            raise ValueError("Invalid outer-fold worker settings.")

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
            or (
                result.grid_search
                and (fold.inner_best_epochs or fold.selected_epochs != 0)
            )
            or (
                not result.grid_search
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
        if fold.refit_probs and not (
            len(fold.refit_probs) == result.parameters["refits"]
            and np.allclose(np.mean(fold.refit_probs, axis=0), fold.y_prob, atol=1e-6)
        ):
            raise ValueError("Predictions must average the saved refits.")
        if result.grid_search:
            _validate_grid_search(result, fold)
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


def _validate_grid_search(result: NestedCVRunResult, fold: NestedCVFoldResult) -> None:
    if not isinstance(fold.study, dict) or not isinstance(fold.parameters, dict):
        raise ValueError("Invalid grid search metadata.")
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
        raise ValueError("Incomplete or invalid grid search.")
    best = max(trials, key=lambda trial: trial["validation_score"])
    if (
        study.get("best_trial") != best["trial"]
        or study.get("best_validation_score") != best["validation_score"]
        or fold.parameters != best["parameters"]
    ):
        raise ValueError("Selected parameters do not match the inner-CV winner.")


def _validate_nested_tuning(
    result: NestedCVRunResult, fold: NestedCVFoldResult
) -> None:
    if not isinstance(fold.study, dict) or not isinstance(fold.parameters, dict):
        raise ValueError("Invalid nested tuning metadata.")
    config_type = MODEL_CONFIGS[result.model]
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
