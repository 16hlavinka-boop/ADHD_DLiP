"""Participant-level evaluation shared by fitted models and API responses."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, stdev
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def evaluate_predictions(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.floating[Any]],
    *,
    allow_abstentions: bool = False,
) -> tuple[dict[str, float], list[list[int]]]:
    """Score at 0.5; optional NaNs count as failures and suppress ROC-AUC.

    Confusion rows are actual groups 0/1, columns predicted groups 0/1, with
    an additional unanswered column when any scores are missing.
    """
    answered = np.isfinite(y_prob)
    if (
        y_prob.ndim != 1
        or y_true.shape != y_prob.shape
        or not np.array_equal(np.unique(y_true), [0, 1])
        or np.isinf(y_prob).any()
        or (not allow_abstentions and not answered.all())
        or not ((y_prob[answered] >= 0) & (y_prob[answered] <= 1)).all()
    ):
        raise ValueError("Evaluation requires both classes and valid probabilities.")
    predicted = np.where(answered, (y_prob >= 0.5).astype(int), -1)
    metrics = {
        "Accuracy": float(accuracy_score(y_true, predicted)),
        "Balanced accuracy": float(
            np.mean([np.mean(predicted[y_true == label] == label) for label in (0, 1)])
        ),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)) if answered.all() else math.nan,
    }
    labels = [0, 1] if answered.all() else [0, 1, -1]
    matrix: list[list[int]] = confusion_matrix(y_true, predicted, labels=labels)[
        :2
    ].tolist()
    return metrics, matrix


def evaluation_keys(
    data_id: str,
    folds: Sequence[tuple[int, Sequence[int], Sequence[int]]],
    evaluation_unit: str = "participant",
    threshold: float = 0.5,
) -> tuple[str, str]:
    """Identify the same source/cohort, and the same outer-fold assignments."""
    labels = sorted(
        {
            (subject, label)
            for _, subjects, truth in folds
            for subject, label in zip(subjects, truth, strict=True)
        }
    )
    partitions = [
        {
            "fold": number,
            "test": sorted(subjects),
            "labels": sorted(zip(subjects, truth, strict=True)),
        }
        for number, subjects, truth in sorted(folds)
    ]
    keys = [
        hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        for protocol in (
            [data_id, labels, evaluation_unit, threshold],
            [data_id, partitions, evaluation_unit, threshold],
        )
    ]
    return keys[0], keys[1]


def summarize_metrics(
    metrics: Sequence[dict[str, float]],
) -> dict[str, tuple[float, float]]:
    """Fold means and sample SDs; an unavailable fold makes a metric unavailable."""
    summary = {}
    for name in ("Accuracy", "Balanced accuracy", "ROC-AUC"):
        values = [fold[name] for fold in metrics]
        summary[name] = (
            (mean(values), stdev(values))
            if all(math.isfinite(value) for value in values)
            else (math.nan, math.nan)
        )
    return summary


@dataclass
class EvaluationFold:
    """Held-out predictions without invented training or inner-search fields."""

    outer_fold: int
    train_subjects: list[int]
    test_subjects: list[int]
    y_true: list[int]
    y_prob: list[float | None]
    metrics: dict[str, float]


@dataclass
class EvaluationRun:
    """A complete outer-fold API evaluation derived from saved provider records."""

    model: str
    run_id: str
    created_at: str
    dataset_id: str
    dataset_path: str
    source_id: str | None
    parameters: dict[str, Any]
    folds: list[EvaluationFold]
    evaluation_unit: str = "participant"
    threshold: float = 0.5

    @property
    def source_key(self) -> str:
        return self._keys()[0]

    @property
    def comparison_key(self) -> str:
        return self._keys()[1]

    def _keys(self) -> tuple[str, str]:
        return evaluation_keys(
            self.source_id or self.dataset_id,
            [(fold.outer_fold, fold.test_subjects, fold.y_true) for fold in self.folds],
            self.evaluation_unit,
            self.threshold,
        )

    @property
    def metrics_summary(self) -> dict[str, tuple[float, float]]:
        return summarize_metrics([fold.metrics for fold in self.folds])
