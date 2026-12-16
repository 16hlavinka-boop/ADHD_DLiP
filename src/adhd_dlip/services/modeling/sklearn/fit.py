"""Baseline classifiers for participant-level hand-engineered pupil features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from adhd_dlip.services.experiments.records import (
    evaluate_predictions,
)
from adhd_dlip.services.features import (
    DEFAULT_FEATURE_DATASET_DIR,
    load_feature_dataset,
)
from adhd_dlip.services.modeling.config import DEFAULT_RANDOM_STATE
from adhd_dlip.services.modeling.sklearn.config import (
    BASELINE_CLASSIFIERS,
    validate_classifiers,
)
from adhd_dlip.services.modeling.sklearn.inputs import (
    BaselineData,
    prepare_baseline_data,
)
from adhd_dlip.services.modeling.sklearn.models.estimators import build_baseline


@dataclass
class BaselineResult:
    """Fitted baseline model and participant-level holdout results."""

    model: str
    estimator: Pipeline | CalibratedClassifierCV
    metrics: dict[str, float]
    confusion: list[list[int]]
    split: dict[str, list[int]]
    y_true: list[int]
    y_prob: list[float]
    evaluation_ids: list[int]
    source_id: str | None = None


def _fit_prepared_baseline(
    data: BaselineData,
    estimator: Pipeline | CalibratedClassifierCV,
    model_name: str,
) -> BaselineResult:
    """Fit one classifier against an already prepared shared participant split."""
    estimator.fit(data.X_train, data.y_train)
    y_prob = positive_class_probabilities(estimator, data.X_test)
    metrics, confusion = evaluate_predictions(data.y_test, y_prob)

    return BaselineResult(
        model=model_name,
        estimator=estimator,
        metrics=metrics,
        confusion=confusion,
        split=data.split,
        y_true=data.y_test.tolist(),
        y_prob=y_prob.tolist(),
        evaluation_ids=data.evaluation_ids,
        source_id=data.source_id,
    )


def run_baseline_models(
    input_dir: Path = DEFAULT_FEATURE_DATASET_DIR,
    *,
    classifiers: tuple[str, ...] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, BaselineResult]:
    """Load prepared features and evaluate the selected baseline classifiers."""
    selected = validate_classifiers(classifiers)
    feature_data = load_feature_dataset(input_dir)
    data = prepare_baseline_data(feature_data, random_state)
    results: dict[str, BaselineResult] = {}
    for key in selected:
        model_name = BASELINE_CLASSIFIERS[key]
        estimator = build_baseline(key, {}, random_state, data.y_train)
        results[key] = _fit_prepared_baseline(
            data,
            estimator,
            model_name,
        )
    return results


def positive_class_probabilities(
    estimator: Pipeline | CalibratedClassifierCV,
    X: NDArray[np.float64],
) -> NDArray[np.float64]:
    probabilities = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    positive_class = int(np.flatnonzero(estimator.classes_ == 1)[0])
    return probabilities[:, positive_class]
