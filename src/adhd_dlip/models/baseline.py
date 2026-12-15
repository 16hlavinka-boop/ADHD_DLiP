"""Classical classifier definitions and their small parameter grids."""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASELINE_CLASSIFIERS = {
    "naive_bayes": "Gaussian Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "support_vector_machine": "Support Vector Machine",
}

type BaselineGrid = dict[str, tuple[Any, ...] | list[Any]]

DEFAULT_BASELINE_GRIDS: dict[str, BaselineGrid] = {
    "naive_bayes": {"var_smoothing": (1e-11, 1e-9, 1e-7, 1e-5)},
    "logistic_regression": {"C": (0.01, 0.1, 1.0, 10.0, 100.0)},
    "support_vector_machine": {"C": (0.1, 1.0, 10.0), "gamma": ("scale", "auto")},
}


def _make_pipeline(classifier: BaseEstimator) -> Pipeline:
    """Impute missing engineered features and scale them before classification."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        classifier,
    )


def baseline_search_space(
    classifier: str, *, grid: BaselineGrid | None = None
) -> list[dict[str, Any]]:
    """Expand a classifier's default grid or an explicit library override."""
    if classifier not in DEFAULT_BASELINE_GRIDS:
        raise ValueError(f"Unknown baseline classifier: {classifier}")
    return list(
        ParameterGrid(DEFAULT_BASELINE_GRIDS[classifier] if grid is None else grid)
    )


def build_baseline(
    classifier: str,
    parameters: dict[str, Any],
    random_state: int,
    labels: NDArray[np.int64],
) -> Pipeline | CalibratedClassifierCV:
    if classifier == "naive_bayes":
        model: BaseEstimator = GaussianNB(**parameters)
    elif classifier == "logistic_regression":
        model = LogisticRegression(
            **{"max_iter": 1000, "random_state": random_state, **parameters}
        )
    elif classifier == "support_vector_machine":
        svm = SVC(**parameters)
        class_counts = np.bincount(labels, minlength=2)
        calibration_folds = min(5, int(np.min(class_counts)))
        if calibration_folds < 2:
            raise ValueError(
                "SVM calibration requires at least two training participants per class."
            )
        return CalibratedClassifierCV(_make_pipeline(svm), cv=calibration_folds)
    else:
        raise ValueError(f"Unknown baseline classifier: {classifier}")
    return _make_pipeline(model)
