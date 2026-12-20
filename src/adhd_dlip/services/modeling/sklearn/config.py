"""Classical classifier names, default grids, and selection validation."""

from typing import Any

BASELINE_CLASSIFIERS = {
    "naive_bayes": "Gaussian Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "support_vector_machine": "Support Vector Machine",
}

type BaselineGrid = dict[str, tuple[Any, ...] | list[Any]]

DEFAULT_BASELINE_GRIDS: dict[str, BaselineGrid] = {
    "naive_bayes": {
        "var_smoothing": (1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 0.01, 0.1, 1.0, 10.0)
    },
    "logistic_regression": {"C": (1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0)},
    "support_vector_machine": {
        "C": (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
        "kernel": ("linear", "rbf"),
        "gamma": ("scale",),
        "class_weight": (None, "balanced"),
    },
}


def validate_classifiers(classifiers: tuple[str, ...] | None) -> tuple[str, ...]:
    selected = tuple(BASELINE_CLASSIFIERS) if classifiers is None else classifiers
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(classifier not in BASELINE_CLASSIFIERS for classifier in selected)
    ):
        raise ValueError("Select one or more supported baseline classifiers.")
    return selected
