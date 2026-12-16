"""Prediction helpers for fitted participant-level baseline classifiers."""

import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline


def positive_class_probabilities(
    estimator: Pipeline | CalibratedClassifierCV,
    X: NDArray[np.float64],
) -> NDArray[np.float64]:
    probabilities = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    positive_class = int(np.flatnonzero(estimator.classes_ == 1)[0])
    return probabilities[:, positive_class]
