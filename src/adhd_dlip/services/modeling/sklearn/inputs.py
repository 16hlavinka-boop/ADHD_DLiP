"""Aggregate trial features and prepare participant-level model inputs."""

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray


def aggregate_feature_data(
    feature_data: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Validate trial features and average them to one row per participant."""
    required_columns = {"subject_id", "adhd_label"}
    if feature_data.empty or not required_columns.issubset(feature_data.columns):
        raise ValueError("Feature data must include subject_id and adhd_label.")
    if feature_data[["subject_id", "adhd_label"]].isna().any().any():
        raise ValueError("Feature metadata cannot contain missing values.")
    if not feature_data["adhd_label"].isin([0, 1]).all():
        raise ValueError("ADHD labels must be binary values 0 or 1.")
    if (feature_data.groupby("subject_id")["adhd_label"].nunique() != 1).any():
        raise ValueError("Each participant must have exactly one ADHD label.")

    metadata_columns = {"subject_id", "adhd_label", "signal_row"}
    feature_columns = [
        column for column in feature_data.columns if column not in metadata_columns
    ]
    if not feature_columns or not all(
        pd.api.types.is_numeric_dtype(feature_data[column])
        for column in feature_columns
    ):
        raise ValueError("Feature data must contain numeric feature columns.")

    grouped = feature_data.groupby("subject_id", sort=True)
    X_frame = grouped[feature_columns].mean().replace([np.inf, -np.inf], np.nan)
    labels = grouped["adhd_label"].first()
    groups = X_frame.index.to_numpy(dtype=np.int64)
    y = labels.to_numpy(dtype=np.int64)
    X = X_frame.to_numpy(dtype=np.float64)

    if not np.isfinite(X).any():
        raise ValueError("Feature data contains no finite feature values.")
    return X, y, groups
