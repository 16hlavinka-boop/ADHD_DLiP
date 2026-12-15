"""Prepare data for hand-engineered feature extraction."""

from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq
from numpy.typing import NDArray

from adhd_dlip.services.models.features import extract_basic_features
from adhd_dlip.services.preprocessing.missing_values_clean import (
    interpolate_short_gaps,
    subsample_trials,
)


def prepare_feature_data(
    X: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Prepare pupil trials for feature extraction."""

    # Calculate proportion of missing values per trial
    missing_fraction = np.mean(np.isnan(X), axis=1)

    # Exclude trials with more than 80% missing values
    keep = missing_fraction <= 0.8
    X = X[keep]

    # Interpolate short missing gaps
    X = interpolate_short_gaps(X, max_gap=500)

    # Downsample from 8000 to 500 timestamps
    X = subsample_trials(X, factor=16)

    return X, keep


def extract_feature_dataset(
    input_dir: Path = Path("data/prepared"),
) -> pd.DataFrame:
    """Extract hand-engineered features for all retained trials."""

    # Load pupil signals and trial metadata
    X = np.load(input_dir / "X.npy")
    trials = pq.read_table(input_dir / "trials.parquet").to_pandas()

    # Align pupil signals with metadata
    rows = trials["signal_row"].to_numpy(dtype=np.int64)
    X = X[rows]

    # Preprocess pupil signals
    X_clean, keep = prepare_feature_data(X)

    # Retain metadata for the same trials
    trials = trials.loc[keep].reset_index(drop=True)

    feature_records = []

    # Extract features for each retained trial
    for i, trial in enumerate(X_clean):
        metadata = trials.iloc[i]

        # Convert timestamps to relative time
        time_ms = np.asarray(metadata["time_ms"], dtype=np.float64)
        time_ms = time_ms - time_ms[0]

        # Downsample timestamps consistently with pupil signals
        time_ms = subsample_trials(time_ms[np.newaxis, :], factor=16)[0]

        # Extract the 22 features
        try:
            features = extract_basic_features(trial, time_ms)
        except ValueError:
            print("Problematic trial:", i)
            print("Signal row:", metadata["signal_row"])
            print("Subject ID:", metadata["subject_id"])
            print("Signal shape:", trial.shape)
            print("Timestamp shape:", time_ms.shape)
            print("First timestamps:", time_ms[:10])
            print("Last timestamps:", time_ms[-10:])
            print("Minimum timestamp:", np.nanmin(time_ms))
            print("Maximum timestamp:", np.nanmax(time_ms))
            print("Missing timestamps:", np.isnan(time_ms).sum())
            raise
        # Attach participant and trial identifiers
        features["subject_id"] = int(metadata["subject_id"])
        features["adhd_label"] = int(metadata["adhd_label"])
        features["signal_row"] = int(metadata["signal_row"])

        feature_records.append(features)

    return pd.DataFrame(feature_records)


if __name__ == "__main__":
    features = extract_feature_dataset()

    print("Feature dataset shape:", features.shape)
    print("Number of participants:", features["subject_id"].nunique())

    print("\nFirst five rows:")
    print(features.head())

    print("\nMissing values per column:")
    print(features.isna().sum())

    # Save the extracted features as a CSV file
    features.to_csv("data/processed/hand_engineered_features.csv", index=False)

    print("\nFeatures saved successfully.")
