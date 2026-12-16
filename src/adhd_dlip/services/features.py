"""Prepare data for hand-engineered feature extraction."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from adhd_dlip.features import extract_basic_features
from adhd_dlip.services.data.loading import load_trial_data
from adhd_dlip.services.data.preprocessing.cleaning import (
    interpolate_short_gaps,
)
from adhd_dlip.services.data.preprocessing.transforms import subsample_trials
from adhd_dlip.services.data.provenance import (
    SOURCE_ID_KEY,
    dataset_fingerprint,
    read_source_id,
)

FEATURE_DATA_FILENAME = "features.parquet"
DEFAULT_FEATURE_DATASET_DIR = Path("data/feature_engineered")


def _prepare_feature_trials(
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

    # Average groups of 16 samples
    X = subsample_trials(X, factor=16)

    return X, keep


def extract_feature_dataset(
    input_dir: Path = Path("data/prepared"),
    *,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Extract hand-engineered features for all retained trials."""

    # Load pupil signals and trial metadata
    input_id = dataset_fingerprint(input_dir)
    source_id = read_source_id(input_dir / "trials.parquet") or input_id
    X, metadata = load_trial_data(input_dir)
    trials = metadata.to_pandas()

    # Preprocess pupil signals
    X_clean, keep = _prepare_feature_trials(X)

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

        try:
            features = extract_basic_features(trial, time_ms)
        except ValueError as error:
            raise ValueError(
                f"Feature extraction failed for subject {metadata['subject_id']}, "
                f"signal row {metadata['signal_row']}: {error}"
            ) from error

        # Attach participant and trial identifiers
        features["subject_id"] = int(metadata["subject_id"])
        features["adhd_label"] = int(metadata["adhd_label"])
        features["signal_row"] = int(metadata["signal_row"])

        feature_records.append(features)
        completed = i + 1
        if progress_callback is not None and (
            completed % 25 == 0 or completed == len(X_clean)
        ):
            progress_callback(completed, len(X_clean))

    if dataset_fingerprint(input_dir) != input_id:
        raise ValueError("Source dataset files changed during extraction; run again.")
    result = pd.DataFrame(feature_records)
    result.attrs["source_id"] = source_id
    return result


def prepare_feature_dataset(
    input_dir: Path = Path("data/prepared"),
    output_dir: Path = DEFAULT_FEATURE_DATASET_DIR,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """Extract and save hand-engineered features separately from pupil signals."""
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Feature output must be separate from the pupil-signal data.")

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_data = extract_feature_dataset(
        input_dir,
        progress_callback=progress_callback,
    )
    output_path = output_dir / FEATURE_DATA_FILENAME
    table = pa.Table.from_pandas(feature_data, preserve_index=False)
    source_id = feature_data.attrs.get("source_id")
    if source_id is not None:
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), SOURCE_ID_KEY: source_id.encode()}
        )
    pq.write_table(table, output_path)
    return output_path


def load_feature_dataset(
    input_dir: Path = DEFAULT_FEATURE_DATASET_DIR,
) -> pd.DataFrame:
    """Load a previously prepared hand-engineered feature dataset."""
    feature_path = input_dir / FEATURE_DATA_FILENAME
    if not feature_path.is_file():
        raise FileNotFoundError(
            f"Hand-engineered features not found at {feature_path}. "
            "Prepare them with prepare_feature_dataset first."
        )
    result = pq.read_table(feature_path).to_pandas()
    source_id = read_source_id(feature_path)
    if source_id is not None:
        result.attrs["source_id"] = source_id
    return result


def summarize_feature_dataset(
    input_dir: Path = DEFAULT_FEATURE_DATASET_DIR,
) -> dict[str, int]:
    """Count participants, classes, trials, and features in a feature dataset."""
    data = load_feature_dataset(input_dir)
    labels = data.groupby("subject_id")["adhd_label"].first()
    features = data.drop(
        columns=[c for c in ("subject_id", "adhd_label", "signal_row") if c in data]
    )
    return {
        "Participants": int(labels.size),
        "ADHD participants": int((labels == 1).sum()),
        "Control participants": int((labels == 0).sum()),
        "Trials": len(data),
        "Features": features.shape[1],
        "Features with missing values": int(features.isna().any().sum()),
    }
