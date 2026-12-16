"""Prepare cleaned trials and select participant inputs for Keras models."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from adhd_dlip.services.data.loading import load_trial_data
from adhd_dlip.services.data.preprocessing.transforms import (
    standardize_trials,
    subsample_trials,
)
from adhd_dlip.services.modeling.keras.config import ImageCNNConfig, KerasConfig


def validate_cleaned_data(input_dir: Path) -> None:
    """Require cleaning to preserve sampling and leave model transforms to training."""
    metadata = pq.read_schema(input_dir / "trials.parquet").metadata or {}
    settings = json.loads(metadata.get(b"adhd_dlip.preprocessing", b"{}"))
    if settings and (
        settings["subsampling"] != "none" or settings["standardization"] != "none"
    ):
        raise ValueError(
            "Model inputs require full-resolution cleaned data. "
            "Prepare the dataset with clean_dataset first."
        )


def prepare_sequence_inputs(
    X: NDArray[np.float32],
    subsample_factor: int,
    *,
    include_missingness_mask: bool = False,
) -> NDArray[np.float32]:
    """Average and z-score trials, optionally flag missing inputs, then zero-fill."""
    if subsample_factor > X.shape[1]:
        raise ValueError("Subsample factor cannot exceed the sequence length.")
    signals = subsample_trials(X[:, :, 0], factor=subsample_factor)
    signals = standardize_trials(signals)
    inputs: NDArray[np.float32] = np.nan_to_num(signals, nan=0.0).astype(np.float32)
    if include_missingness_mask:
        return np.stack((inputs, np.isnan(signals).astype(np.float32)), axis=-1)
    return inputs[..., np.newaxis]


def load_sequence_data(
    input_dir: Path = Path("data/cleaned"),
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Return sequence inputs, ADHD labels, and subject IDs from cleaned data.

    Follow signal_row to align signals with trial metadata. Preserve NaNs
    for candidate-specific averaging, convert signals to float32, and add the
    channel axis: (trials, samples, 1). Require binary labels, integer subject
    IDs that fit int64, and one label per subject. Leave source files unchanged.
    """
    validate_cleaned_data(input_dir)
    signals, trials = load_trial_data(
        input_dir, columns=["signal_row", "adhd_label", "subject_id"]
    )
    y = trials["adhd_label"].to_numpy().astype(np.int64)
    groups = trials["subject_id"].to_numpy().astype(np.int64)
    X = signals.astype(np.float32)
    if np.isinf(X).any() or np.isnan(X).all(axis=1).any():
        raise ValueError("Cleaned trials must contain observations and no infinities.")
    return X[..., np.newaxis], y, groups


def make_subject_bags(
    X: NDArray[np.float32],
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    subject_ids: NDArray[np.int64],
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.int64]]:
    """Pad selected participants' trials into bags and return a trial mask."""
    if (
        X.ndim != 3
        or y.ndim != 1
        or groups.ndim != 1
        or subject_ids.ndim != 1
        or not len(X)
        or y.shape != groups.shape
        or len(X) != len(y)
        or not len(subject_ids)
        or len(np.unique(subject_ids)) != len(subject_ids)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Participant bags require aligned non-empty trial data.")

    trial_indices = [np.flatnonzero(groups == subject) for subject in subject_ids]
    if any(not len(indices) for indices in trial_indices):
        raise ValueError("Every requested participant must have at least one trial.")

    max_trials = max(len(indices) for indices in trial_indices)
    bags = np.zeros(
        (len(subject_ids), max_trials, *X.shape[1:]),
        dtype=np.float32,
    )
    trial_mask = np.zeros((len(subject_ids), max_trials), dtype=np.bool_)
    subject_labels = np.empty(len(subject_ids), dtype=np.int64)
    for index, rows in enumerate(trial_indices):
        labels = np.unique(y[rows])
        if len(labels) != 1:
            raise ValueError(
                f"Participant {subject_ids[index]} has conflicting ADHD labels."
            )
        bags[index, : len(rows)] = X[rows]
        trial_mask[index, : len(rows)] = True
        subject_labels[index] = labels[0]

    return bags, trial_mask, subject_labels


type ModelInputs = NDArray[np.float32] | tuple[NDArray[np.float32], NDArray[np.bool_]]


def configure_input_shape[Config: KerasConfig](
    input_dir: Path, config: Config
) -> Config:
    """Infer raw sample length and, for image CNN, maximum participant trials."""
    from dataclasses import replace

    parameters = {"input_length": np.load(input_dir / "X.npy", mmap_mode="r").shape[1]}
    if isinstance(config, ImageCNNConfig):
        groups = pq.read_table(input_dir / "trials.parquet", columns=["subject_id"])[
            "subject_id"
        ].to_numpy()
        _, counts = np.unique(groups, return_counts=True)
        parameters["input_height"] = int(counts.max())
    return replace(config, **parameters)


def prepare_model_inputs(X: NDArray[Any], config: KerasConfig) -> NDArray[np.float32]:
    if isinstance(config, ImageCNNConfig):
        from adhd_dlip.services.modeling.keras.image_inputs import prepare_image_inputs

        return prepare_image_inputs(X, config)
    return prepare_sequence_inputs(
        X,
        config.subsample_factor,
        include_missingness_mask=config.include_missingness_mask,
    )


def select_participants(
    X: NDArray[np.float32],
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    subjects: NDArray[np.int64],
    config: KerasConfig,
) -> tuple[ModelInputs, NDArray[np.int64]]:
    bags, mask, labels = make_subject_bags(X, y, groups, subjects)
    if isinstance(config, ImageCNNConfig):
        from adhd_dlip.services.modeling.keras.image_inputs import (
            pad_participant_images,
        )

        return pad_participant_images(bags, mask, config), labels
    return (bags, mask), labels
