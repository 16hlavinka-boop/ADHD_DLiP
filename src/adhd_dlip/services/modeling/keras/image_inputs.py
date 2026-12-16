"""Numeric participant heatmaps with explicit missing-data and padding masks."""

import numpy as np
from numpy.typing import NDArray

from adhd_dlip.services.data.heatmaps import (
    HEATMAP_RANGE,
    prepare_pupil_heatmap,
    trial_row_order,
)
from adhd_dlip.services.modeling.keras.config import ImageCNNConfig


def prepare_image_inputs(
    X: NDArray[np.float32], config: ImageCNNConfig
) -> NDArray[np.float32]:
    """Bin samples within each trial, clip to the heatmap scale, and mark gaps.

    Observed pupil z-scores are clipped to [-4, 4] and divided by 4, with no
    per-participant standardization. Missing bins use zero and mask=1.
    """
    heatmap = prepare_pupil_heatmap(X[:, :, 0], factor=config.subsample_factor)
    values = np.nan_to_num(heatmap.values, nan=0.0) / HEATMAP_RANGE[1]
    return np.stack((values, heatmap.missing), axis=-1).astype(np.float32)


def make_participant_images(
    X: NDArray[np.float32],
    rows: list[NDArray[np.intp]],
    subjects: NDArray[np.int64],
    config: ImageCNNConfig,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Allocate the final participant tensor once, with explicit valid-trial rows."""
    if X.ndim != 3 or X.shape[-1] != 2:
        raise ValueError("Image trials require value and missingness channels.")
    if any(len(indices) > config.input_height for indices in rows):
        raise ValueError("Participant trials exceed the configured image capacity.")
    images = np.zeros((len(rows), config.input_height, X.shape[1], 2), dtype=np.float32)
    images[..., 1] = 1
    trial_mask = np.zeros((len(rows), config.input_height), dtype=np.bool_)
    for index, (indices, subject) in enumerate(zip(rows, subjects, strict=True)):
        order = trial_row_order(len(indices), int(subject))
        images[index, : len(indices)] = X[indices[order]]
        trial_mask[index, : len(indices)] = True
    return images, trial_mask
