"""Numeric participant heatmaps with explicit missing-data and padding masks."""

import numpy as np
from numpy.typing import NDArray

from adhd_dlip.services.data.heatmaps import HEATMAP_RANGE, prepare_pupil_heatmap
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


def pad_participant_images(
    bags: NDArray[np.float32], mask: NDArray[np.bool_], config: ImageCNNConfig
) -> NDArray[np.float32]:
    """Pad the trial axis to the dataset's maximum, marking padded rows missing."""
    if bags.shape[1] > config.input_height:
        raise ValueError("Participant trials exceed the configured image height.")
    images = np.zeros(
        (len(bags), config.input_height, bags.shape[2], 2), dtype=np.float32
    )
    images[..., 1] = 1
    images[:, : bags.shape[1]] = bags
    images[:, : bags.shape[1], :, 1] = np.where(mask[:, :, None], bags[..., 1], 1)
    return images
