"""Render participant images without labels or identifiers."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from adhd_dlip.services.data import load_trial_data
from adhd_dlip.services.data.preprocessing.transforms import subsample_trials
from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id
from adhd_dlip.services.modeling.api.config import (
    HEATMAP_BIN_SIZE,
    HEATMAP_RANGE,
    HEATMAP_ROW_HEIGHT,
)


@dataclass(frozen=True)
class ParticipantImage:
    """The exact PNG to preview and send, with local-only provenance."""

    png: bytes
    dataset_id: str
    source_id: str | None
    subject_id: int
    n_trials: int
    representation: dict[str, Any]

    @property
    def image_id(self) -> str:
        return hashlib.sha256(self.png).hexdigest()


def available_participants(input_dir: Path) -> list[int]:
    """List participant identifiers without loading signal arrays."""
    table = pq.read_table(input_dir / "trials.parquet", columns=["subject_id"])
    return sorted(set(table["subject_id"].to_pylist()))


def prepare_participant_image(input_dir: Path, subject_id: int) -> ParticipantImage:
    """Render separate trials as an annotation-free heatmap in metadata order.

    Consecutive samples are averaged within each trial using the shared binning
    transform. Each trial is repeated vertically for visibility, without blending
    trials. Colors use the shared fixed z-score range; missing bins are gray.
    No standardization, time interpolation, or zero filling is applied.
    """
    from matplotlib import colormaps
    from matplotlib.image import imsave

    fingerprint = dataset_fingerprint(input_dir)
    signals, metadata = load_trial_data(
        input_dir, columns=["signal_row", "adhd_label", "subject_id"]
    )
    selected = metadata["subject_id"].to_numpy() == subject_id
    signals = signals[selected]
    if not len(signals):
        raise ValueError("The selected participant has no trials.")
    if np.isinf(signals).any():
        raise ValueError("Pupil signals must not contain infinities.")
    if not np.isfinite(signals).any():
        raise ValueError("The selected participant has no observed samples.")
    signals = subsample_trials(signals, factor=HEATMAP_BIN_SIZE)
    minimum, maximum = HEATMAP_RANGE
    saturation_fraction = float(
        np.count_nonzero((signals < minimum) | (signals > maximum))
        / np.count_nonzero(np.isfinite(signals))
    )
    height, width = len(signals) * HEATMAP_ROW_HEIGHT, signals.shape[1]
    cmap_name, missing_color = "viridis", "#dedede"
    color_map = colormaps[cmap_name].copy()
    color_map.set_bad(missing_color)
    buffer = BytesIO()
    imsave(
        buffer,
        np.ma.masked_invalid(np.repeat(signals, HEATMAP_ROW_HEIGHT, axis=0)),
        origin="upper",
        cmap=color_map,
        vmin=minimum,
        vmax=maximum,
        format="png",
    )
    source_id = read_source_id(input_dir / "trials.parquet")
    if dataset_fingerprint(input_dir) != fingerprint:
        raise ValueError("Dataset changed while preparing the image; try again.")
    return ParticipantImage(
        png=buffer.getvalue(),
        dataset_id=fingerprint,
        source_id=source_id,
        subject_id=int(subject_id),
        n_trials=len(signals),
        representation={
            "type": "trial_heatmap",
            "aggregation": "mean_within_trial",
            "temporal_bin_size": HEATMAP_BIN_SIZE,
            "row_height_px": HEATMAP_ROW_HEIGHT,
            "annotations": False,
            "trial_order": "metadata",
            "colormap": cmap_name,
            "missing_color": missing_color,
            "value_range": [minimum, maximum],
            "saturation_fraction": saturation_fraction,
            "size": [width, height],
            "interpolation": "none",
        },
    )
