"""Render participant images without labels or identifiers."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from adhd_dlip.services.data import load_trial_data
from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id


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

    Columns retain sample positions. Colors use this participant's observed
    minimum and maximum; missing observations are gray. No averaging,
    standardization, time interpolation, or zero filling is applied.
    """
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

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
    minimum, maximum = float(np.nanmin(signals)), float(np.nanmax(signals))
    width, height = 1000, max(450, len(signals))
    cmap_name, missing_color = "viridis", "#dedede"
    color_map = colormaps[cmap_name].copy()
    color_map.set_bad(missing_color)
    figure = Figure(figsize=(width / 100, height / 100), dpi=100)
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_axis_off()
    axes.imshow(
        np.ma.masked_invalid(signals),
        aspect="auto",
        origin="upper",
        interpolation="nearest",
        cmap=color_map,
        vmin=minimum,
        vmax=maximum,
    )
    buffer = BytesIO()
    figure.savefig(buffer, format="png", bbox_inches=None, pad_inches=0)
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
            "aggregation": "none",
            "annotations": False,
            "trial_order": "metadata",
            "colormap": cmap_name,
            "missing_color": missing_color,
            "value_range": [minimum, maximum],
            "size": [width, height],
            "interpolation": "nearest",
        },
    )
