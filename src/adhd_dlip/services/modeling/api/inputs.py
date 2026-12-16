"""Render participant images without labels or identifiers."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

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

    @property
    def image_id(self) -> str:
        return hashlib.sha256(self.png).hexdigest()


def available_participants(input_dir: Path) -> list[int]:
    """List participant identifiers without loading signal arrays."""
    table = pq.read_table(input_dir / "trials.parquet", columns=["subject_id"])
    return sorted(set(table["subject_id"].to_pylist()))


def prepare_participant_image(input_dir: Path, subject_id: int) -> ParticipantImage:
    """Average finite observations at each original sample position and render PNG.

    No time interpolation, standardization, or zero filling is applied. Sample
    positions with no observations remain gaps. Diagnosis and participant IDs
    are excluded from the image. Dataset timestamps need not align across trials.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fingerprint = dataset_fingerprint(input_dir)
    signals, metadata = load_trial_data(input_dir)
    selected = metadata["subject_id"].to_numpy() == subject_id
    signals = signals[selected]
    if not len(signals):
        raise ValueError("The selected participant has no trials.")
    if np.isinf(signals).any():
        raise ValueError("Pupil signals must not contain infinities.")
    counts = np.isfinite(signals).sum(axis=0)
    if not counts.any():
        raise ValueError("The selected participant has no observed samples.")
    mean = np.full(signals.shape[1], np.nan)
    np.divide(np.nansum(signals, axis=0), counts, out=mean, where=counts > 0)
    figure = Figure(figsize=(10, 4.5), dpi=100, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(np.arange(len(mean)), mean, color="#2166ac", linewidth=1)
    axes.set(
        title="Mean pupil response across trials",
        xlabel="Sample position",
        ylabel="Pupil diameter (source units)",
    )
    axes.grid(alpha=0.2)
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    source_id = read_source_id(input_dir / "trials.parquet")
    if dataset_fingerprint(input_dir) != fingerprint:
        raise ValueError("Dataset changed while preparing the image; try again.")
    return ParticipantImage(
        png=buffer.getvalue(),
        dataset_id=fingerprint,
        source_id=source_id,
        subject_id=int(subject_id),
        n_trials=len(signals),
    )
