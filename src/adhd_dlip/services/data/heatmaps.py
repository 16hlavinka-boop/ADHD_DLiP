"""Shared numeric pupil heatmaps for neural inputs and API image rendering."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from adhd_dlip.services.data.preprocessing.transforms import subsample_trials

HEATMAP_RANGE = (-4.0, 4.0)
HEATMAP_BIN_SIZE = 8


def heatmap_implementation_fingerprint() -> str:
    """Identify the shared numeric transform and its binning implementation."""
    directory = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("heatmaps.py", "preprocessing/transforms.py"):
        digest.update(name.encode())
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PupilHeatmap:
    """Binned/clipped pupil values, missing bins, and pre-clipping saturation."""

    values: NDArray[Any]
    missing: NDArray[np.bool_]
    saturation_fraction: float


def prepare_pupil_heatmap(
    signals: NDArray[Any], *, factor: int = HEATMAP_BIN_SIZE
) -> PupilHeatmap:
    """Keep trial rows and sample positions; use observed values within each bin.

    This is the common representation before PNG coloring or neural formatting.
    No trial averaging, interpolation, or participant standardization is applied.
    """
    if signals.ndim != 2 or not signals.size or np.isinf(signals).any():
        raise ValueError("Heatmaps require non-empty 2D signals without infinities.")
    values = subsample_trials(signals, factor=factor)
    observed = np.isfinite(values)
    if not observed.any():
        raise ValueError("A pupil heatmap requires observed samples.")
    low, high = HEATMAP_RANGE
    saturation = np.count_nonzero((values < low) | (values > high)) / observed.sum()
    return PupilHeatmap(
        values=np.clip(values, low, high),
        missing=~observed,
        saturation_fraction=float(saturation),
    )
