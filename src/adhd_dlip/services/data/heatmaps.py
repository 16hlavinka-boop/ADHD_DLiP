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
HEATMAP_ROW_SEED = 42


def trial_row_order(
    n_trials: int, subject_id: int, *, seed: int = HEATMAP_ROW_SEED
) -> NDArray[np.intp]:
    """Shuffle independent trial rows reproducibly without using their values.

    Participant IDs keep each shuffle independent of batching and fold membership.
    Sample order within a trial is unaffected.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Row-order seed must be between 0 and 2**32 - 1.")
    if n_trials < 1:
        raise ValueError("A participant heatmap requires at least one trial.")
    subject = int(subject_id)
    rng = np.random.default_rng(
        [seed, subject & 0xFFFFFFFF, (subject >> 32) & 0xFFFFFFFF]
    )
    return rng.permutation(n_trials)


def row_order_seeds(seed: int = HEATMAP_ROW_SEED) -> tuple[int, int, int]:
    """Three predeclared orders for a sensitivity check, never a seed search."""
    trial_row_order(1, 0, seed=seed)
    return seed, (seed + 1) % 2**32, (seed + 2) % 2**32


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
