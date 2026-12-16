"""Prepare and persist participant heatmaps independently of model execution."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from adhd_dlip.services.artifacts import atomic_write
from adhd_dlip.services.data.heatmaps import (
    HEATMAP_BIN_SIZE,
    HEATMAP_RANGE,
    HEATMAP_ROW_SEED,
    heatmap_implementation_fingerprint,
    prepare_pupil_heatmap,
    trial_row_order,
)
from adhd_dlip.services.data.loading import load_trial_data
from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id

HEATMAP_ROW_HEIGHT = 4
IMAGE_MANIFEST = "manifest.json"
IMAGE_SETTINGS = {
    "type": "trial_heatmap",
    "aggregation": "mean_within_trial",
    "temporal_bin_size": HEATMAP_BIN_SIZE,
    "row_height_px": HEATMAP_ROW_HEIGHT,
    "annotations": False,
    "trial_order": "seeded_shuffle",
    "colormap": "viridis",
    "missing_color": "#dedede",
    "value_range": list(HEATMAP_RANGE),
    "interpolation": "none",
}


def image_directory(input_dir: Path, *, row_order_seed: int = HEATMAP_ROW_SEED) -> Path:
    """Keep independently prepared row orders in separate cache directories."""
    trial_row_order(1, 0, seed=row_order_seed)
    return input_dir / "images" / f"seed-{row_order_seed}"


def _image_settings(row_order_seed: int) -> dict[str, Any]:
    return {**IMAGE_SETTINGS, "row_order_seed": row_order_seed}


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


def prepare_image_dataset(
    input_dir: Path,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
    row_order_seed: int = HEATMAP_ROW_SEED,
) -> Path:
    """Save one PNG per participant and a manifest under images/seed-<seed>/.

    Matching complete artifacts are reused. Missing, stale, or damaged images are
    regenerated. Dataset hashing happens around the batch, not per participant.
    """
    fingerprint = dataset_fingerprint(input_dir)
    implementation_id = heatmap_implementation_fingerprint()
    directory = image_directory(input_dir, row_order_seed=row_order_seed)
    try:
        images = _read_images(input_dir, fingerprint, row_order_seed=row_order_seed)
    except (OSError, ValueError, TypeError, KeyError):
        images = {}
    if images:
        if progress_callback is not None:
            progress_callback(len(images), len(images))
        return directory
    subjects = sorted(
        set(
            pq.read_table(input_dir / "trials.parquet", columns=["subject_id"])[
                "subject_id"
            ].to_pylist()
        )
    )
    if not subjects:
        raise ValueError("The dataset contains no participants.")
    source_id = read_source_id(input_dir / "trials.parquet")
    directory.mkdir(parents=True, exist_ok=True)
    participants = []
    for done, subject in enumerate(subjects, start=1):
        image = _prepare_participant_image(
            input_dir,
            subject,
            dataset_id=fingerprint,
            source_id=source_id,
            row_order_seed=row_order_seed,
        )
        atomic_write(directory / f"{image.subject_id}.png", image.png)
        participants.append(
            {
                "subject_id": image.subject_id,
                "n_trials": image.n_trials,
                "representation": image.representation,
                "image_id": image.image_id,
            }
        )
        if progress_callback is not None:
            progress_callback(done, len(subjects))
    if dataset_fingerprint(input_dir) != fingerprint:
        raise ValueError("Dataset changed while preparing images; prepare them again.")
    if heatmap_implementation_fingerprint() != implementation_id:
        raise ValueError("Heatmap preparation changed while generating images.")
    manifest = {
        "schema_version": 1,
        "dataset_id": fingerprint,
        "source_id": source_id,
        "heatmap_implementation": implementation_id,
        "settings": _image_settings(row_order_seed),
        "participants": participants,
    }
    atomic_write(
        directory / IMAGE_MANIFEST,
        json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8"),
    )
    return directory


def load_image_dataset(
    input_dir: Path, *, row_order_seed: int = HEATMAP_ROW_SEED
) -> dict[int, ParticipantImage]:
    """Load prepared PNGs after checking their dataset identity and image hashes."""
    if not (
        image_directory(input_dir, row_order_seed=row_order_seed) / IMAGE_MANIFEST
    ).is_file():
        raise FileNotFoundError("Prepare participant images before loading them.")
    return _read_images(
        input_dir, dataset_fingerprint(input_dir), row_order_seed=row_order_seed
    )


def _read_images(
    input_dir: Path, fingerprint: str, *, row_order_seed: int
) -> dict[int, ParticipantImage]:
    directory = image_directory(input_dir, row_order_seed=row_order_seed)
    manifest = json.loads((directory / IMAGE_MANIFEST).read_text(encoding="utf-8"))
    if (
        manifest["schema_version"] != 1
        or manifest["dataset_id"] != fingerprint
        or manifest["source_id"] != read_source_id(input_dir / "trials.parquet")
        or manifest["settings"] != _image_settings(row_order_seed)
        or manifest.get("heatmap_implementation")
        != heatmap_implementation_fingerprint()
    ):
        raise ValueError("Saved images are stale; prepare participant images again.")
    images = {}
    for entry in manifest["participants"]:
        subject = entry["subject_id"]
        if type(subject) is not int or subject in images:
            raise ValueError("Invalid image participant identifier.")
        if (
            type(entry["n_trials"]) is not int
            or entry["n_trials"] < 1
            or not isinstance(entry["representation"], dict)
        ):
            raise ValueError("Invalid participant image metadata.")
        png = (directory / f"{subject}.png").read_bytes()
        image = ParticipantImage(
            png=png,
            dataset_id=fingerprint,
            source_id=manifest["source_id"],
            subject_id=subject,
            n_trials=entry["n_trials"],
            representation=entry["representation"],
        )
        if image.image_id != entry["image_id"] or any(
            image.representation.get(key) != value
            for key, value in _image_settings(row_order_seed).items()
        ):
            raise ValueError(
                "Saved image is damaged; prepare participant images again."
            )
        images[subject] = image
    subjects = set(
        pq.read_table(input_dir / "trials.parquet", columns=["subject_id"])[
            "subject_id"
        ].to_pylist()
    )
    if not images or set(images) != subjects:
        raise ValueError("Saved images must cover every dataset participant.")
    return images


def _prepare_participant_image(
    input_dir: Path,
    subject_id: int,
    *,
    dataset_id: str,
    source_id: str | None,
    row_order_seed: int,
) -> ParticipantImage:
    """Render separate trials as an annotation-free heatmap in seeded shuffled order.

    Consecutive samples are averaged within each trial using the shared binning
    transform. Each trial is repeated vertically for visibility, without blending
    trials. Colors use the shared fixed z-score range; missing bins are gray.
    No standardization, time interpolation, or zero filling is applied.
    """
    from matplotlib import colormaps
    from matplotlib.image import imsave

    signals, _ = load_trial_data(
        input_dir,
        columns=["signal_row", "adhd_label", "subject_id"],
        subject_id=subject_id,
    )
    if not len(signals):
        raise ValueError("The selected participant has no trials.")
    if np.isinf(signals).any():
        raise ValueError("Pupil signals must not contain infinities.")
    if not np.isfinite(signals).any():
        raise ValueError("The selected participant has no observed samples.")
    heatmap = prepare_pupil_heatmap(signals)
    signals = heatmap.values[
        trial_row_order(len(signals), subject_id, seed=row_order_seed)
    ]
    minimum, maximum = HEATMAP_RANGE
    height, width = len(signals) * HEATMAP_ROW_HEIGHT, signals.shape[1]
    cmap_name = str(IMAGE_SETTINGS["colormap"])
    missing_color = str(IMAGE_SETTINGS["missing_color"])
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
    return ParticipantImage(
        png=buffer.getvalue(),
        dataset_id=dataset_id,
        source_id=source_id,
        subject_id=int(subject_id),
        n_trials=len(signals),
        representation={
            **_image_settings(row_order_seed),
            "saturation_fraction": heatmap.saturation_fraction,
            "size": [width, height],
        },
    )
