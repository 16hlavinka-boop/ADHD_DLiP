"""Render participant images without labels or identifiers."""

import hashlib
from collections.abc import Iterator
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
    APIConfig,
)
from adhd_dlip.services.modeling.split import split_subjects_cv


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


@dataclass(frozen=True)
class APIFold:
    """Labeled training references and unlabeled assessments for one outer fold."""

    outer_fold: int
    train_subjects: list[int]
    references: list[tuple[ParticipantImage, int]]
    assessments: list[ParticipantImage]
    y_true: list[int]
    dataset_path: str

    def __post_init__(self) -> None:
        reference_ids = [image.subject_id for image, _ in self.references]
        assessment_ids = [image.subject_id for image in self.assessments]
        if (
            self.outer_fold < 1
            or not self.assessments
            or len(self.y_true) != len(self.assessments)
            or any(
                type(label) is not int or label not in (0, 1) for label in self.y_true
            )
            or {label for _, label in self.references} != {0, 1}
            or len(set(reference_ids)) != len(reference_ids)
            or len(set(assessment_ids)) != len(assessment_ids)
            or not set(reference_ids).issubset(self.train_subjects)
            or set(self.train_subjects) & set(assessment_ids)
        ):
            raise ValueError(
                "API folds require training-only references and held-out assessments."
            )
        if len({image.dataset_id for _, image, _ in self.named_images}) != 1:
            raise ValueError("All fold images must come from the same dataset.")

    @property
    def named_images(self) -> list[tuple[str, ParticipantImage, int | None]]:
        """Stable request-local names; assessment labels are never included."""
        return [
            (f"reference_{index}", image, label)
            for index, (image, label) in enumerate(self.references, start=1)
        ] + [
            (f"assessment_{index}", image, None)
            for index, image in enumerate(self.assessments, start=1)
        ]


def prepare_api_folds(
    input_dir: Path, *, config: APIConfig, outer_fold: int | None = None
) -> Iterator[APIFold]:
    """Use shared outer splits and seeded, balanced training-only references.

    References per group are capped at the smaller available training class.
    Rendered images are reused across folds within this iterator. No prompt or
    reference selection is tuned on held-out participants.
    """
    fingerprint = dataset_fingerprint(input_dir)
    trials = pq.read_table(
        input_dir / "trials.parquet", columns=["subject_id", "adhd_label"]
    )
    groups = trials["subject_id"].to_numpy()
    labels = trials["adhd_label"].to_numpy()
    partitions = split_subjects_cv(
        labels, groups, config.outer_folds, config.random_state
    )
    if outer_fold is not None and not 1 <= outer_fold <= len(partitions):
        raise ValueError("Selected outer fold is outside the configured range.")
    subjects, first = np.unique(groups, return_index=True)
    subject_labels = dict(zip(subjects.tolist(), labels[first].tolist(), strict=True))
    images: dict[int, ParticipantImage] = {}
    for index, (train, test) in enumerate(partitions, start=1):
        if outer_fold is not None and index != outer_fold:
            continue
        by_group = [
            [int(subject) for subject in train if subject_labels[subject] == label]
            for label in (0, 1)
        ]
        count = min(config.references_per_group, *(len(group) for group in by_group))
        rng = np.random.default_rng((config.random_state + index) % 2**32)
        references = [
            int(subject)
            for group in by_group
            for subject in rng.choice(group, size=count, replace=False)
        ]
        rng.shuffle(references)
        for subject in references + test.tolist():
            if subject not in images:
                images[subject] = prepare_participant_image(input_dir, subject)
                if images[subject].dataset_id != fingerprint:
                    raise ValueError("Dataset changed while preparing API folds.")
        if dataset_fingerprint(input_dir) != fingerprint:
            raise ValueError("Dataset changed while preparing API folds.")
        yield APIFold(
            outer_fold=index,
            train_subjects=train.tolist(),
            references=[
                (images[subject], int(subject_labels[subject]))
                for subject in references
            ],
            assessments=[images[int(subject)] for subject in test],
            y_true=[int(subject_labels[subject]) for subject in test],
            dataset_path=str(input_dir.resolve()),
        )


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
