"""Assemble held-out API folds from prepared participant heatmaps."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from adhd_dlip.services.data.heatmaps import row_order_seeds
from adhd_dlip.services.data.images import (
    ParticipantImage,
    load_image_dataset,
    prepare_image_dataset,
)
from adhd_dlip.services.data.provenance import dataset_fingerprint
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.split import split_subjects_cv

NamedImage = tuple[str, ParticipantImage, int | None]


@dataclass(frozen=True)
class APIFold:
    """Labeled training references and unlabeled assessments for one outer fold.

    Assessments show every test participant twice: first everyone in one trial
    order, then everyone in another. Each half is judged in its own chat.
    """

    outer_fold: int
    train_subjects: list[int]
    references: list[tuple[ParticipantImage, int]]
    assessments: list[ParticipantImage]
    test_subjects: list[int]
    y_true: list[int]
    dataset_path: str

    def __post_init__(self) -> None:
        reference_ids = [image.subject_id for image, _ in self.references]
        assessment_ids = [image.subject_id for image in self.assessments]
        half = len(self.test_subjects)
        orders = [
            {image.representation["row_order_seed"] for image in images}
            for images in (self.assessments[:half], self.assessments[half:])
        ]
        if (
            self.outer_fold < 1
            or not self.assessments
            or len(self.y_true) != len(self.test_subjects)
            or any(
                type(label) is not int or label not in (0, 1) for label in self.y_true
            )
            or {label for _, label in self.references} != {0, 1}
            or sorted(reference_ids) != sorted(set(self.train_subjects))
            or len(set(self.test_subjects)) != half
            or sorted(assessment_ids[:half]) != sorted(self.test_subjects)
            or sorted(assessment_ids[half:]) != sorted(self.test_subjects)
            or any(len(seeds) != 1 for seeds in orders)
            or orders[0] == orders[1]
            or set(self.train_subjects) & set(assessment_ids)
        ):
            raise ValueError(
                "API folds require training-only references and held-out assessments."
            )
        if len({image.dataset_id for _, image, _ in self.named_images}) != 1:
            raise ValueError("All fold images must come from the same dataset.")

    @property
    def named_images(self) -> list[NamedImage]:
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
    """Use shared outer splits, with every training participant as a reference.

    The model learns from the same participants as the other models. Every held-out
    participant is shown twice: the second image has the same trials in another
    order, to see how consistent the model is. Images are always mixed.
    Saved images are loaded once and reused across folds within this iterator.
    The prompt is not tuned on held-out participants.
    """
    images = load_image_dataset(input_dir, row_order_seed=config.row_order_seed)
    copy_seed = row_order_seeds(config.row_order_seed)[1]
    prepare_image_dataset(input_dir, row_order_seed=copy_seed)
    copies = load_image_dataset(input_dir, row_order_seed=copy_seed)
    fingerprint = next(iter(images.values())).dataset_id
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
    for index, (train, test) in enumerate(partitions, start=1):
        if outer_fold is not None and index != outer_fold:
            continue
        rng = np.random.default_rng((config.random_state + index) % 2**32)
        references = rng.permutation(train).tolist()
        tests = [int(subject) for subject in test]
        shown = [
            source[subject]
            for source in (images, copies)
            for subject in rng.permutation(tests).tolist()
        ]
        if dataset_fingerprint(input_dir) != fingerprint:
            raise ValueError("Dataset changed while preparing API folds.")
        yield APIFold(
            outer_fold=index,
            train_subjects=train.tolist(),
            references=[
                (images[subject], int(subject_labels[subject]))
                for subject in references
            ],
            assessments=shown,
            test_subjects=tests,
            y_true=[int(subject_labels[subject]) for subject in tests],
            dataset_path=str(input_dir.resolve()),
        )
