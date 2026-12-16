"""Participant partitions shared by sequence models and classical baselines."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold, train_test_split

from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_RANDOM_STATE,
)


def split_subjects(
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Return the participant IDs used by the shared 60/20/20 split."""
    subjects, indices = np.unique(groups, return_index=True)
    subject_labels = y[indices]
    if not np.array_equal(np.unique(subject_labels), [0, 1]):
        raise ValueError("Training requires both control and ADHD participants.")
    train_ids, temp_ids, _, temp_labels = train_test_split(
        subjects,
        subject_labels,
        test_size=0.4,
        stratify=subject_labels,
        random_state=random_state,
    )
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=0.5, stratify=temp_labels, random_state=random_state
    )
    return train_ids, val_ids, test_ids


def split_subjects_cv(
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    n_splits: int,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Split participant IDs into stratified folds without separating their trials."""
    if n_splits < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    if y.ndim != 1 or groups.ndim != 1 or y.shape != groups.shape or not len(y):
        raise ValueError("Labels and participant IDs must be non-empty 1D arrays.")

    subjects, first_indices = np.unique(groups, return_index=True)
    subject_labels = y[first_indices]
    if not np.array_equal(np.unique(subject_labels), [0, 1]):
        raise ValueError("Training requires both control and ADHD participants.")
    for subject in subjects:
        if np.unique(y[groups == subject]).size != 1:
            raise ValueError(f"Subject {subject} has conflicting ADHD labels.")

    counts = np.bincount(subject_labels, minlength=2)
    if np.any(counts < n_splits):
        raise ValueError(
            "Each diagnosis class must have at least as many participants "
            "as the number of folds."
        )

    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    return [
        (subjects[train_indices], subjects[test_indices])
        for train_indices, test_indices in splitter.split(subjects, subject_labels)
    ]


@dataclass(frozen=True)
class NestedFold:
    """One outer participant partition and its independent inner partitions."""

    train_subjects: NDArray[np.int64]
    test_subjects: NDArray[np.int64]
    inner_partitions: list[tuple[NDArray[np.int64], NDArray[np.int64]]]


def nested_folds(
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    *,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[NestedFold]:
    """Create the shared stratified participant folds before any model fitting."""
    if outer_folds < 2 or inner_folds < 2:
        raise ValueError("Nested CV requires at least two inner and outer folds.")
    partitions = split_subjects_cv(y, groups, outer_folds, random_state)
    folds = []
    for index, (train, test) in enumerate(partitions):
        rows = np.isin(groups, train)
        inner = split_subjects_cv(
            y[rows],
            groups[rows],
            inner_folds,
            random_state=(random_state + index + 1) % 2**32,
        )
        folds.append(NestedFold(train, test, inner))
    return folds
