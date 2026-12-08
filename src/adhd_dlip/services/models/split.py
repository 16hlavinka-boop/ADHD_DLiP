import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split


def split_subjects(
    y: NDArray[np.int64], groups: NDArray[np.int64], random_state: int = 42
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


def split_data(
    X: NDArray[np.float32],
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    random_state: int = 42,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.int64],
    NDArray[np.float32],
    NDArray[np.int64],
    NDArray[np.float32],
    NDArray[np.int64],
]:
    """Return training, validation, and test inputs/labels split by participant."""
    train_ids, val_ids, test_ids = split_subjects(y, groups, random_state)

    # Select trials belonging to each participant group
    train_mask = np.isin(groups, train_ids)
    val_mask = np.isin(groups, val_ids)
    test_mask = np.isin(groups, test_ids)

    return (
        X[train_mask],
        y[train_mask],
        X[val_mask],
        y[val_mask],
        X[test_mask],
        y[test_mask],
    )
