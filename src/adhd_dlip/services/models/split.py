import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split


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
    # Identify unique participants and their labels
    subjects, indices = np.unique(groups, return_index=True)
    subject_labels = y[indices]

    # Split participants into training and temporary sets
    train_ids, temp_ids, _, temp_labels = train_test_split(
        subjects,
        subject_labels,
        test_size=0.4,
        stratify=subject_labels,
        random_state=random_state,
    )

    # Split temporary set into validation and testing
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=0.5, stratify=temp_labels, random_state=random_state
    )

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


# At the end of the split there are:
# - 60% participants  - train data
# - 40% participants  - testing data: - 20% validation
# - 20% test
# this is an arbitrary choice. perhaps other slipts can turn out to be more effective
