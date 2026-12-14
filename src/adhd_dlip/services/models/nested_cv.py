"""Nested participant-level cross-validation for sequence models."""

from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold

from adhd_dlip.services.experiments import (
    NestedCVFoldResult,
    NestedCVRunResult,
    dataset_fingerprint,
    evaluate_predictions,
    package_versions,
)
from adhd_dlip.services.models.config import CNNConfig, LSTMConfig
from adhd_dlip.services.models.data import (
    load_sequence_data,
    make_subject_bags,
    prepare_sequence_inputs,
)

if TYPE_CHECKING:
    import keras


def split_subjects_cv(
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    n_splits: int,
    random_state: int = 42,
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


def run_nested_sequence_cv[Config: CNNConfig | LSTMConfig](
    input_dir: Path = Path("data/cleaned"),
    *,
    config: Config,
    build_model: Callable[[Config], "keras.Model"],
    model_name: str,
    outer_folds: int = 5,
    inner_folds: int = 3,
) -> NestedCVRunResult:
    """Select the stopping epoch in inner folds and score once per outer fold."""
    from adhd_dlip.services.models.training import fit_sequence_model

    dataset_id = dataset_fingerprint(input_dir)
    X, y, groups = load_sequence_data(input_dir)
    X = prepare_sequence_inputs(
        X,
        config.subsample_factor,
        include_missingness_mask=config.include_missingness_mask,
    )
    config = replace(config, input_length=X.shape[1], input_channels=X.shape[2])
    outer_partitions = split_subjects_cv(
        y, groups, outer_folds, random_state=config.random_state
    )
    results = []

    for outer_index, (outer_train_subjects, outer_test_subjects) in enumerate(
        outer_partitions
    ):
        outer_train_mask = np.isin(groups, outer_train_subjects)
        inner_partitions = split_subjects_cv(
            y[outer_train_mask],
            groups[outer_train_mask],
            inner_folds,
            random_state=(config.random_state + outer_index + 1) % 2**32,
        )
        inner_best_epochs = []

        for inner_index, (inner_train_subjects, inner_val_subjects) in enumerate(
            inner_partitions
        ):
            X_train, train_mask, y_train = make_subject_bags(
                X, y, groups, inner_train_subjects
            )
            X_val, val_mask, y_val = make_subject_bags(X, y, groups, inner_val_subjects)
            _, history = fit_sequence_model(
                replace(
                    config,
                    random_state=(
                        config.random_state + outer_index * inner_folds + inner_index
                    )
                    % 2**32,
                ),
                build_model,
                (X_train, train_mask),
                y_train,
                (X_val, val_mask),
                y_val,
                verbose=0,
            )
            validation_losses = history.get("val_loss", [])
            if not validation_losses or not np.isfinite(validation_losses).all():
                raise ValueError("Inner validation did not produce finite loss values.")
            inner_best_epochs.append(int(np.argmin(validation_losses)) + 1)

        selected_epochs = max(1, int(np.ceil(np.median(inner_best_epochs))))
        X_train, train_mask, y_train = make_subject_bags(
            X, y, groups, outer_train_subjects
        )
        model, _ = fit_sequence_model(
            replace(
                config,
                epochs=selected_epochs,
                random_state=(
                    config.random_state + outer_index * inner_folds + inner_folds
                )
                % 2**32,
            ),
            build_model,
            (X_train, train_mask),
            y_train,
            verbose=0,
        )
        X_test, test_mask, y_test = make_subject_bags(X, y, groups, outer_test_subjects)
        y_prob = model.predict(
            (X_test, test_mask), batch_size=config.batch_size, verbose=0
        ).ravel()
        metrics, confusion = evaluate_predictions(y_test, y_prob)
        results.append(
            NestedCVFoldResult(
                outer_fold=outer_index + 1,
                train_subjects=outer_train_subjects.tolist(),
                test_subjects=outer_test_subjects.tolist(),
                inner_best_epochs=inner_best_epochs,
                selected_epochs=selected_epochs,
                metrics=metrics,
                confusion=confusion,
                y_true=y_test.tolist(),
                y_prob=y_prob.tolist(),
            )
        )

    if dataset_fingerprint(input_dir) != dataset_id:
        raise ValueError("Dataset files changed during training; run again.")

    parameters = asdict(config)
    parameters.update(
        {
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "epoch_selection": "ceil of median best inner-fold epoch",
        }
    )
    return NestedCVRunResult(
        model=model_name,
        dataset_id=dataset_id,
        dataset_path=str(input_dir.resolve()),
        parameters=parameters,
        folds=results,
        versions=package_versions(),
    )
