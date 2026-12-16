"""Nested participant-level cross-validation for sequence models."""

from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id
from adhd_dlip.services.experiments.compatibility import package_versions
from adhd_dlip.services.experiments.records import (
    NestedCVFoldResult,
    NestedCVRunResult,
    evaluate_predictions,
)
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_TRIALS,
)
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    CNNSearchSpace,
    LSTMConfig,
    LSTMSearchSpace,
)
from adhd_dlip.services.modeling.keras.inputs import (
    load_sequence_data,
    make_subject_bags,
    prepare_sequence_inputs,
)
from adhd_dlip.services.modeling.split import split_subjects_cv

if TYPE_CHECKING:
    import keras


def run_nested_sequence_cv[Config: CNNConfig | LSTMConfig](
    input_dir: Path = Path("data/cleaned"),
    *,
    config: Config,
    build_model: Callable[[Config], "keras.Model"],
    model_name: str,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    n_trials: int = DEFAULT_TRIALS,
    search_space: CNNSearchSpace | LSTMSearchSpace | None = None,
) -> NestedCVRunResult:
    """Tune on inner folds, refit their winner, and score held-out participants."""
    from adhd_dlip.services.modeling.keras.fit import fit_sequence_model
    from adhd_dlip.services.modeling.keras.tune import tune_parameters

    if n_trials < 1:
        raise ValueError("Optuna requires at least one trial per outer fold.")
    dataset_id = dataset_fingerprint(input_dir)
    source_id = read_source_id(input_dir / "trials.parquet")
    X, y, groups = load_sequence_data(input_dir)
    config = replace(config, input_length=X.shape[1])
    outer_partitions = split_subjects_cv(
        y, groups, outer_folds, random_state=config.random_state
    )
    inner_partitions_by_outer = []
    for outer_index, (outer_train_subjects, _) in enumerate(outer_partitions):
        rows = np.isin(groups, outer_train_subjects)
        inner_partitions_by_outer.append(
            split_subjects_cv(
                y[rows],
                groups[rows],
                inner_folds,
                random_state=(config.random_state + outer_index + 1) % 2**32,
            )
        )
    results = []

    for outer_index, (outer_train_subjects, outer_test_subjects) in enumerate(
        outer_partitions
    ):
        outer_train_mask = np.isin(groups, outer_train_subjects)
        X_outer, y_outer, groups_outer = (
            X[outer_train_mask],
            y[outer_train_mask],
            groups[outer_train_mask],
        )
        inner_partitions = inner_partitions_by_outer[outer_index]
        epochs_by_trial: list[list[int]] = []

        def score(
            candidate: Config,
            *,
            X_outer: NDArray[np.float32] = X_outer,
            y_outer: NDArray[np.int64] = y_outer,
            groups_outer: NDArray[np.int64] = groups_outer,
            inner_partitions: list[
                tuple[NDArray[np.int64], NDArray[np.int64]]
            ] = inner_partitions,
            outer_index: int = outer_index,
            epochs_by_trial: list[list[int]] = epochs_by_trial,
        ) -> float:
            inputs = prepare_sequence_inputs(
                X_outer,
                candidate.subsample_factor,
                include_missingness_mask=candidate.include_missingness_mask,
            )
            losses = []
            best_epochs = []
            for inner_index, (inner_train_subjects, inner_val_subjects) in enumerate(
                inner_partitions
            ):
                X_train, train_mask, y_train = make_subject_bags(
                    inputs, y_outer, groups_outer, inner_train_subjects
                )
                X_val, val_mask, y_val = make_subject_bags(
                    inputs, y_outer, groups_outer, inner_val_subjects
                )
                _, history = fit_sequence_model(
                    replace(
                        candidate,
                        random_state=(
                            config.random_state
                            + outer_index * inner_folds
                            + inner_index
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
                    raise ValueError(
                        "Inner validation did not produce finite loss values."
                    )
                best_epoch = int(np.argmin(validation_losses))
                losses.append(float(validation_losses[best_epoch]))
                best_epochs.append(best_epoch + 1)
            epochs_by_trial.append(best_epochs)
            return float(np.mean(losses))

        selected, study = tune_parameters(
            replace(config, random_state=(config.random_state + outer_index) % 2**32),
            score,
            n_trials=n_trials,
            search_space=search_space,
        )
        # tune_parameters evaluates trials sequentially.
        for trial, epochs in zip(study["trials"], epochs_by_trial, strict=True):
            trial["inner_best_epochs"] = epochs
        study["objective"] = "mean_minimum_inner_validation_loss"
        inner_best_epochs = epochs_by_trial[study["best_trial"]]
        selected_epochs = max(1, int(np.ceil(np.median(inner_best_epochs))))
        inputs = prepare_sequence_inputs(
            X_outer,
            selected.subsample_factor,
            include_missingness_mask=selected.include_missingness_mask,
        )
        X_train, train_mask, y_train = make_subject_bags(
            inputs, y_outer, groups_outer, outer_train_subjects
        )
        refit_config = replace(
            selected,
            epochs=selected_epochs,
            random_state=(config.random_state + outer_index * inner_folds + inner_folds)
            % 2**32,
        )
        model, _ = fit_sequence_model(
            refit_config,
            build_model,
            (X_train, train_mask),
            y_train,
            verbose=0,
        )
        outer_test_mask = np.isin(groups, outer_test_subjects)
        test_inputs = prepare_sequence_inputs(
            X[outer_test_mask],
            selected.subsample_factor,
            include_missingness_mask=selected.include_missingness_mask,
        )
        X_test, test_mask, y_test = make_subject_bags(
            test_inputs,
            y[outer_test_mask],
            groups[outer_test_mask],
            outer_test_subjects,
        )
        y_prob = model.predict(
            (X_test, test_mask), batch_size=selected.batch_size, verbose=0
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
                parameters=asdict(refit_config),
                study=study,
            )
        )

    if dataset_fingerprint(input_dir) != dataset_id:
        raise ValueError("Dataset files changed during training; run again.")

    parameters = asdict(config)
    parameters.update(
        {
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "n_trials": n_trials,
            "epoch_selection": "ceil of median best inner-fold epoch",
        }
    )
    return NestedCVRunResult(
        model=model_name,
        dataset_id=dataset_id,
        source_id=source_id,
        dataset_path=str(input_dir.resolve()),
        parameters=parameters,
        folds=results,
        versions=package_versions(),
    )
