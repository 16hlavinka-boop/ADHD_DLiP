"""Shared nested participant-level validation for Keras classifiers."""

import os
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from adhd_dlip.services.data.heatmaps import HEATMAP_ROW_SEED
from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id
from adhd_dlip.services.experiments.compatibility import (
    implementation_fingerprint,
    package_versions,
)
from adhd_dlip.services.experiments.records import (
    NestedCVFoldResult,
    NestedCVRunResult,
    evaluate_predictions,
)
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_REFITS,
    DEFAULT_TRIALS,
    DEFAULT_WORKERS,
    effective_workers,
)
from adhd_dlip.services.modeling.keras.checkpoint import Checkpoint
from adhd_dlip.services.modeling.keras.config import (
    ImageCNNConfig,
    KerasConfig,
    SearchSpace,
    resolve_search_space,
)
from adhd_dlip.services.modeling.keras.inputs import (
    configure_input_shape,
    load_sequence_data,
    prepare_model_inputs,
    select_participants,
)
from adhd_dlip.services.modeling.progress import (
    ProgressCallback,
    ProgressPhase,
    TrainingProgress,
    TrialState,
)
from adhd_dlip.services.modeling.split import NestedFold, nested_folds

if TYPE_CHECKING:
    import keras

REFIT_SEED_STEP = 1000  # keeps refit seeds apart from the inner fits' seeds


def _run_outer_fold[Config: KerasConfig](
    X: NDArray[np.float32],
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    *,
    partition: NestedFold,
    outer_index: int,
    config: Config,
    build_model: Callable[[Config], "keras.Model"],
    outer_folds: int,
    inner_folds: int,
    n_trials: int,
    refits: int,
    space: SearchSpace,
    checkpoint: Checkpoint | None = None,
    on_progress: ProgressCallback | None = None,
) -> NestedCVFoldResult:
    """Tune, refit and evaluate one fold with its own sequential Optuna study.

    With a checkpoint, the search starts over but finished trials return their saved
    losses. The seeded sampler then proposes the same trials as without a break.
    """
    from adhd_dlip.services.modeling.keras.fit import fit_model
    from adhd_dlip.services.modeling.keras.tune import tune_parameters

    effective_trials = n_trials if space else 1
    unit = "Trial" if space else "Configuration"

    def report(
        outer_fold: int,
        completed_trials: int,
        phase: ProgressPhase,
        message: str,
        epoch: int | None = None,
        metrics: dict[str, float] | None = None,
        *,
        completed_folds: int | None = None,
        trial: int | None = None,
        inner_fold: int | None = None,
        skipped_fits: int = 0,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        if on_progress is not None:
            on_progress(
                TrainingProgress(
                    outer_fold=outer_fold,
                    outer_folds=outer_folds,
                    completed_folds=outer_fold - 1
                    if completed_folds is None
                    else completed_folds,
                    trials=effective_trials,
                    completed_trials=completed_trials,
                    phase=phase,
                    message=message,
                    epoch=epoch,
                    trial=trial,
                    inner_fold=inner_fold,
                    skipped_fits=skipped_fits,
                    metrics=metrics or {},
                    parameters=parameters or {},
                )
            )

    outer_train_subjects = partition.train_subjects
    outer_test_subjects = partition.test_subjects
    outer_train_mask = np.isin(groups, outer_train_subjects)
    X_outer, y_outer, groups_outer = (
        X[outer_train_mask],
        y[outer_train_mask],
        groups[outer_train_mask],
    )
    inner_partitions = partition.inner_partitions
    epochs_by_trial: list[list[int]] = []
    histories: list[dict[str, Any]] = []
    trial_counts = {"current": 0, "completed": 0, "reused": 0}
    report(outer_index + 1, 0, "fold", "Starting outer fold")

    def trial_progress(number: int, state: TrialState) -> None:
        trial_counts["current"] = number
        if state != "running":
            trial_counts["completed"] += 1
        report(
            outer_index + 1,
            trial_counts["completed"],
            "trial",
            f"{unit} {number}/{effective_trials} {state}",
            skipped_fits=inner_folds if state == "pruned" else 0,
        )

    def fit_candidate(candidate: Config) -> list[dict[str, Any]]:
        """Loss histories of the candidate's fits, one per inner fold."""
        number = trial_counts["current"]
        step, settings = f"fold-{outer_index + 1}-trial-{number}", asdict(candidate)
        fits: list[dict[str, Any]] | None = (
            checkpoint.load(step, settings) if checkpoint else None
        )
        if fits is not None:
            for fit in fits:
                for epoch, loss in enumerate(fit["loss"], start=1):
                    report(
                        outer_index + 1,
                        trial_counts["completed"],
                        "epoch",
                        f"{unit} {number} was already finished",
                        epoch,
                        {"loss": loss, "val_loss": fit["val_loss"][epoch - 1]},
                        trial=number,
                        inner_fold=fit["inner_fold"],
                    )
            trial_counts["reused"] = number
            return fits
        fits = []
        inputs = prepare_model_inputs(X_outer, candidate)
        for inner_index, (inner_train_subjects, inner_val_subjects) in enumerate(
            inner_partitions
        ):
            X_train, y_train = select_participants(
                inputs, y_outer, groups_outer, inner_train_subjects, candidate
            )
            X_val, y_val = select_participants(
                inputs, y_outer, groups_outer, inner_val_subjects, candidate
            )
            report(
                outer_index + 1,
                trial_counts["completed"],
                "inner_fold",
                f"{unit} {number}/{effective_trials} · "
                f"Inner fold {inner_index + 1}/{inner_folds}",
                trial=number,
                inner_fold=inner_index + 1,
            )
            _, history = fit_model(
                replace(
                    candidate,
                    random_state=(
                        config.random_state + outer_index * inner_folds + inner_index
                    )
                    % 2**32,
                ),
                build_model,
                X_train,
                y_train,
                X_val,
                y_val,
                verbose=0,
                on_epoch=partial(
                    report,
                    outer_index + 1,
                    trial_counts["completed"],
                    "epoch",
                    f"{unit} {number} · Inner fold {inner_index + 1}",
                    trial=number,
                    inner_fold=inner_index + 1,
                )
                if on_progress is not None
                else None,
            )
            fits.append(
                {
                    "trial": number,
                    "inner_fold": inner_index + 1,
                    "loss": [float(value) for value in history.get("loss", [])],
                    "val_loss": [float(value) for value in history.get("val_loss", [])],
                }
            )
            losses = fits[-1]["val_loss"]
            if not losses or not np.isfinite(losses).all():
                raise ValueError("Inner validation did not produce finite loss values.")
        if checkpoint:
            checkpoint.save(step, settings, fits)
        return fits

    def score(candidate: Config) -> float:
        fits = fit_candidate(candidate)
        histories.extend(fits)
        losses = [min(fit["val_loss"]) for fit in fits]
        best_epochs = [int(np.argmin(fit["val_loss"])) + 1 for fit in fits]
        epochs_by_trial.append(best_epochs)
        value = float(np.mean(losses))
        values = asdict(candidate)
        report(
            outer_index + 1,
            trial_counts["completed"],
            "trial_result",
            f"{unit} {trial_counts['current']} · "
            f"Mean inner validation loss: {value:.4f}",
            trial=trial_counts["current"],
            metrics={"validation_loss": value},
            parameters={
                name: values["filters" if name == "base_filters" else name]
                for name in space
            },
            skipped_fits=(
                inner_folds if trial_counts["reused"] == trial_counts["current"] else 0
            ),
        )
        return value

    selected, study = tune_parameters(
        replace(config, random_state=(config.random_state + outer_index) % 2**32),
        score,
        n_trials=n_trials,
        search_space=space,
        on_trial=trial_progress,
    )
    # tune_parameters evaluates trials sequentially; pruned trials are unscored.
    completed = [trial for trial in study["trials"] if trial["state"] == "COMPLETE"]
    for trial, epochs in zip(completed, epochs_by_trial, strict=True):
        trial["inner_best_epochs"] = epochs
    study["objective"] = "mean_minimum_inner_validation_loss"
    inner_best_epochs = study["trials"][study["best_trial"]]["inner_best_epochs"]
    selected_epochs = max(1, int(np.ceil(np.median(inner_best_epochs))))
    inputs = prepare_model_inputs(X_outer, selected)
    X_train, y_train = select_participants(
        inputs, y_outer, groups_outer, outer_train_subjects, selected
    )
    refit_config = replace(
        selected,
        epochs=selected_epochs,
        random_state=(config.random_state + outer_index * inner_folds + inner_folds)
        % 2**32,
    )
    outer_test_mask = np.isin(groups, outer_test_subjects)
    test_inputs = prepare_model_inputs(X[outer_test_mask], selected)
    X_test, y_test = select_participants(
        test_inputs,
        y[outer_test_mask],
        groups[outer_test_mask],
        outer_test_subjects,
        selected,
    )
    refit_probs: list[list[float]] = []
    for number in range(refits):
        candidate = replace(
            refit_config,
            random_state=(refit_config.random_state + number * REFIT_SEED_STEP) % 2**32,
        )
        step, settings = f"fold-{outer_index + 1}-refit-{number + 1}", asdict(candidate)
        refit: dict[str, list[float]] | None = (
            checkpoint.load(step, settings) if checkpoint else None
        )
        message = f"Refit {number + 1}/{refits} of the selected configuration"
        report(
            outer_index + 1,
            trial_counts["completed"],
            "refit",
            message,
            trial=study["best_trial"] + 1,
            skipped_fits=0 if refit is None else 1,
        )
        report_epoch = partial(
            report,
            outer_index + 1,
            trial_counts["completed"],
            "epoch",
            message,
            trial=study["best_trial"] + 1,
        )
        if refit is None:
            model, history = fit_model(
                candidate,
                build_model,
                X_train,
                y_train,
                verbose=0,
                on_epoch=report_epoch
                if on_progress is not None and number == 0
                else None,
            )
            scores = model.predict(X_test, batch_size=selected.batch_size, verbose=0)
            refit = {
                "loss": [float(value) for value in history.get("loss", [])],
                "y_prob": [float(value) for value in scores.ravel()],
            }
            if checkpoint:
                checkpoint.save(step, settings, refit)
        elif number == 0:
            for epoch, loss in enumerate(refit["loss"], start=1):
                report_epoch(epoch, {"loss": loss})
        if number == 0:
            histories.append(
                {
                    "trial": study["best_trial"] + 1,
                    "inner_fold": None,
                    "loss": refit["loss"],
                    "val_loss": [],
                }
            )
        refit_probs.append(refit["y_prob"])
    report(
        outer_index + 1,
        trial_counts["completed"],
        "evaluation",
        "Evaluating outer test participants",
    )
    y_prob = np.mean(refit_probs, axis=0)
    metrics, confusion = evaluate_predictions(y_test, y_prob)
    result = NestedCVFoldResult(
        outer_fold=outer_index + 1,
        train_subjects=outer_train_subjects.tolist(),
        test_subjects=outer_test_subjects.tolist(),
        inner_best_epochs=inner_best_epochs,
        selected_epochs=selected_epochs,
        metrics=metrics,
        confusion=confusion,
        y_true=y_test.tolist(),
        y_prob=y_prob.tolist(),
        refit_probs=refit_probs,
        parameters=asdict(refit_config),
        study=study,
        histories=histories,
    )
    report(
        outer_index + 1,
        trial_counts["completed"],
        "fold",
        "Outer fold complete",
        metrics=metrics,
        completed_folds=outer_index + 1,
    )

    return result


def run_nested_keras_cv[Config: KerasConfig](
    input_dir: Path = Path("data/cleaned"),
    *,
    config: Config,
    build_model: Callable[[Config], "keras.Model"],
    model_name: str,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    n_trials: int = DEFAULT_TRIALS,
    refits: int = DEFAULT_REFITS,
    workers: int = DEFAULT_WORKERS,
    search_space: SearchSpace | None = None,
    checkpoint_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
) -> NestedCVRunResult:
    """Tune on inner folds, refit their winner, and score held-out participants."""
    worker_count = effective_workers(workers, outer_folds)
    if n_trials < 1:
        raise ValueError("Optuna requires at least one trial per outer fold.")
    if refits < 1:
        raise ValueError("Each outer fold requires at least one refit.")
    implementation_id = implementation_fingerprint(model_name)
    dataset_id = dataset_fingerprint(input_dir)
    source_id = read_source_id(input_dir / "trials.parquet")
    X, y, groups = load_sequence_data(input_dir)
    config = configure_input_shape(input_dir, config)
    space = resolve_search_space(config, search_space)
    if isinstance(config, ImageCNNConfig):
        _, counts = np.unique(groups, return_counts=True)
        if counts.max() > config.input_height:
            raise ValueError(
                "Participant trials exceed the fixed image trial capacity. "
                "Choose a sufficient capacity before running validation."
            )
    effective_trials = n_trials if space else 1
    outer_partitions = nested_folds(
        y,
        groups,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        random_state=config.random_state,
    )
    threads = max(1, (os.cpu_count() or 1) // worker_count)
    checkpoint = (
        Checkpoint.open(
            checkpoint_dir,
            model_name,
            asdict(config),
            space,
            [outer_folds, inner_folds, threads],
            [dataset_id, implementation_id, package_versions()],
        )
        if checkpoint_dir
        else None
    )
    if worker_count == 1:
        results = [
            _run_outer_fold(
                X,
                y,
                groups,
                partition=partition,
                outer_index=index,
                config=config,
                build_model=build_model,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
                n_trials=n_trials,
                refits=refits,
                space=space,
                checkpoint=checkpoint,
                on_progress=on_progress,
            )
            for index, partition in enumerate(outer_partitions)
        ]
    else:
        from adhd_dlip.services.modeling.keras.parallel import run_parallel_folds

        del X  # Worker processes load their own inputs.
        results = run_parallel_folds(
            input_dir,
            config=config,
            build_model=build_model,
            partitions=outer_partitions,
            inner_folds=inner_folds,
            n_trials=n_trials,
            refits=refits,
            space=space,
            workers=worker_count,
            threads=threads,
            checkpoint=checkpoint,
            on_progress=on_progress,
        )
    finished = TrainingProgress(
        outer_fold=outer_folds,
        outer_folds=outer_folds,
        completed_folds=outer_folds,
        trials=effective_trials,
        completed_trials=effective_trials,
        phase="evaluation",
        message="Checking run integrity",
    )
    if on_progress is not None:
        on_progress(finished)
    if dataset_fingerprint(input_dir) != dataset_id:
        raise ValueError("Dataset files changed during training; run again.")
    if implementation_fingerprint(model_name) != implementation_id:
        raise ValueError("Training implementation changed during the run; run again.")

    parameters = asdict(config)
    parameters.update(
        {
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "n_trials": effective_trials,
            "search_space": space,
            "epoch_selection": "ceil of median best inner-fold epoch",
            "refits": refits,
            "workers": worker_count,
            "threads_per_worker": threads if worker_count > 1 else None,
        }
    )
    if isinstance(config, ImageCNNConfig):
        parameters.update(
            {
                "input_representation": "Numeric heatmap + missingness mask",
                "pixel_scale": "clipped [-4, 4] / 4",
                "trial_padding": "missing",
                "trial_order": "seeded_shuffle",
                "row_order_seed": HEATMAP_ROW_SEED,
                "trial_aggregation": "masked_mean",
            }
        )
    result = NestedCVRunResult(
        model=model_name,
        dataset_id=dataset_id,
        source_id=source_id,
        dataset_path=str(input_dir.resolve()),
        parameters=parameters,
        folds=results,
        versions=package_versions(),
        implementation_id=implementation_id,
    )
    if on_progress is not None:
        on_progress(replace(finished, phase="complete", message="Training complete"))
    return result
