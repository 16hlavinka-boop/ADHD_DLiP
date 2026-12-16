"""Shared participant-bag training and evaluation for CNN and LSTM models."""

import logging
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import keras
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import classification_report

from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id
from adhd_dlip.services.experiments.compatibility import apply_tuning, package_versions
from adhd_dlip.services.experiments.records import (
    RunResult,
    TuningResult,
    evaluate_predictions,
)
from adhd_dlip.services.modeling.keras.config import CNNConfig, LSTMConfig
from adhd_dlip.services.modeling.keras.inputs import (
    load_sequence_data,
    make_subject_bags,
    prepare_sequence_inputs,
)
from adhd_dlip.services.modeling.split import split_subjects

logger = logging.getLogger(__name__)

BagInputs = tuple[NDArray[np.float32], NDArray[np.bool_]]


def fit_sequence_model[Config: CNNConfig | LSTMConfig](
    candidate: Config,
    build_model: Callable[[Config], keras.Model],
    X_train: BagInputs,
    y_train: NDArray[np.int64],
    X_val: BagInputs | None = None,
    y_val: NDArray[np.int64] | None = None,
    *,
    verbose: int = 2,
) -> tuple[keras.Model, dict[str, list[float]]]:
    """Fit bags for fixed epochs, or restore the best weights when validating."""
    if (X_val is None) != (y_val is None):
        raise ValueError("Validation inputs and labels must be supplied together.")
    keras.backend.clear_session()
    keras.utils.set_random_seed(candidate.random_state)
    model = build_model(candidate)
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val) if X_val is not None else None,
        epochs=candidate.epochs,
        batch_size=candidate.batch_size,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=candidate.patience,
                restore_best_weights=True,
            )
        ]
        if X_val is not None
        else [],
        verbose=verbose,
    )
    return model, {
        name: [float(value) for value in values]
        for name, values in history.history.items()
    }


def run_sequence_model[Config: CNNConfig | LSTMConfig](
    input_dir: Path,
    *,
    config: Config,
    build_model: Callable[[Config], keras.Model],
    model_name: str,
    tuning: TuningResult | None = None,
) -> tuple[keras.Model, RunResult]:
    """Train on participant bags and evaluate once per held-out participant."""
    dataset_id = dataset_fingerprint(input_dir)
    source_id = read_source_id(input_dir / "trials.parquet")
    X, y, groups = load_sequence_data(input_dir)
    config = replace(
        config,
        input_length=X.shape[1],
        input_channels=2 if config.include_missingness_mask else 1,
    )
    partitions = split_subjects(y, groups, config.random_state)
    split = {
        name: ids.tolist()
        for name, ids in zip(("train", "validation", "test"), partitions, strict=True)
    }
    if tuning is not None:
        config = apply_tuning(
            tuning, config=config, model=model_name, dataset_id=dataset_id, split=split
        )

    X = prepare_sequence_inputs(
        X,
        config.subsample_factor,
        include_missingness_mask=config.include_missingness_mask,
    )
    config = replace(config, input_length=X.shape[1], input_channels=X.shape[2])

    X_train, train_mask, y_train = make_subject_bags(X, y, groups, partitions[0])
    X_val, val_mask, y_val = make_subject_bags(X, y, groups, partitions[1])
    X_test, test_mask, y_test = make_subject_bags(X, y, groups, partitions[2])

    model, history = fit_sequence_model(
        config,
        build_model,
        (X_train, train_mask),
        y_train,
        (X_val, val_mask),
        y_val,
    )

    y_prob = model.predict(
        (X_test, test_mask), batch_size=config.batch_size, verbose=0
    ).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    logger.info("Participant-level test results (%s pooling)", config.pooling)
    metrics, matrix = evaluate_predictions(y_test, y_prob)
    for name, value in metrics.items():
        logger.info("%s: %.4f", name, value)
    logger.info("Confusion matrix:\n%s", matrix)
    logger.info(
        "Classification report:\n%s",
        classification_report(
            y_test,
            y_pred,
            target_names=["Control", "ADHD"],
            zero_division=0,
        ),
    )
    if dataset_fingerprint(input_dir) != dataset_id:
        raise ValueError("Dataset files changed during training; run again.")
    result = RunResult(
        model=model_name,
        dataset_id=dataset_id,
        source_id=source_id,
        dataset_path=str(input_dir.resolve()),
        parameters=asdict(config),
        split=split,
        metrics=metrics,
        confusion=matrix,
        history=history,
        y_true=y_test.tolist(),
        y_prob=y_prob.tolist(),
        versions=package_versions(),
        tuning_id=tuning.tuning_id if tuning is not None else None,
        evaluation_unit="participant",
        aggregation_method=f"{config.pooling}_pooling",
        evaluation_ids=partitions[2].tolist(),
    )
    return model, result
