"""Shared training and evaluation protocol for CNN and LSTM baselines."""

import logging
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import keras
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import classification_report

from adhd_dlip.services.experiments import (
    RunResult,
    TuningResult,
    apply_tuning,
    dataset_fingerprint,
    evaluate_predictions,
    package_versions,
)
from adhd_dlip.services.models.config import CNNConfig, LSTMConfig
from adhd_dlip.services.models.data import load_sequence_data, prepare_sequence_inputs
from adhd_dlip.services.models.split import split_data, split_subjects

logger = logging.getLogger(__name__)


def fit_sequence_model[Config: CNNConfig | LSTMConfig](
    candidate: Config,
    build_model: Callable[[Config], keras.Sequential],
    X_train: NDArray[np.float32],
    y_train: NDArray[np.int64],
    X_val: NDArray[np.float32],
    y_val: NDArray[np.int64],
) -> tuple[keras.Sequential, dict[str, list[float]]]:
    """Fit on training/validation inputs and restore best validation weights."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(candidate.random_state)
    model = build_model(candidate)
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=candidate.epochs,
        batch_size=candidate.batch_size,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            )
        ],
        verbose=2,
    )
    return model, {
        name: [float(value) for value in values]
        for name, values in history.history.items()
    }


def run_sequence_model[Config: CNNConfig | LSTMConfig](
    input_dir: Path,
    *,
    config: Config,
    build_model: Callable[[Config], keras.Sequential],
    model_name: str,
    tuning: TuningResult | None = None,
) -> tuple[keras.Sequential, RunResult]:
    """Train with manual or compatible saved parameters, then evaluate on test."""
    dataset_id = dataset_fingerprint(input_dir)
    X, y, groups = load_sequence_data(input_dir)
    config = replace(config, input_length=X.shape[1], input_channels=X.shape[2])
    partitions = split_subjects(y, groups, config.random_state)
    split = {
        name: ids.tolist()
        for name, ids in zip(("train", "validation", "test"), partitions, strict=True)
    }
    if tuning is not None:
        config = apply_tuning(
            tuning, config=config, model=model_name, dataset_id=dataset_id, split=split
        )

    X = prepare_sequence_inputs(X, config.subsample_factor)
    config = replace(config, input_length=X.shape[1], input_channels=X.shape[2])

    # Split the dataset
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X, y, groups, config.random_state
    )

    model, history = fit_sequence_model(
        config, build_model, X_train, y_train, X_val, y_val
    )

    # Predict ADHD probabilities on the test set
    y_prob = model.predict(X_test, verbose=0).ravel()

    # Convert probabilities into binary predictions
    y_pred = (y_prob >= 0.5).astype(int)

    # Evaluate model performance
    logger.info("Test results")
    metrics, matrix = evaluate_predictions(y_test, y_prob)
    for name, value in metrics.items():
        logger.info("%s: %.4f", name, value)
    logger.info("Confusion matrix:\n%s", matrix)
    logger.info(
        "Classification report:\n%s",
        classification_report(
            y_test, y_pred, target_names=["Control", "ADHD"], zero_division=0
        ),
    )
    if dataset_fingerprint(input_dir) != dataset_id:
        raise ValueError("Dataset files changed during training; run again.")
    result = RunResult(
        model=model_name,
        dataset_id=dataset_id,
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
    )
    return model, result
