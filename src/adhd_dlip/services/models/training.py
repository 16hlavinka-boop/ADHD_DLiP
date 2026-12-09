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
    dataset_fingerprint,
    evaluate_predictions,
    package_versions,
)
from adhd_dlip.services.models.config import CNNConfig, LSTMConfig
from adhd_dlip.services.models.data import load_sequence_data
from adhd_dlip.services.models.split import split_data, split_subjects

logger = logging.getLogger(__name__)


def fit_sequence_model[Config: CNNConfig | LSTMConfig](
    X_train: NDArray[np.float32],
    y_train: NDArray[np.int64],
    *,
    config: Config,
    build_model: Callable[[Config], keras.Sequential],
    validation_data: tuple[NDArray[np.float32], NDArray[np.int64]] | None,
    epochs: int,
    verbose: int = 2,
) -> tuple[keras.Sequential, keras.callbacks.History]:
    """Fit one sequence model, optionally using validation loss for early stopping."""
    model = build_model(config)
    callbacks = (
        [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            )
        ]
        if validation_data is not None
        else []
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    return model, history


def run_sequence_model[Config: CNNConfig | LSTMConfig](
    input_dir: Path,
    *,
    config: Config,
    build_model: Callable[[Config], keras.Sequential],
    model_name: str,
) -> tuple[keras.Sequential, RunResult]:
    """Fit on training participants, stop on validation loss, and evaluate on test."""
    dataset_id = dataset_fingerprint(input_dir)
    X, y, groups = load_sequence_data(input_dir)
    config = replace(config, input_length=X.shape[1], input_channels=X.shape[2])
    keras.backend.clear_session()
    keras.utils.set_random_seed(config.random_state)

    # Split the dataset
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X, y, groups, config.random_state
    )

    # Train the model
    model, history = fit_sequence_model(
        X_train,
        y_train,
        config=config,
        build_model=build_model,
        validation_data=(X_val, y_val),
        epochs=config.epochs,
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
    partitions = split_subjects(y, groups, config.random_state)
    result = RunResult(
        model=model_name,
        dataset_id=dataset_id,
        dataset_path=str(input_dir.resolve()),
        parameters=asdict(config),
        split={
            name: ids.tolist()
            for name, ids in zip(
                ("train", "validation", "test"), partitions, strict=True
            )
        },
        metrics=metrics,
        confusion=matrix,
        history={
            name: [float(v) for v in values] for name, values in history.history.items()
        },
        y_true=y_test.tolist(),
        y_prob=y_prob.tolist(),
        versions=package_versions(),
    )
    return model, result
