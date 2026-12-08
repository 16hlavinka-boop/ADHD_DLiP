"""Build, train, and evaluate a baseline CNN on cleaned pupil data."""

import logging
from dataclasses import asdict, replace
from pathlib import Path

import keras
from keras import layers
from sklearn.metrics import classification_report

from adhd_dlip.services.experiments import (
    RunResult,
    dataset_fingerprint,
    evaluate_predictions,
    package_versions,
)
from adhd_dlip.services.models.config import CNNConfig
from adhd_dlip.services.models.data import load_cnn_data
from adhd_dlip.services.models.split import split_data, split_subjects

logger = logging.getLogger(__name__)


def build_cnn(config: CNNConfig) -> keras.Sequential:

    model = keras.Sequential()

    # Input layer
    model.add(keras.Input(shape=(config.input_length, config.input_channels)))

    # Convolutional blocks
    for filters, kernel_size in zip(config.filters, config.kernel_sizes, strict=True):
        model.add(
            layers.Conv1D(
                filters=filters,
                kernel_size=kernel_size,
                activation=config.activation,
                padding="same",
            )
        )

        model.add(layers.MaxPooling1D(pool_size=config.pool_size))

    # Summarize the feature maps
    model.add(layers.GlobalAveragePooling1D())

    # Reduce overfitting
    model.add(layers.Dropout(config.dropout))

    # Binary classification
    model.add(layers.Dense(1, activation="sigmoid"))

    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    return model


def train_cnn(
    input_dir: Path = Path("data/cleaned"), *, config: CNNConfig | None = None
) -> keras.Sequential:
    """Train with participant-separated validation and log test-set metrics."""
    model, _ = run_cnn(input_dir, config=config)
    return model


def run_cnn(
    input_dir: Path = Path("data/cleaned"), *, config: CNNConfig | None = None
) -> tuple[keras.Sequential, RunResult]:
    """Train the CNN and return a reusable experiment record alongside the model."""
    dataset_id = dataset_fingerprint(input_dir)
    X, y, groups = load_cnn_data(input_dir)
    config = replace(
        config or CNNConfig(), input_length=X.shape[1], input_channels=X.shape[2]
    )
    keras.backend.clear_session()
    keras.utils.set_random_seed(config.random_state)

    # Split the dataset
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X, y, groups, config.random_state
    )

    # Build the model
    model = build_cnn(config)

    # Stop training when validation loss stops improving
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    # Train the model
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=[early_stopping],
        verbose=2,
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
        model="1D CNN",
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
