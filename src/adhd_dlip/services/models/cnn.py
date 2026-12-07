"""Build, train, and evaluate a baseline CNN on cleaned pupil data."""

import logging
from pathlib import Path

import keras
from keras import layers
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from adhd_dlip.services.models.config import CNNConfig
from adhd_dlip.services.models.data import load_cnn_data
from adhd_dlip.services.models.split import split_data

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
    X, y, groups = load_cnn_data(input_dir)
    config = config or CNNConfig()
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
    model.fit(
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
    logger.info("Accuracy: %.4f", accuracy_score(y_test, y_pred))
    logger.info("Balanced accuracy: %.4f", balanced_accuracy_score(y_test, y_pred))
    logger.info("ROC-AUC: %.4f", roc_auc_score(y_test, y_prob))
    logger.info("Confusion matrix:\n%s", confusion_matrix(y_test, y_pred))
    logger.info(
        "Classification report:\n%s",
        classification_report(
            y_test, y_pred, target_names=["Control", "ADHD"], zero_division=0
        ),
    )
    return model
