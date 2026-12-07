import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from adhd_dlip.services.models.config import CNNConfig
from adhd_dlip.services.models.split import split_data

# Preprocessed and cleaned pupil measurements
X = np.load("data/cleaned/X.npy")

# Preprocessed and cleaned labels and participant information
trials = pd.read_parquet("data/cleaned/trials.parquet")

# Inspect the data
print("X shape:", X.shape)
print("Trials shape:", trials.shape)
print("Columns:", trials.columns.tolist())
print(trials.head())

# Check for missing values
print("Missing values:", np.isnan(X).sum())

# Align pupil measurements with trial metadata
X = X[trials["signal_row"].to_numpy()]

# Extract labels and participant IDs
y = trials["adhd_label"].to_numpy()
groups = trials["subject_id"].to_numpy()

# Inspect participants and classes
print("Number of participants:", len(np.unique(groups)))
print("Class distribution:")
print(trials["adhd_label"].value_counts())

# Inspect missing values
print("Percentage missing:", np.isnan(X).mean() * 100)

print("Trials containing missing values:", np.isnan(X).any(axis=1).sum())

print("Trials without missing values:", (~np.isnan(X).any(axis=1)).sum())

# Inspect medication status
print("Medication status:")
print(trials["on_medication"].value_counts(dropna=False))

# Temporary imputation for CNN baseline: NA's tbd
# Replace remaining missing values with zero
X = np.nan_to_num(X, nan=0.0)

# Convert measurements to 32-bit floating-point precision
# for memory-efficient neural network training
X = X.astype(np.float32)

# Add the channel dimension required by Keras Conv1D
# Shape: (n_trials, n_timepoints, n_channels)
# (7252, 1600) -> (7252, 1600, 1)
X = X[..., np.newaxis]

print("CNN input shape:", X.shape)


def build_cnn(config: CNNConfig):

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


if __name__ == "__main__":
    config = CNNConfig()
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
    )

    # Predict ADHD probabilities on the test set
    y_prob = model.predict(X_test).ravel()

    # Convert probabilities into binary predictions
    y_pred = (y_prob >= 0.5).astype(int)

    # Evaluate model performance
    print("\n--- TEST RESULTS ---")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Balanced accuracy:", balanced_accuracy_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("Classification report:")
    print(
        classification_report(
            y_test, y_pred, target_names=["Control", "ADHD"], zero_division=0
        )
    )
