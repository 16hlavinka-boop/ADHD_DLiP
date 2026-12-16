"""Shared participant-bag fitting for CNN and LSTM models."""

from collections.abc import Callable

import keras
import numpy as np
from numpy.typing import NDArray

from adhd_dlip.services.modeling.keras.config import CNNConfig, LSTMConfig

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
