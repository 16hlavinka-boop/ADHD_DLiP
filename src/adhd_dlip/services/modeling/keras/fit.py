"""Shared Keras fitting and validation-based early stopping."""

from collections.abc import Callable

import keras
import numpy as np
from numpy.typing import NDArray

from adhd_dlip.services.modeling.keras.config import KerasConfig
from adhd_dlip.services.modeling.keras.inputs import ModelInputs
from adhd_dlip.services.modeling.progress import EpochCallback


def fit_model[Config: KerasConfig](
    candidate: Config,
    build_model: Callable[[Config], keras.Model],
    X_train: ModelInputs,
    y_train: NDArray[np.int64],
    X_val: ModelInputs | None = None,
    y_val: NDArray[np.int64] | None = None,
    *,
    verbose: int = 2,
    on_epoch: EpochCallback | None = None,
) -> tuple[keras.Model, dict[str, list[float]]]:
    """Fit inputs for fixed epochs, or restore the best weights when validating."""
    if (X_val is None) != (y_val is None):
        raise ValueError("Validation inputs and labels must be supplied together.")
    keras.backend.clear_session()
    keras.utils.set_random_seed(candidate.random_state)
    model = build_model(candidate)
    callbacks = []
    if X_val is not None:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=candidate.patience,
                restore_best_weights=True,
            )
        )
    if on_epoch is not None:

        def report_epoch(epoch: int, logs: dict[str, float] | None = None) -> None:
            on_epoch(
                epoch + 1, {name: float(value) for name, value in (logs or {}).items()}
            )

        callbacks.append(keras.callbacks.LambdaCallback(on_epoch_end=report_epoch))
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val) if X_val is not None else None,
        epochs=candidate.epochs,
        batch_size=candidate.batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    return model, {
        name: [float(value) for value in values]
        for name, values in history.history.items()
    }
