"""Default search spaces and experiment budgets, independent of Optuna and UI."""

import math
from dataclasses import dataclass

DEFAULT_TRIALS = 10
DEFAULT_OUTER_FOLDS = 5
DEFAULT_INNER_FOLDS = 3

SHARED_TUNED_PARAMETERS = (
    "learning_rate",
    "dropout",
    "batch_size",
    "subsample_factor",
    "n_layers",
)


def _positive_choices(values: tuple[int, ...], name: str) -> None:
    if not values or any(type(value) is not int or value < 1 for value in values):
        raise ValueError(f"{name} must contain positive integer choices.")


@dataclass(frozen=True)
class _SequenceSearchSpace:
    n_layers: tuple[int, int]
    learning_rate: tuple[float, float] = (1e-4, 1e-2)
    dropout: tuple[float, float] = (0.1, 0.5)
    dropout_step: float | None = 0.1
    batch_size: tuple[int, ...] = (1, 2, 4)
    subsample_factor: tuple[int, ...] = (5, 16, 20)
    startup_trials: int = 3

    def __post_init__(self) -> None:
        lower, upper = self.learning_rate
        if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
            raise ValueError("Learning-rate bounds must be finite and positive.")
        lower, upper = self.dropout
        if not (
            math.isfinite(lower) and math.isfinite(upper) and 0 <= lower <= upper < 1
        ):
            raise ValueError("Dropout bounds must lie between 0 and 1, excluding 1.")
        if self.dropout_step is not None and (
            not math.isfinite(self.dropout_step) or self.dropout_step <= 0
        ):
            raise ValueError("Dropout step must be positive or None.")
        _positive_choices(self.batch_size, "Batch sizes")
        _positive_choices(self.subsample_factor, "Subsampling factors")
        _positive_choices(self.n_layers, "Layer bounds")
        if self.n_layers[0] > self.n_layers[1]:
            raise ValueError("Layer bounds must be ordered.")
        if type(self.startup_trials) is not int or self.startup_trials < 0:
            raise ValueError("Startup trials must be a non-negative integer.")


@dataclass(frozen=True)
class CNNSearchSpace(_SequenceSearchSpace):
    """CNN search defaults; depth is also limited by input length and pooling."""

    n_layers: tuple[int, int] = (1, 10)
    base_filters: tuple[int, ...] = (8, 16, 32)

    def __post_init__(self) -> None:
        super().__post_init__()
        _positive_choices(self.base_filters, "Base filters")


@dataclass(frozen=True)
class LSTMSearchSpace(_SequenceSearchSpace):
    """LSTM search defaults for recurrent depth and width."""

    n_layers: tuple[int, int] = (1, 5)
    units: tuple[int, ...] = (16, 32, 64)

    def __post_init__(self) -> None:
        super().__post_init__()
        _positive_choices(self.units, "LSTM units")
