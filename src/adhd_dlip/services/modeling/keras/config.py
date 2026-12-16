"""Model parameters and defaults shared by library callers and adapters."""

import math
from dataclasses import dataclass
from enum import StrEnum

from adhd_dlip.services.modeling.config import DEFAULT_RANDOM_STATE


class TrialPooling(StrEnum):
    attention = "attention"
    mean = "mean"


def cnn_filter_profile(base_filters: int, layers: int) -> tuple[int, ...]:
    """Double convolutional width per block, capped at 128 filters."""
    return tuple(min(base_filters * 2**index, 128) for index in range(layers))


@dataclass
class SequenceConfig:
    """Shared sequence input and fitting settings."""

    # Input dimensions are inferred from the dataset during fitting.
    input_length: int = 1600
    input_channels: int = 2
    subsample_factor: int = 5
    include_missingness_mask: bool = True
    pooling: TrialPooling = TrialPooling.attention
    dropout: float = 0.3
    learning_rate: float = 0.001
    batch_size: int = 1
    epochs: int = 50
    patience: int = 5
    random_state: int = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        self.input_channels = 2 if self.include_missingness_mask else 1
        self.pooling = TrialPooling(self.pooling)


@dataclass
class CNNConfig(SequenceConfig):
    """Convolutional architecture and shared fitting defaults."""

    n_layers: int = 3
    filters: tuple[int, ...] = cnn_filter_profile(16, 10)
    kernel_sizes: tuple[int, ...] = (7, 5) + (3,) * 8
    activation: str = "relu"
    pool_size: int = 2


@dataclass
class LSTMConfig(SequenceConfig):
    """Recurrent architecture and shared fitting defaults."""

    n_layers: int = 1
    units: int = 32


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
