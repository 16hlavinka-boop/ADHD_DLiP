"""Model parameters and defaults shared by library callers and adapters."""

from dataclasses import dataclass
from enum import StrEnum

DEFAULT_RANDOM_STATE = 42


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
