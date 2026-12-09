from dataclasses import dataclass


@dataclass
class CNNConfig:
    # Model input dimensions after subsampling; inferred during training.
    input_length: int = 1600  # Determined by dataset
    input_channels: int = 2  # Pupil diameter and missingness mask
    subsample_factor: int = 5

    # Convolutional layers
    n_layers: int = 3
    filters: tuple[int, ...] = (16, 32, 64) + (128,) * 7
    kernel_sizes: tuple[int, ...] = (7, 5) + (3,) * 8
    activation: str = "relu"
    pool_size: int = 2  # Halve temporal dimension

    # Regularization
    dropout: float = 0.3  # Moderate regularization

    # Training parameters
    learning_rate: float = 0.001
    batch_size: int = 1
    epochs: int = 50  # Maximum number of epochs
    random_state: int = 42  # Reproducibility


@dataclass
class LSTMConfig:
    input_length: int = 1600
    input_channels: int = 1
    subsample_factor: int = 5
    n_layers: int = 1
    units: int = 32
    dropout: float = 0.3
    learning_rate: float = 0.001
    batch_size: int = 1
    epochs: int = 50
    random_state: int = 42
