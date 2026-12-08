from dataclasses import dataclass


@dataclass
class CNNConfig:
    # Input dimensions
    input_length: int = 1600  # Determined by dataset
    input_channels: int = 1  # Pupil diameter signal

    # Convolutional layers
    filters: tuple[int, ...] = (16, 32, 64)  # Increasing feature capacity
    kernel_sizes: tuple[int, ...] = (7, 5, 3)  # Temporal window sizes
    activation: str = "relu"
    pool_size: int = 2  # Halve temporal dimension

    # Regularization
    dropout: float = 0.3  # Moderate regularization

    # Training parameters
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 50  # Maximum number of epochs
    random_state: int = 42  # Reproducibility


@dataclass
class LSTMConfig:
    input_length: int = 1600
    input_channels: int = 1
    units: int = 32
    dropout: float = 0.3
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 50
    random_state: int = 42
