"""CLI adapter for training and evaluating the baseline CNN."""

from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.services.models.config import CNNConfig


def command(
    input_dir: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Cleaned dataset directory."),
    ] = Path("data/cleaned"),
    epochs: Annotated[
        int, typer.Option(min=1, help="Maximum number of training epochs.")
    ] = CNNConfig.epochs,
    batch_size: Annotated[
        int, typer.Option(min=1, help="Trials per training batch.")
    ] = CNNConfig.batch_size,
    seed: Annotated[
        int, typer.Option(min=0, help="Random seed for splitting and training.")
    ] = CNNConfig.random_state,
) -> None:
    """Train the CNN and evaluate it on held-out participants."""
    from adhd_dlip.services.models.cnn import train_cnn

    train_cnn(
        input_dir,
        config=CNNConfig(epochs=epochs, batch_size=batch_size, random_state=seed),
    )
