"""CLI adapter for standalone Optuna parameter searches."""

from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.adapters.cli.commands._models import Model
from adhd_dlip.services.models.config import TrialPooling


def command(
    model: Annotated[Model, typer.Option(help="Model to tune.")] = Model.cnn,
    input_dir: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Cleaned dataset directory."),
    ] = Path("data/cleaned"),
    output_dir: Annotated[
        Path, typer.Option(help="Directory for reusable tuning JSON artifacts.")
    ] = Path("tuning"),
    trials: Annotated[int, typer.Option(min=1, help="Optuna trial budget.")] = 10,
    epochs: Annotated[int, typer.Option(min=1, help="Maximum epochs per trial.")] = 50,
    pooling: Annotated[
        TrialPooling, typer.Option(help="Fixed trial pooling for this search.")
    ] = TrialPooling.attention,
    missingness_mask: Annotated[
        bool,
        typer.Option(
            "--missingness-mask/--no-missingness-mask",
            help="Include the missingness input channel throughout this search.",
        ),
    ] = True,
    seed: Annotated[
        int,
        typer.Option(min=0, max=2**32 - 1, help="Split, training, and search seed."),
    ] = 42,
) -> None:
    """Tune on validation participants and save parameters without test evaluation."""
    import json

    from adhd_dlip.services.experiments import (
        run_cnn_tuning,
        run_lstm_tuning,
        save_tuning,
    )

    tuner = run_cnn_tuning if model == Model.cnn else run_lstm_tuning
    result = tuner(
        input_dir,
        {
            "epochs": epochs,
            "random_state": seed,
            "pooling": pooling,
            "include_missingness_mask": missingness_mask,
        },
        n_trials=trials,
    )
    path = save_tuning(result, output_dir)
    typer.echo(f"Saved tuning: {path}")
    typer.echo(f"Best validation loss: {result.study['best_validation_loss']:.4f}")
    typer.echo(json.dumps(result.parameters, indent=2))
