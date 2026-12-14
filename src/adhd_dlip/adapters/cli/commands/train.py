"""CLI adapter for training and saving model experiments."""

from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.adapters.cli.commands._models import Model
from adhd_dlip.services.models.config import TrialPooling


def command(
    model: Annotated[
        Model | None,
        typer.Option(help="cnn or lstm; inferred from --tuning, otherwise cnn."),
    ] = None,
    input_dir: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Cleaned dataset directory."),
    ] = Path("data/cleaned"),
    output_dir: Annotated[
        Path, typer.Option(help="Directory for evaluated run JSON records.")
    ] = Path("results"),
    tuning: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Saved tuning JSON artifact."),
    ] = None,
    epochs: Annotated[
        int | None,
        typer.Option(min=1, help="Maximum epochs; defaults from model or tuning."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Participants per training batch; defaults from model or tuning.",
        ),
    ] = None,
    subsample_factor: Annotated[
        int | None,
        typer.Option(min=1, help="Samples to average; defaults from model or tuning."),
    ] = None,
    pooling: Annotated[
        TrialPooling | None,
        typer.Option(help="Trial pooling; defaults from model or tuning."),
    ] = None,
    missingness_mask: Annotated[
        bool | None,
        typer.Option(
            "--missingness-mask/--no-missingness-mask",
            help="Missingness input channel; defaults from model or tuning.",
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option(
            min=0,
            max=2**32 - 1,
            help="Split/training seed; defaults from model or tuning.",
        ),
    ] = None,
) -> None:
    """Train CNN or LSTM, evaluate on held-out participants, and save the run."""
    from adhd_dlip.services.experiments import (
        load_tuning,
        run_cnn_experiment,
        run_lstm_experiment,
        save_run,
    )

    saved = load_tuning(tuning) if tuning is not None else None
    if model is None:
        model = Model.lstm if saved is not None and saved.model == "LSTM" else Model.cnn
    if saved is not None and saved.model != (
        "1D CNN" if model == Model.cnn else "LSTM"
    ):
        raise typer.BadParameter("--model must match the saved tuning result.")
    parameters = dict(saved.parameters) if saved is not None else {}
    for name, value in (
        ("batch_size", batch_size),
        ("subsample_factor", subsample_factor),
        ("pooling", pooling),
        ("include_missingness_mask", missingness_mask),
    ):
        if saved is not None and value is not None and value != parameters[name]:
            raise typer.BadParameter(f"{name} must match the saved tuning result.")
    for name, value in (
        ("epochs", epochs),
        ("batch_size", batch_size),
        ("subsample_factor", subsample_factor),
        ("pooling", pooling),
        ("include_missingness_mask", missingness_mask),
        ("random_state", seed),
    ):
        if value is not None:
            parameters[name] = value
    runner = run_cnn_experiment if model == Model.cnn else run_lstm_experiment
    result = runner(input_dir, parameters, tuning=saved)
    path = save_run(result, output_dir)
    typer.echo(f"Saved run: {path}")
    for name, metric in result.metrics.items():
        score = f"{metric:.3f}" if name == "ROC-AUC" else f"{metric:.1%}"
        typer.echo(f"{name}: {score}")
    typer.echo(
        f"Participant-level test scores use {result.parameters['pooling']} pooling "
        "over trial features."
    )
    typer.echo("Test confusion matrix (participant count and % within each class):")
    for name, row in zip(("Control", "ADHD"), result.confusion, strict=True):
        total = sum(row)
        cells = [
            f"{count} ({count / total:.1%})" if total else f"{count} (—)"
            for count in row
        ]
        typer.echo(
            f"Actual {name}: predicted control {cells[0]}, predicted ADHD {cells[1]}"
        )
