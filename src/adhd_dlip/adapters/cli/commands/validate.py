"""CLI adapter for nested participant-level validation with Optuna."""

from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.adapters.cli.commands._models import Model
from adhd_dlip.services.models.config import TrialPooling


def command(
    model: Annotated[Model, typer.Option(help="Model to validate.")] = Model.cnn,
    input_dir: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Cleaned dataset directory."),
    ] = Path("data/cleaned"),
    output_dir: Annotated[
        Path, typer.Option(help="Parent directory for nested-cv JSON records.")
    ] = Path("results"),
    outer_folds: Annotated[
        int, typer.Option(min=2, help="Outer participant folds for test evaluation.")
    ] = 5,
    inner_folds: Annotated[
        int,
        typer.Option(min=2, help="Inner participant folds for parameter selection."),
    ] = 3,
    trials: Annotated[
        int, typer.Option(min=1, help="Optuna trial budget per outer fold.")
    ] = 10,
    epochs: Annotated[int, typer.Option(min=1, help="Maximum epochs per fit.")] = 50,
    pooling: Annotated[
        TrialPooling, typer.Option(help="Fixed trial pooling throughout validation.")
    ] = TrialPooling.attention,
    missingness_mask: Annotated[
        bool,
        typer.Option(
            "--missingness-mask/--no-missingness-mask",
            help="Include the missingness input channel throughout validation.",
        ),
    ] = True,
    seed: Annotated[
        int,
        typer.Option(min=0, max=2**32 - 1, help="Split, training, and search seed."),
    ] = 42,
) -> None:
    """Tune in inner folds, refit, and evaluate CNN or LSTM on outer folds."""
    from adhd_dlip.services.experiments import (
        run_nested_cnn_experiment,
        run_nested_lstm_experiment,
        save_nested_cv_run,
    )

    runner = (
        run_nested_cnn_experiment if model == Model.cnn else run_nested_lstm_experiment
    )
    result = runner(
        input_dir,
        {
            "epochs": epochs,
            "random_state": seed,
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "pooling": pooling,
            "include_missingness_mask": missingness_mask,
        },
        n_trials=trials,
    )
    path = save_nested_cv_run(result, output_dir)
    typer.echo(f"Saved nested-CV run: {path}")
    for name, (average, spread) in result.metrics_summary.items():
        score = (
            f"{average:.3f} ± {spread:.3f}"
            if name == "ROC-AUC"
            else f"{average:.1%} ± {spread:.1%}"
        )
        typer.echo(f"{name}: {score}")
    typer.echo(
        "Participant-level scores; mean ± sample standard deviation across folds."
    )
    for fold in result.folds:
        typer.echo(
            f"Fold {fold.outer_fold}: {len(fold.test_subjects)} test participants · "
            f"inner validation loss {fold.study['best_validation_loss']:.4f} · "
            f"{fold.selected_epochs} epochs"
        )
