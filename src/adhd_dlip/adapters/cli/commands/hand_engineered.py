"""CLI adapter for preparing the saved hand-engineered feature dataset."""

from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.services.models.feature_data import (
    DEFAULT_FEATURE_DATASET_DIR,
    FEATURE_DATA_FILENAME,
    prepare_feature_dataset,
)


def command(
    input_dir: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Prepared pupil-signal data."),
    ] = Path("data/prepared"),
    output_dir: Annotated[
        Path,
        typer.Option(help="Separate directory for the engineered feature table."),
    ] = DEFAULT_FEATURE_DATASET_DIR,
) -> None:
    """Extract and save hand-engineered features for baseline experiments."""

    typer.echo(
        f"Extracting features from {input_dir} to "
        f"{output_dir / FEATURE_DATA_FILENAME}. "
        "The feature file is written after extraction completes."
    )

    def report_progress(completed: int, total: int) -> None:
        typer.echo(f"Processed {completed:,} of {total:,} trials.")

    feature_path = prepare_feature_dataset(
        input_dir,
        output_dir,
        progress_callback=report_progress,
    )
    typer.echo(f"Saved hand-engineered features to {feature_path}")
