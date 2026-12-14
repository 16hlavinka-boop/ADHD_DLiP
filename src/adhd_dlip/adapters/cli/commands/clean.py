"""CLI adapter for cleaning prepared pupil data."""

from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.services.preprocessing import clean_dataset


def command(
    input_dir: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Prepared dataset directory."),
    ] = Path("data/prepared"),
    output_dir: Annotated[
        Path,
        typer.Option(help="New directory for cleaned signals and trial metadata."),
    ] = Path("data/cleaned"),
    max_gap: Annotated[
        int, typer.Option(min=0, help="Maximum internal gap to fill, in input samples.")
    ] = 500,
) -> None:
    """Remove empty trials and fill short gaps, preserving the full resolution."""
    destination = clean_dataset(
        input_dir,
        output_dir,
        max_gap=max_gap,
    )
    typer.echo(f"Saved cleaned signals and trial metadata to {destination}")
