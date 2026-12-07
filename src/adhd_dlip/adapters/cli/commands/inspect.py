"""CLI adapter for pupil-data inspection and styled PNG plots."""

import webbrowser
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from typing import Annotated

import typer
from plotly.io import write_images

from adhd_dlip.services.preprocessing.missing_values_inspection import (
    inspect_dataset,
    plot_inspection,
)


def command(
    input_dir: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            help=(
                "Dataset directory; defaults to data/cleaned if present, "
                "else data/prepared."
            ),
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(help="Save quality.png and groups.png here."),
    ] = None,
    max_gap: Annotated[
        float | None,
        typer.Option(
            min=0,
            help="Short-gap limit in current samples; defaults from cleaning or 500.",
        ),
    ] = None,
    show: Annotated[
        bool | None,
        typer.Option(
            "--show/--no-show",
            help="Open both plots on one browser page; on without --output-dir.",
        ),
    ] = None,
) -> None:
    """Inspect missing values and normalization with styled Plotly plots."""
    if input_dir is None:
        cleaned = Path("data/cleaned")
        input_dir = cleaned if cleaned.is_dir() else Path("data/prepared")
    report = inspect_dataset(input_dir, max_gap=max_gap)
    summary = report.summary
    typer.echo(f"Dataset: {input_dir}")
    typer.echo(f"Trials: {summary['trials']} | Subjects: {summary['subjects']}")
    typer.echo(f"Samples per trial: {summary['samples_per_trial']}")
    typer.echo(f"Fully missing trials: {summary['fully_missing_trials']}")
    for metric in ("missing_fraction", "zero_fraction", "negative_fraction"):
        typer.echo(f"{metric.replace('_', ' ').capitalize()}: {summary[metric]:.2%}")
    typer.echo(f"Median gap length: {summary['median_gap_samples']:g} samples")
    typer.echo(f"Short-gap threshold: {summary['max_gap_samples']:g} samples")
    typer.echo("\nTrial normalization (ignoring missing samples):")
    normalization = (
        report.trials[["mean", "std"]].describe().loc[["mean", "std", "min", "max"]]
    )
    typer.echo(
        normalization.to_string(float_format=lambda value: f"{value:.3g}", na_rep="n/a")
    )
    typer.echo("\nSubject-level missingness comparisons (ADHD vs control):")
    typer.echo(
        report.comparisons.to_string(
            index=False, float_format=lambda value: f"{value:.3g}", na_rep="n/a"
        )
    )
    show = output_dir is None if show is None else show
    if show or output_dir is not None:
        figures = plot_inspection(report)
        plot_dir = (
            output_dir
            if output_dir is not None
            else Path(mkdtemp(prefix="adhd-inspection-"))
        )
        plot_dir.mkdir(parents=True, exist_ok=True)
        paths = [plot_dir / f"{name}.png" for name in ("quality", "groups")]
        write_images(fig=list(figures), file=paths, width=1400, scale=2)
        if output_dir is not None:
            for path in paths:
                typer.echo(f"Saved {path}")
        if show:
            with NamedTemporaryFile(
                mode="w",
                suffix=".html",
                prefix="adhd-inspection-",
                encoding="utf-8",
                delete=False,
            ) as page:
                page.write(
                    '<!doctype html><html><head><meta charset="utf-8">'
                    '<meta name="viewport" '
                    'content="width=device-width, initial-scale=1">'
                    "<title>Pupil data inspection</title></head><body>"
                )
                for path in paths:
                    page.write(
                        f'<img src="{path.resolve().as_uri()}" alt="{path.stem}" '
                        'style="display:block;width:100%;height:auto">'
                    )
                page.write("</body></html>")
            typer.echo(f"Plots: {page.name}")
            webbrowser.open_new_tab(Path(page.name).as_uri())
