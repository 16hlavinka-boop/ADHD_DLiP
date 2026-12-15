"""CLI adapter for listing and comparing saved model experiments."""

from pathlib import Path
from typing import Annotated

import typer


def command(
    run_ids: Annotated[
        list[str] | None,
        typer.Argument(help="Run IDs to compare; omit to list available runs."),
    ] = None,
    runs_dir: Annotated[
        Path, typer.Option(help="Directory containing evaluated run records.")
    ] = Path("results"),
    output: Annotated[
        Path | None, typer.Option(help="Write the comparison table as CSV.")
    ] = None,
    roc_output: Annotated[
        Path | None, typer.Option(help="Write interactive ROC curves as offline HTML.")
    ] = None,
) -> None:
    """List saved runs, or compare explicit run IDs with matching data and splits."""
    import pandas as pd  # type: ignore[import-untyped]

    from adhd_dlip.experiments.comparison import compare_runs, load_comparison_runs
    from adhd_dlip.experiments.records import NestedCVRunResult

    runs, errors = load_comparison_runs(runs_dir)
    for error in errors:
        typer.echo(f"Skipped unreadable run: {error}", err=True)
    if not run_ids:
        if output is not None or roc_output is not None:
            raise typer.BadParameter("Specify run IDs when exporting a comparison.")
        if not runs:
            typer.echo(f"No saved runs in {runs_dir}.")
            return
        listing = pd.DataFrame(
            [
                {
                    "Run": run.run_id,
                    "Model": run.model,
                    "Validation": "Nested CV"
                    if isinstance(run, NestedCVRunResult)
                    else "Single split",
                    "Comparison": run.comparison_key[:8],
                    "Created": run.created_at,
                }
                for run in runs
            ]
        )
        typer.echo(listing.to_string(index=False))
        typer.echo(
            "Matching Comparison values identify the same source, splits, and protocol."
        )
        return
    by_id = {run.run_id: run for run in runs}
    missing = [run_id for run_id in run_ids if run_id not in by_id]
    if missing:
        raise typer.BadParameter(f"Unknown run IDs: {', '.join(missing)}")
    table, figure = compare_runs([by_id[run_id] for run_id in run_ids])
    evaluation_run = by_id[run_ids[0]]
    display = table.copy()
    for column in (
        "Accuracy",
        "Balanced accuracy",
        "Accuracy SD",
        "Balanced accuracy SD",
    ):
        if column in display:
            display[column] = display[column].map("{:.1%}".format)
    typer.echo(
        display.to_string(
            index=False, float_format=lambda value: f"{value:.3f}", na_rep="—"
        )
    )
    if isinstance(evaluation_run, NestedCVRunResult):
        typer.echo(
            "Means and sample standard deviations across outer folds; "
            "ROC curves pool out-of-fold participant predictions."
        )
    elif evaluation_run.evaluation_unit == "participant":
        typer.echo(
            "Single-split participant-level scores; aggregation is shown per run."
        )
    else:
        typer.echo("Single-split trial-level scores.")
    if (
        output is not None
        and roc_output is not None
        and output.resolve() == roc_output.resolve()
    ):
        raise typer.BadParameter("CSV and ROC outputs must use different files.")
    for path in (output, roc_output):
        if path is not None and path.exists():
            raise FileExistsError(f"Choose a new output file; {path} exists.")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as stream:
            table.to_csv(stream, index=False)
        typer.echo(f"Saved comparison: {output}")
    if roc_output is not None:
        roc_output.parent.mkdir(parents=True, exist_ok=True)
        with roc_output.open("x", encoding="utf-8") as stream:
            stream.write(figure.to_html(full_html=True, include_plotlyjs=True))
        typer.echo(f"Saved ROC curves: {roc_output}")
