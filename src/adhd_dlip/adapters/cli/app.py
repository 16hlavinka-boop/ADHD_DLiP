"""Typer command-line application for ADHD_DLiP.

The CLI adapter translates command-line input into calls to reusable project
services. Command modules stay small so they are easy to test separately from
terminal formatting.
"""

import logging

import typer

from adhd_dlip.adapters.cli.commands import (
    clean,
    compare,
    dashboard,
    data,
    hand_engineered,
    inspect,
    train,
    tune,
    validate,
)

# The Typer app is the command registry. Add new commands by importing their
# modules and registering them below.
app = typer.Typer(
    help=(
        "A research prototype comparing neural networks and an LLM on ADHD "
        "classification from children's pupil responses."
    )
)


@app.callback()
def root() -> None:
    """Run the application's subcommands."""


app.command(name="data")(data.command)
app.command(name="features")(hand_engineered.command)
app.command(name="inspect")(inspect.command)
app.command(name="clean")(clean.command)
app.command(name="train")(train.command)
app.command(name="tune")(tune.command)
app.command(name="validate")(validate.command)
# Show the standard option terminator to separate bracketed placeholders in docs.
app.command(name="compare", options_metavar="[OPTIONS] --")(compare.command)
app.command(name="dashboard")(dashboard.command)


def main() -> None:
    """Run the command-line application."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in ("kaleido", "choreographer"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        app()
    except (OSError, ValueError, KeyError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise SystemExit(1) from error
