"""Text-processing command for the Typer CLI adapter.

The command layer owns command-line arguments, help text, and terminal output.
It delegates project logic to the service layer so command behavior is easy to
test.
"""

import typer

from adhd_dlip.services.processing import process_text


def run(text: str) -> str:
    """Run the command logic without printing to the terminal.

    Parameters
    ----------
    text : str
        Input text to process.

    Returns
    -------
    str
        Processed output text.
    """
    # Keeping command logic in a pure helper makes it straightforward to test
    # without capturing terminal output.
    return process_text(text).output_text


def command(
    text: str = typer.Argument(
        "ADHD_DLiP",
        help="Text to process.",
    ),
) -> None:
    """Process text from the command line and print the result.

    Parameters
    ----------
    text : str
        Input text to process.
    """
    # Typer handles parsing and validation; the command only prints the service
    # result in a human-friendly way.
    typer.echo(run(text))
