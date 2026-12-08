"""Launch the packaged Streamlit dashboard using the current interpreter."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.adapters import dashboard as dashboard_package


def command(
    port: Annotated[
        int, typer.Option(min=1, max=65535, help="Local dashboard port.")
    ] = 8501,
    headless: Annotated[
        bool, typer.Option(help="Start without opening a browser.")
    ] = False,
) -> None:
    """Start the local dashboard for data preparation and model experiments."""
    if find_spec("streamlit") is None:
        raise ValueError(
            "Install the dashboard extra: uv run --extra dashboard adhd-dlip dashboard"
        )
    script = Path(dashboard_package.__file__).with_name("streamlit_app.py")
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(script),
                "--server.address=127.0.0.1",
                f"--server.port={port}",
                f"--server.headless={str(headless).lower()}",
            ],
            check=False,
        )
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    raise typer.Exit(result.returncode)
