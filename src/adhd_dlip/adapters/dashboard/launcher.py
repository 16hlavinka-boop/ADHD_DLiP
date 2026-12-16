"""Launch the dashboard using the current Python environment."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Start Streamlit and forward any supplied server options."""
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).with_name("streamlit_app.py")),
                *sys.argv[1:],
            ]
        )
    )
