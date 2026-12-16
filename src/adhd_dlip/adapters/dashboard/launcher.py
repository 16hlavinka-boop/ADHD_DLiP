"""Launch the dashboard using the current Python environment."""

import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    """Load a local .env, start Streamlit, and forward supplied server options."""
    load_dotenv(Path.cwd() / ".env", override=False)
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
