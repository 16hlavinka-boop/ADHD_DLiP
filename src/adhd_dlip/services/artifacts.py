"""Atomic writes for prepared artifacts and experiment records."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_write(path: Path, content: bytes) -> None:
    """Replace a file only after its complete contents have been written."""
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
