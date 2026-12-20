"""Atomic writes for prepared artifacts and experiment records."""

import shutil
from collections.abc import Callable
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


def atomic_directory(path: Path, build: Callable[[Path], object]) -> Path:
    """Build a new directory under a temporary name and rename it once complete.

    An interruption then never leaves a partial directory that looks finished.
    """
    if path.exists():
        raise FileExistsError(f"Choose a new output directory; {path} exists.")
    partial = path.with_name(path.name + ".part")
    shutil.rmtree(partial, ignore_errors=True)
    build(partial)
    return partial.rename(path)
