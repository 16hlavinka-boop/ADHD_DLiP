"""Pupil-data preparation, feature extraction, and model experiments."""

from importlib.metadata import PackageNotFoundError, version

try:
    # Package metadata is the version source of truth after installation.
    __version__ = version("adhd-dlip")
except PackageNotFoundError:
    # Source-tree imports can occur before the project is installed.
    __version__ = "0+unknown"

# Keep the public import surface explicit so downstream users can see which
# names are intended to be stable.
__all__ = ["__version__"]
