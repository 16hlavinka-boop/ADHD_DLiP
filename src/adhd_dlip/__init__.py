"""Public Python package for ADHD_DLiP.

The package exports the small public API that other Python code can import.
Implementation details live in named modules and subpackages such as
``services``.
"""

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
