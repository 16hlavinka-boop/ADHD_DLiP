"""Check the installed package metadata."""

from importlib.metadata import PackageNotFoundError, version

from adhd_dlip import __version__


def test_package_has_version():
    """Ensure the package exposes its installed distribution version."""
    try:
        installed_version = version("adhd-dlip")
    except PackageNotFoundError:
        installed_version = "0+unknown"

    assert __version__ == installed_version
