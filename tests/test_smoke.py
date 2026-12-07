"""Smoke tests for the package and data CLI."""

from importlib.metadata import PackageNotFoundError, version

from typer.testing import CliRunner

from adhd_dlip import __version__
from adhd_dlip.adapters.cli.app import app


def test_package_has_version():
    """Ensure the package exposes its installed distribution version."""
    try:
        installed_version = version("adhd-dlip")
    except PackageNotFoundError:
        installed_version = "0+unknown"

    assert __version__ == installed_version


def test_cli_lists_data_command():
    """Ensure the CLI exposes the data workflow without the scaffold demo."""
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "data" in result.stdout
    assert "train" in result.stdout
    assert runner.invoke(app, ["process"]).exit_code == 2
