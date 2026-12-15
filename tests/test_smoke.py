"""Smoke tests for the package and data CLI."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import CompletedProcess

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
    assert "features" in result.stdout
    assert "train" in result.stdout
    assert "tune" in result.stdout
    assert "compare" in result.stdout
    assert "dashboard" in result.stdout
    assert runner.invoke(app, ["process"]).exit_code == 2


def test_dashboard_cli_launches_the_packaged_app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def run(args, *, check):
        calls.append(args)
        return CompletedProcess(args, 0)

    monkeypatch.setattr(
        "adhd_dlip.adapters.cli.commands.dashboard.find_spec", lambda _: object()
    )
    monkeypatch.setattr("adhd_dlip.adapters.cli.commands.dashboard.subprocess.run", run)
    result = CliRunner().invoke(app, ["dashboard", "--port", "8502", "--headless"])

    assert result.exit_code == 0, result.output
    assert calls[0][1:4] == ["-m", "streamlit", "run"]
    assert Path(calls[0][4]).is_file()
    assert Path(calls[0][4]).parent.name == "dashboard"
    assert "--server.port=8502" in calls[0]
    assert "--server.headless=true" in calls[0]
