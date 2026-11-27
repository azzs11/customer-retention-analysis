from pathlib import Path

from typer.testing import CliRunner

from retention import __version__
from retention.cli import app

runner = CliRunner()


def test_version_prints_package_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_config_prints_resolved_values() -> None:
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "horizon_days = 90" in result.stdout


def test_config_reports_errors_and_exits_nonzero(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[study]\nhorizon_days = 0\nseed = 1\n", encoding="utf-8")
    result = runner.invoke(app, ["config", "--path", str(bad)])
    assert result.exit_code == 1
    assert "positive integer" in result.stderr


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output
