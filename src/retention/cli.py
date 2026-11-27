"""Command-line entry point: ``uv run retention --help``.

Commands for later phases (fetch, features, audit, bench, app) are added as each phase lands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from retention import __version__
from retention.config import DEFAULT_CONFIG_PATH, ConfigError, load_config

app = typer.Typer(
    name="retention",
    help="Leakage-audited customer-retention study.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def config(
    path: Annotated[
        Path, typer.Option("--path", "-p", help="Config file to validate and print.")
    ] = DEFAULT_CONFIG_PATH,
) -> None:
    """Validate a study config file and print the resolved values."""
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"horizon_days = {cfg.horizon_days}")
    typer.echo(f"seed         = {cfg.seed}")
