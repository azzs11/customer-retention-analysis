"""Load study parameters from ``configs/*.toml``.

All tunable numbers (prediction horizon, seeds, later cutoffs and thresholds) are read from
configuration so that no magic number lives inside a function.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.toml"


class ConfigError(ValueError):
    """Raised when a configuration file is missing a key or holds an invalid value."""


@dataclass(frozen=True, slots=True)
class StudyConfig:
    """Parameters that define the prediction task."""

    horizon_days: int
    seed: int

    def __post_init__(self) -> None:
        """Reject values that would make the task meaningless."""
        if self.horizon_days <= 0:
            msg = f"study.horizon_days must be a positive integer, got {self.horizon_days}"
            raise ConfigError(msg)
        if self.seed < 0:
            msg = f"study.seed must be non-negative, got {self.seed}"
            raise ConfigError(msg)


def _require_int(table: dict[str, Any], key: str, section: str) -> int:
    if key not in table:
        msg = f"missing required key '{section}.{key}'"
        raise ConfigError(msg)
    value = table[key]
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"'{section}.{key}' must be an integer, got {type(value).__name__}"
        raise ConfigError(msg)
    return value


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> StudyConfig:
    """Read and validate a study configuration file."""
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except FileNotFoundError as exc:
        msg = f"config file not found: {path}"
        raise ConfigError(msg) from exc
    except tomllib.TOMLDecodeError as exc:
        msg = f"config file is not valid TOML: {path}: {exc}"
        raise ConfigError(msg) from exc

    study: Any = raw.get("study")
    if not isinstance(study, dict):
        msg = f"missing required table '[study]' in {path}"
        raise ConfigError(msg)
    table: dict[str, Any] = dict(study)  # pyright: ignore[reportUnknownArgumentType]
    return StudyConfig(
        horizon_days=_require_int(table, "horizon_days", "study"),
        seed=_require_int(table, "seed", "study"),
    )
