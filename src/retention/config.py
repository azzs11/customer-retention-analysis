"""Load study parameters from ``configs/*.toml``.

All tunable numbers (prediction horizon, seeds, later cutoffs and thresholds) are read from
configuration so that no magic number lives inside a function.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from retention.paths import CONFIG_DIR

DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.toml"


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
    raw = _read_toml(path)

    study: Any = raw.get("study")
    if not isinstance(study, dict):
        msg = f"missing required table '[study]' in {path}"
        raise ConfigError(msg)
    table: dict[str, Any] = dict(study)  # pyright: ignore[reportUnknownArgumentType]
    return StudyConfig(
        horizon_days=_require_int(table, "horizon_days", "study"),
        seed=_require_int(table, "seed", "study"),
    )


DEFAULT_DATA_CONFIG_PATH = CONFIG_DIR / "data.toml"


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Where the raw data comes from and which rows cleaning removes."""

    url: str
    sha256: str
    member: str
    non_product_codes: tuple[str, ...]
    non_product_prefixes: tuple[str, ...]


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except FileNotFoundError as exc:
        msg = f"config file not found: {path}"
        raise ConfigError(msg) from exc
    except tomllib.TOMLDecodeError as exc:
        msg = f"config file is not valid TOML: {path}: {exc}"
        raise ConfigError(msg) from exc


def _table(raw: dict[str, Any], name: str, path: Path) -> dict[str, Any]:
    value: Any = raw.get(name)
    if not isinstance(value, dict):
        msg = f"missing required table '[{name}]' in {path}"
        raise ConfigError(msg)
    return dict(value)  # pyright: ignore[reportUnknownArgumentType]


def _require_str(table: dict[str, Any], key: str, section: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        msg = f"'{section}.{key}' must be a non-empty string"
        raise ConfigError(msg)
    return value


def _require_str_list(table: dict[str, Any], key: str, section: str) -> tuple[str, ...]:
    value: Any = table.get(key, [])
    items: list[Any] = value if isinstance(value, list) else [None]  # pyright: ignore[reportUnknownVariableType]
    if not all(isinstance(v, str) for v in items):
        msg = f"'{section}.{key}' must be a list of strings"
        raise ConfigError(msg)
    return tuple(str(v) for v in items)


def load_data_config(path: Path = DEFAULT_DATA_CONFIG_PATH) -> DataConfig:
    """Read and validate the data provenance and cleaning configuration."""
    raw = _read_toml(path)
    source = _table(raw, "source", path)
    cleaning = _table(raw, "cleaning", path)
    sha = _require_str(source, "sha256", "source").lower()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        msg = "'source.sha256' must be a 64-character hex digest"
        raise ConfigError(msg)
    return DataConfig(
        url=_require_str(source, "url", "source"),
        sha256=sha,
        member=_require_str(source, "member", "source"),
        non_product_codes=_require_str_list(cleaning, "non_product_codes", "cleaning"),
        non_product_prefixes=_require_str_list(cleaning, "non_product_prefixes", "cleaning"),
    )


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """Thresholds for the Leakage Auditor and the autopsy's honest cutoff."""

    derivation_fail: float
    oracle_warn: float
    oracle_fail: float
    shuffle_margin: float
    shuffle_folds: int
    too_good: float
    honest_cutoff: date
    legacy_start: date

    def __post_init__(self) -> None:
        """Keep thresholds inside the ranges where they mean something."""
        for name in ("derivation_fail", "oracle_warn", "oracle_fail", "too_good"):
            value = getattr(self, name)
            if not 0.5 < value <= 1.0:
                msg = f"audit.{name} must be in (0.5, 1], got {value}"
                raise ConfigError(msg)
        if self.oracle_warn > self.oracle_fail:
            msg = "audit.oracle_warn must not exceed audit.oracle_fail"
            raise ConfigError(msg)
        if not 0.0 < self.shuffle_margin < 0.5:
            msg = f"audit.shuffle_margin must be in (0, 0.5), got {self.shuffle_margin}"
            raise ConfigError(msg)
        if self.shuffle_folds < 2:
            msg = f"audit.shuffle_folds must be at least 2, got {self.shuffle_folds}"
            raise ConfigError(msg)


def _require_float(table: dict[str, Any], key: str, section: str) -> float:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"'{section}.{key}' must be a number"
        raise ConfigError(msg)
    return float(value)


def load_audit_config(path: Path = DEFAULT_CONFIG_PATH) -> AuditConfig:
    """Read the ``[audit]`` and ``[autopsy]`` tables."""
    raw = _read_toml(path)
    audit = _table(raw, "audit", path)
    autopsy = _table(raw, "autopsy", path)
    dates: dict[str, date] = {}
    for key in ("honest_cutoff", "legacy_start"):
        value = autopsy.get(key)
        if not isinstance(value, date) or isinstance(value, datetime):
            msg = f"'autopsy.{key}' must be a TOML date (YYYY-MM-DD)"
            raise ConfigError(msg)
        dates[key] = value
    return AuditConfig(
        derivation_fail=_require_float(audit, "derivation_fail", "audit"),
        oracle_warn=_require_float(audit, "oracle_warn", "audit"),
        oracle_fail=_require_float(audit, "oracle_fail", "audit"),
        shuffle_margin=_require_float(audit, "shuffle_margin", "audit"),
        shuffle_folds=_require_int(audit, "shuffle_folds", "audit"),
        too_good=_require_float(audit, "too_good", "audit"),
        honest_cutoff=dates["honest_cutoff"],
        legacy_start=dates["legacy_start"],
    )
