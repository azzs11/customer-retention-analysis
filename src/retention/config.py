"""Load study parameters from ``configs/*.toml``.

All tunable numbers (prediction horizon, seeds, later cutoffs and thresholds) are read from
configuration so that no magic number lives inside a function.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from retention.paths import CONFIG_DIR

if TYPE_CHECKING:
    from retention.decide.engine import DecisionConfig
    from retention.reproduce import Tolerance
    from retention.segments import SegmentConfig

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
    refund_same_time_fail: float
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
        if not 0.0 < self.refund_same_time_fail < 1.0:
            msg = "audit.refund_same_time_fail must be in (0, 1)"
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
        refund_same_time_fail=_require_float(audit, "refund_same_time_fail", "audit"),
        honest_cutoff=dates["honest_cutoff"],
        legacy_start=dates["legacy_start"],
    )


DEFAULT_BENCH_CONFIG_PATH = CONFIG_DIR / "bench.toml"


@dataclass(frozen=True, slots=True)
class BenchConfig:
    """RetentionBench protocol settings."""

    test_cutoffs: tuple[date, ...]
    train_start: date
    train_step_days: int
    budgets: tuple[float, ...]
    ece_bins: int
    too_good_auc: float

    def __post_init__(self) -> None:
        """Reject settings that would make the protocol meaningless."""
        if not self.test_cutoffs:
            msg = "bench.test_cutoffs must not be empty"
            raise ConfigError(msg)
        if any(c <= self.train_start for c in self.test_cutoffs):
            msg = "every bench.test_cutoffs entry must be after bench.train_start"
            raise ConfigError(msg)
        if not all(0.0 < b <= 1.0 for b in self.budgets) or not self.budgets:
            msg = "bench.budgets must be fractions in (0, 1]"
            raise ConfigError(msg)
        if self.train_step_days <= 0 or self.ece_bins < 2:
            msg = "bench.train_step_days must be positive and bench.ece_bins at least 2"
            raise ConfigError(msg)


def load_bench_config(path: Path = DEFAULT_BENCH_CONFIG_PATH) -> BenchConfig:
    """Read and validate ``configs/bench.toml``."""
    raw = _read_toml(path)
    bench = _table(raw, "bench", path)
    cutoffs: Any = bench.get("test_cutoffs")
    items: list[Any] = cutoffs if isinstance(cutoffs, list) else [None]  # pyright: ignore[reportUnknownVariableType]
    if not all(isinstance(c, date) and not isinstance(c, datetime) for c in items):
        msg = "'bench.test_cutoffs' must be a list of TOML dates"
        raise ConfigError(msg)
    start = bench.get("train_start")
    if not isinstance(start, date) or isinstance(start, datetime):
        msg = "'bench.train_start' must be a TOML date"
        raise ConfigError(msg)
    budgets: Any = bench.get("budgets")
    blist: list[Any] = budgets if isinstance(budgets, list) else [None]  # pyright: ignore[reportUnknownVariableType]
    if not all(isinstance(b, float) for b in blist):
        msg = "'bench.budgets' must be a list of numbers"
        raise ConfigError(msg)
    return BenchConfig(
        test_cutoffs=tuple(c for c in items if isinstance(c, date)),
        train_start=start,
        train_step_days=_require_int(bench, "train_step_days", "bench"),
        budgets=tuple(float(b) for b in blist),
        ece_bins=_require_int(bench, "ece_bins", "bench"),
        too_good_auc=_require_float(bench, "too_good_auc", "bench"),
    )


def load_segment_config(path: Path = DEFAULT_CONFIG_PATH) -> SegmentConfig:
    """Read the ``[segments]`` table."""
    from retention.segments import SegmentConfig

    seg = _table(_read_toml(path), "segments", path)
    cutoff = seg.get("cutoff")
    if not isinstance(cutoff, date) or isinstance(cutoff, datetime):
        msg = "'segments.cutoff' must be a TOML date"
        raise ConfigError(msg)
    k_min, k_max = _require_int(seg, "k_min", "segments"), _require_int(seg, "k_max", "segments")
    if not 2 <= k_min <= k_max:
        msg = "segments needs 2 <= k_min <= k_max"
        raise ConfigError(msg)
    return SegmentConfig(
        cutoff=cutoff,
        k_min=k_min,
        k_max=k_max,
        bootstrap=_require_int(seg, "bootstrap", "segments"),
        ari_target=_require_float(seg, "ari_target", "segments"),
        silhouette_sample=_require_int(seg, "silhouette_sample", "segments"),
        min_segment_share=_require_float(seg, "min_segment_share", "segments"),
    )


def _float_list(table: dict[str, Any], key: str, section: str) -> tuple[float, ...]:
    value: Any = table.get(key)
    items: list[Any] = value if isinstance(value, list) else [None]  # pyright: ignore[reportUnknownVariableType]
    if not items or not all(isinstance(v, float) and 0.0 < v <= 1.0 for v in items):
        msg = f"'{section}.{key}' must be a non-empty list of fractions in (0, 1]"
        raise ConfigError(msg)
    return tuple(float(v) for v in items)


def load_decision_config(path: Path = DEFAULT_CONFIG_PATH) -> DecisionConfig:
    """Read the ``[decision]`` table."""
    from retention.decide.engine import DecisionConfig

    d = _table(_read_toml(path), "decision", path)
    dates: dict[str, date] = {}
    for key in ("eval_cutoff", "live_cutoff"):
        value = d.get(key)
        if not isinstance(value, date) or isinstance(value, datetime):
            msg = f"'decision.{key}' must be a TOML date"
            raise ConfigError(msg)
        dates[key] = value
    cost = _require_float(d, "cost_per_contact", "decision")
    if cost < 0:
        msg = "'decision.cost_per_contact' must be non-negative"
        raise ConfigError(msg)
    return DecisionConfig(
        eval_cutoff=dates["eval_cutoff"],
        live_cutoff=dates["live_cutoff"],
        save_rates=_float_list(d, "save_rates", "decision"),
        cost_per_contact=cost,
        budgets=_float_list(d, "budgets", "decision"),
        reasons_per_customer=_require_int(d, "reasons_per_customer", "decision"),
    )


def load_tolerance(path: Path = DEFAULT_CONFIG_PATH) -> Tolerance:
    """Read the ``[reproduction]`` table."""
    from retention.reproduce import Tolerance

    t = _table(_read_toml(path), "reproduction", path)
    relative = _require_float(t, "relative_tolerance", "reproduction")
    absolute = _require_float(t, "absolute_tolerance", "reproduction")
    if not 0.0 <= relative < 1.0 or absolute < 0.0:
        msg = "reproduction needs 0 <= relative_tolerance < 1 and absolute_tolerance >= 0"
        raise ConfigError(msg)
    return Tolerance(relative=relative, absolute=absolute)


DEFAULT_LEAKAGE_CONFIG_PATH = CONFIG_DIR / "leakage.toml"
LEAK_TYPES: tuple[str, ...] = (
    "label_proxy",
    "lifetime_aggregates",
    "window_overlap",
    "duplicate_join",
    "target_encoding",
    "backdated_refunds",
)


@dataclass(frozen=True, slots=True)
class LeakageBenchConfig:
    """Settings of the leakage benchmark: planted leaks, replicates and report thresholds."""

    cutoff: date
    subsample: float
    clean_resamples: int
    replicates: int
    cv_folds: int
    budget: float
    catch_rate: float
    n_boot: int
    material_auc: float
    material_capture: float
    strengths: dict[str, tuple[float, ...]]

    def __post_init__(self) -> None:
        """Reject settings that would make the benchmark meaningless."""
        for name in ("subsample", "budget", "catch_rate"):
            if not 0.0 < getattr(self, name) <= 1.0:
                msg = f"leakage_bench.{name} must be in (0, 1]"
                raise ConfigError(msg)
        if self.replicates < 2 or self.clean_resamples < self.replicates:
            msg = "leakage_bench needs 2 <= replicates <= clean_resamples"
            raise ConfigError(msg)
        if self.cv_folds < 2 or self.n_boot < 1:
            msg = "leakage_bench.cv_folds must be at least 2 and n_boot at least 1"
            raise ConfigError(msg)
        if set(self.strengths) - set(LEAK_TYPES) or not self.strengths:
            msg = f"leakage_bench.strengths keys must be among {LEAK_TYPES}"
            raise ConfigError(msg)


def load_leakage_config(path: Path = DEFAULT_LEAKAGE_CONFIG_PATH) -> LeakageBenchConfig:
    """Read and validate ``configs/leakage.toml``."""
    raw = _read_toml(path)
    t = _table(raw, "leakage_bench", path)
    cutoff = t.get("cutoff")
    if not isinstance(cutoff, date) or isinstance(cutoff, datetime):
        msg = "'leakage_bench.cutoff' must be a TOML date"
        raise ConfigError(msg)
    table: Any = t.get("strengths")
    if not isinstance(table, dict):
        msg = "missing required table '[leakage_bench.strengths]'"
        raise ConfigError(msg)
    strengths: dict[str, tuple[float, ...]] = {}
    for name, values in dict(table).items():  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
        items: list[Any] = values if isinstance(values, list) else []  # pyright: ignore[reportUnknownVariableType]
        if not items or not all(
            isinstance(v, int | float) and not isinstance(v, bool) for v in items
        ):
            msg = f"'leakage_bench.strengths.{name}' must be a non-empty list of numbers"
            raise ConfigError(msg)
        strengths[str(name)] = tuple(float(v) for v in items)  # pyright: ignore[reportUnknownArgumentType]
    return LeakageBenchConfig(
        cutoff=cutoff,
        subsample=_require_float(t, "subsample", "leakage_bench"),
        clean_resamples=_require_int(t, "clean_resamples", "leakage_bench"),
        replicates=_require_int(t, "replicates", "leakage_bench"),
        cv_folds=_require_int(t, "cv_folds", "leakage_bench"),
        budget=_require_float(t, "budget", "leakage_bench"),
        catch_rate=_require_float(t, "catch_rate", "leakage_bench"),
        n_boot=_require_int(t, "n_boot", "leakage_bench"),
        material_auc=_require_float(t, "material_auc", "leakage_bench"),
        material_capture=_require_float(t, "material_capture", "leakage_bench"),
        strengths={k: strengths[k] for k in LEAK_TYPES if k in strengths},
    )
