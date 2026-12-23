"""Check that a rerun reproduces the published results, number by number."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

# Describes the run (commit, library versions), so it changes on every rerun by design.
_PROVENANCE = "provenance"
# Sentences written for readers. They repeat numbers that are compared where they are stored.
_PROSE_KEYS = frozenset({"summary", "description", "statement"})
_MISSING = "(missing)"


@dataclass(frozen=True, slots=True)
class Tolerance:
    """Allowed movement of a number: the larger of the two allowances applies."""

    relative: float
    absolute: float

    def accepts(self, a: float, b: float) -> bool:
        """Return whether two numbers are close enough."""
        return math.isclose(a, b, rel_tol=self.relative, abs_tol=self.absolute)


@dataclass(frozen=True, slots=True)
class Difference:
    """One place where a rerun disagrees with the published file."""

    path: str
    published: object
    rerun: object


def _is_number(value: object) -> TypeGuard[int | float]:
    # bool is a subclass of int; a flipped verdict must never pass as "close enough".
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_object(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _is_array(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def differences(
    published: object, rerun: object, tol: Tolerance, path: str = ""
) -> Iterator[Difference]:
    """Yield every value that is missing, added, or moved beyond the tolerance."""
    if _is_object(published) and _is_object(rerun):
        for key in sorted(published.keys() | rerun.keys()):
            if key == _PROVENANCE:
                continue
            a, b = published.get(key, _MISSING), rerun.get(key, _MISSING)
            if key in _PROSE_KEYS and isinstance(a, str) and isinstance(b, str):
                continue
            yield from differences(a, b, tol, f"{path}.{key}" if path else key)
    elif _is_array(published) and _is_array(rerun):
        if len(published) != len(rerun):
            yield Difference(f"{path}.length", len(published), len(rerun))
            return
        for i, (a, b) in enumerate(zip(published, rerun, strict=True)):
            yield from differences(a, b, tol, f"{path}[{i}]")
    elif _is_number(published) and _is_number(rerun):
        if not tol.accepts(published, rerun):
            yield Difference(path, published, rerun)
    elif type(published) is not type(rerun) or published != rerun:
        yield Difference(path, published, rerun)


def compare_folders(
    published: Path, rerun: Path, tolerance: Tolerance
) -> dict[str, list[Difference]]:
    """Compare every published JSON file with the file of the same name in ``rerun``."""
    files = sorted(published.glob("*.json"))
    if not files:
        msg = f"no published results (*.json) in {published}"
        raise FileNotFoundError(msg)
    report: dict[str, list[Difference]] = {}
    for file in files:
        other = rerun / file.name
        if not other.exists():
            msg = f"{other} not found; the rerun did not produce {file.name}"
            raise FileNotFoundError(msg)
        report[file.name] = list(
            differences(
                json.loads(file.read_text(encoding="utf-8")),
                json.loads(other.read_text(encoding="utf-8")),
                tolerance,
            )
        )
    return report
