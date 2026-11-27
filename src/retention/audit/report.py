"""Collect check results into a report that can be printed, saved and gated on."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from retention.audit.checks import CheckResult, Status


@dataclass(frozen=True, slots=True)
class AuditReport:
    """All check results for one pipeline."""

    pipeline: str
    results: tuple[CheckResult, ...]

    @property
    def failed(self) -> list[str]:
        """Names of failed checks."""
        return [r.check for r in self.results if r.status is Status.FAIL]

    @property
    def passed(self) -> bool:
        """True when no check failed."""
        return not self.failed

    def status_of(self, check: str) -> Status:
        """Status of a named check."""
        return next(r.status for r in self.results if r.check == check)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view."""
        return {
            "pipeline": self.pipeline,
            "passed": self.passed,
            "failed": self.failed,
            "results": [{**asdict(r), "status": r.status.value} for r in self.results],
        }

    def to_text(self) -> str:
        """Plain-text table for the terminal."""
        lines = [f"{self.pipeline}: {'PASS' if self.passed else 'FAIL'}"]
        lines += [f"  {r.status.value:<5} {r.check:<22} {r.summary}" for r in self.results]
        return "\n".join(lines)
