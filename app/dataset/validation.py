"""Dataset validation primitives.

Validation is deliberately *inspection-based*: adapters read the real file header
and report what they found instead of assuming column names.  A hard failure
(:class:`DatasetValidationError`) is only raised for structural problems that make
ingestion meaningless; everything else is recorded as a warning on the report so
the caller can decide.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

LEVEL_ERROR = "error"
LEVEL_WARNING = "warning"


class DatasetValidationError(Exception):
    """Raised when a dataset cannot be ingested at all."""

    def __init__(self, message: str, report: "ValidationReport | None" = None):
        super().__init__(message)
        self.report = report


@dataclass
class ValidationIssue:
    level: str
    code: str
    message: str
    context: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"level": self.level, "code": self.code, "message": self.message, "context": self.context}


@dataclass
class ValidationReport:
    """Collects errors, warnings and discovered statistics for one ingest run."""

    dataset_name: str
    issues: list[ValidationIssue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    # --- recording ---------------------------------------------------------
    def error(self, code: str, message: str, **context) -> None:
        self.issues.append(ValidationIssue(LEVEL_ERROR, code, message, context))

    def warning(self, code: str, message: str, **context) -> None:
        self.issues.append(ValidationIssue(LEVEL_WARNING, code, message, context))

    def stat(self, key: str, value) -> None:
        self.stats[key] = value

    # --- queries -----------------------------------------------------------
    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == LEVEL_ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == LEVEL_WARNING]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> None:
        if not self.is_valid:
            first = self.errors[0]
            raise DatasetValidationError(f"{first.code}: {first.message}", report=self)

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset_name,
            "valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
            "stats": self.stats,
        }

    def warning_messages(self) -> list[str]:
        return [f"{i.code}: {i.message}" for i in self.warnings]


# ---------------------------------------------------------------------------
# Header handling
# ---------------------------------------------------------------------------
def normalise_name(name: str) -> str:
    """Normalise a column name for alias matching.

    ``"TxId1"``, ``"tx_id_1"`` and ``"time step"`` become ``txid1`` / ``timestep``.
    """
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(header: Iterable[str], aliases: Iterable[str]) -> str | None:
    """Return the real header entry matching any alias (or ``None``)."""
    wanted = {normalise_name(a) for a in aliases}
    for entry in header:
        if normalise_name(entry) in wanted:
            return entry
    return None


def find_index(header: Iterable[str], aliases: Iterable[str]) -> int | None:
    wanted = {normalise_name(a) for a in aliases}
    for position, entry in enumerate(header):
        if normalise_name(entry) in wanted:
            return position
    return None


def looks_like_header(first_row: list[str], known_aliases: Iterable[str]) -> bool:
    """Decide whether ``first_row`` is a header row.

    A row is treated as a header when any of its cells matches a known alias
    after normalisation.  This is safer than "does it contain letters", because
    real Bitcoin txids contain hexadecimal letters.
    """
    wanted = {normalise_name(a) for a in known_aliases}
    return any(normalise_name(cell) in wanted for cell in first_row)
