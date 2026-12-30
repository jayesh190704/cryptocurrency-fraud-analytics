"""Shared adapter behaviour for table-shaped blockchain datasets.

The Elliptic and Elliptic++ releases are anonymous CSV dumps whose exact column
headers differ between releases.  Following the project rule "do not assume
dataset column names without inspecting the actual dataset", this base class
*inspects* the real header of every file, resolves columns by alias, and fails
with an actionable message when something cannot be identified.

Subclasses only have to describe where their files live (``discover``) and which
address-level extras they carry.
"""

from __future__ import annotations

import csv
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from app.dataset.feature_store import label_to_int
from app.dataset.validation import (
    DatasetValidationError,
    ValidationReport,
    find_index,
    looks_like_header,
    normalise_name,
)
from app.models.transaction import LABEL_ILLICIT, LABEL_LICIT, LABEL_UNKNOWN

logger = logging.getLogger(__name__)

# Column aliases.  All comparisons are done through ``normalise_name`` so that
# "TxId", "tx_id" and "TX ID" are treated identically.
IDENTIFIER_ALIASES = (
    "txid", "tx_id", "transactionid", "transaction", "txhash", "hash", "index", "id",
)
TIMESTEP_ALIASES = ("timestep", "time_step", "time", "step", "ts", "period")
LABEL_ALIASES = ("class", "label", "cls", "category", "type")
EDGE_SOURCE_ALIASES = (
    "txid1", "txid_1", "tx1", "source", "from", "src", "input", "node1", "id1", "address1", "addr1",
)
EDGE_TARGET_ALIASES = (
    "txid2", "txid_2", "tx2", "target", "to", "dst", "output", "node2", "id2", "address2", "addr2",
)
ADDRESS_ALIASES = ("address", "addr", "wallet", "walletaddress")

# Elliptic encodes labels numerically; releases sometimes ship the words instead.
ILLICIT_TOKENS = {"1", "illicit", "fraud", "fraudulent"}
LICIT_TOKENS = {"2", "licit", "legit", "legitimate", "normal"}


class DatasetFileMissing(DatasetValidationError):
    """A required dataset file could not be located in the source directory."""


class DatasetAdapter(ABC):
    """Base class for CSV dataset adapters."""

    name = "dataset"
    source = "elliptic"
    # Roles the adapter can provide; used for progress messages and reporting.
    provides_addresses = False

    def __init__(self, raw_dir: str | Path, overrides: dict[str, str] | None = None):
        self.raw_dir = Path(raw_dir)
        self.overrides = overrides or {}
        self.files: dict[str, Path] = {}
        self._first_row_cache: dict[Path, list[str]] = {}

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    @abstractmethod
    def file_patterns(self) -> dict[str, tuple[list[str], tuple[str, ...]]]:
        """Return ``{role: (filename_patterns, exclusions)}``."""

    def discover(self) -> dict[str, Path]:
        """Locate the dataset files, honouring explicit overrides."""
        if not self.raw_dir.exists():
            raise DatasetFileMissing(f"Dataset directory does not exist: {self.raw_dir}")
        if not self.raw_dir.is_dir():
            raise DatasetFileMissing(f"Dataset path is not a directory: {self.raw_dir}")

        candidates = sorted(
            p for p in self.raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".txt", ".tsv"}
        )
        if not candidates:
            raise DatasetFileMissing(
                f"No CSV files found in {self.raw_dir}. Upload the dataset files first."
            )

        patterns = self.file_patterns()
        for role, (needles, exclusions) in patterns.items():
            override = self.overrides.get(role)
            if override:
                path = self.raw_dir / override if not Path(override).is_absolute() else Path(override)
                if not path.exists():
                    raise DatasetFileMissing(f"Override for '{role}' does not exist: {path}")
                self.files[role] = path
                continue

            matches = self._match_files(candidates, needles, exclusions)
            if len(matches) > 1:
                names = ", ".join(p.name for p in matches)
                raise DatasetValidationError(
                    f"Ambiguous match for '{role}': {names}. "
                    f"Select the correct file explicitly (e.g. --{role.replace('_', '-')})."
                )
            if matches:
                self.files[role] = matches[0]

        return self.files

    @staticmethod
    def _match_files(candidates: list[Path], needles: list[str], exclusions: tuple[str, ...]) -> list[Path]:
        """Return the candidates whose normalised name best matches ``needles``."""
        normalised_needles = [normalise_name(n) for n in needles]
        excluded = tuple(normalise_name(e) for e in exclusions)

        best_score = 0
        best: list[Path] = []
        for path in candidates:
            stem = normalise_name(path.stem)
            if any(token and token in stem for token in excluded):
                continue
            score = max((len(n) for n in normalised_needles if n in stem), default=0)
            if score == 0:
                continue
            if score > best_score:
                best_score, best = score, [path]
            elif score == best_score:
                best.append(path)
        return best

    def require(self, role: str) -> Path:
        path = self.files.get(role)
        if path is None:
            raise DatasetFileMissing(
                f"Required dataset file '{role}' was not found in {self.raw_dir}."
            )
        return path

    # ------------------------------------------------------------------
    # Header inspection helpers
    # ------------------------------------------------------------------
    def first_row(self, path: Path) -> list[str]:
        if path not in self._first_row_cache:
            with open(path, "r", encoding="utf-8-sig", newline="") as handle:
                line = handle.readline()
            self._first_row_cache[path] = next(csv.reader([line])) if line.strip() else []
        return self._first_row_cache[path]

    def _delimiter(self, path: Path) -> str:
        return "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","

    def has_header(self, path: Path, aliases) -> bool:
        return looks_like_header(self.first_row(path), aliases)

    # ------------------------------------------------------------------
    # Transaction stream
    # ------------------------------------------------------------------
    def _resolve_transaction_columns(self, header: list[str]) -> tuple[str, str | None, list[str]]:
        """Identify the id, time-step and feature columns of a header file."""
        id_col = find_index(header, IDENTIFIER_ALIASES)
        if id_col is None:
            raise DatasetValidationError(
                "Could not identify a transaction id column. "
                f"Inspected header: {header[:12]}{'...' if len(header) > 12 else ''}"
            )
        time_col = find_index(header, TIMESTEP_ALIASES)
        label_col = find_index(header, LABEL_ALIASES)

        skip = {id_col, time_col, label_col} - {None}
        feature_cols = [c for position, c in enumerate(header) if position not in skip]
        if not feature_cols:
            raise DatasetValidationError("No feature columns were found after resolving the header.")
        return header[id_col], (header[time_col] if time_col is not None else None), feature_cols

    def iter_transaction_chunks(self, chunksize: int = 20000) -> Iterator[dict]:
        """Yield aligned feature blocks.

        Each block is ``{"txids", "time_steps", "features", "feature_names"}``.
        NaN values are preserved so the ML preprocessing step can impute them
        explicitly rather than having the loader silently invent values.
        """
        path = self.require("transactions")
        header_present = self.has_header(path, IDENTIFIER_ALIASES + TIMESTEP_ALIASES)
        delimiter = self._delimiter(path)
        reader = pd.read_csv(
            path,
            header=0 if header_present else None,
            chunksize=chunksize,
            low_memory=False,
            delimiter=delimiter,
            encoding="utf-8-sig" if header_present else "utf-8",
        )

        for chunk in reader:
            if header_present:
                id_col, time_col, feature_cols = self._resolve_transaction_columns(
                    [str(c) for c in chunk.columns]
                )
                feature_names = [str(c) for c in feature_cols]
            else:
                columns = list(chunk.columns)
                if len(columns) < 2:
                    raise DatasetValidationError(
                        "Header-less feature file must contain at least an id and one feature column."
                    )
                id_col, time_col = columns[0], columns[1]
                feature_cols = columns[2:]
                # The published release is anonymised; positional names are the
                # only honest label available without inventing semantics.
                feature_names = [f"f{i + 1}" for i in range(len(feature_cols))]

            txids = [self.as_id(value) for value in chunk[id_col].tolist()]
            if time_col is not None:
                time_steps = [self.as_int(value) for value in chunk[time_col].tolist()]
            else:
                time_steps = [-1] * len(txids)

            matrix = (
                chunk[feature_cols]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=np.float32, copy=True)
            )

            yield {
                "txids": txids,
                "time_steps": time_steps,
                "features": matrix,
                "feature_names": feature_names,
            }

    # ------------------------------------------------------------------
    # Label stream
    # ------------------------------------------------------------------
    def read_labels(self) -> tuple[dict[str, str], dict[str, int]]:
        """Return ``({txid: label}, counts)`` for the label file."""
        path = self.files.get("labels")
        counts = {"illicit": 0, "licit": 0, "unknown": 0, "rows": 0}
        if path is None:
            return {}, counts

        header_present = self.has_header(path, IDENTIFIER_ALIASES + LABEL_ALIASES)
        labels: dict[str, str] = {}
        delimiter = self._delimiter(path)

        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            first = next(reader, None)
            if first is None:
                return {}, counts

            if header_present:
                id_index = find_index(first, IDENTIFIER_ALIASES)
                label_index = find_index(first, LABEL_ALIASES)
                if id_index is None or label_index is None:
                    raise DatasetValidationError(
                        f"Label file header could not be resolved: {first}"
                    )
            else:
                id_index, label_index = 0, 1
                # The first row is data, so process it here.
                labels[self.as_id(first[id_index])] = self.normalise_label(
                    first[label_index] if len(first) > label_index else None
                )

            for row in reader:
                if not row:
                    continue
                txid = self.as_id(row[id_index]) if len(row) > id_index else ""
                if not txid:
                    continue
                labels[txid] = self.normalise_label(
                    row[label_index] if len(row) > label_index else None
                )

        for value in labels.values():
            counts[value] = counts.get(value, 0) + 1
        counts["rows"] = len(labels)
        return labels, counts

    # ------------------------------------------------------------------
    # Edge stream
    # ------------------------------------------------------------------
    def iter_edge_chunks(self, chunksize: int = 50000) -> Iterator[list[tuple[str, str]]]:
        """Yield ``(source_txid, target_txid)`` pairs in batches."""
        path = self.files.get("edges")
        if path is None:
            return
        yield from self._iter_pairs(
            path, EDGE_SOURCE_ALIASES, EDGE_TARGET_ALIASES, chunksize
        )

    def iter_address_edge_chunks(self, chunksize: int = 50000) -> Iterator[list[tuple[str, str]]]:
        """Yield ``(source_address, target_address)`` pairs (Elliptic++ only)."""
        path = self.files.get("address_edges")
        if path is None:
            return
        yield from self._iter_pairs(
            path, EDGE_SOURCE_ALIASES, EDGE_TARGET_ALIASES, chunksize
        )

    def _iter_pairs(
        self,
        path: Path,
        source_aliases,
        target_aliases,
        chunksize: int,
    ) -> Iterator[list[tuple[str, str]]]:
        """Stream a two-column edge file as batches of id pairs."""
        header_present = self.has_header(path, source_aliases + target_aliases)
        delimiter = self._delimiter(path)

        buffer: list[tuple[str, str]] = []
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            first = next(reader, None)
            if first is None:
                return

            if header_present:
                source_index = find_index(first, source_aliases)
                target_index = find_index(first, target_aliases)
                if source_index is None or target_index is None:
                    raise DatasetValidationError(
                        f"Edge file header could not be resolved: {first}"
                    )
            else:
                source_index, target_index = 0, 1
                if len(first) > target_index:
                    buffer.append((self.as_id(first[source_index]), self.as_id(first[target_index])))

            for row in reader:
                if len(row) <= target_index:
                    continue
                buffer.append((self.as_id(row[source_index]), self.as_id(row[target_index])))
                if len(buffer) >= chunksize:
                    yield buffer
                    buffer = []

        if buffer:
            yield buffer

    # ------------------------------------------------------------------
    # Address stream (Elliptic++ only)
    # ------------------------------------------------------------------
    def iter_address_chunks(self, chunksize: int = 20000) -> Iterator[dict]:
        """Yield address nodes.  Empty for adapters without address data."""
        return
        yield  # pragma: no cover - makes the method a generator

    # ------------------------------------------------------------------
    # Value coercion
    # ------------------------------------------------------------------
    @staticmethod
    def as_id(value) -> str:
        """Coerce a csv/pandas cell into the canonical string identifier."""
        if value is None:
            return ""
        if isinstance(value, float):
            if np.isnan(value):
                return ""
            if value.is_integer():
                return str(int(value))
        text = str(value).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            return text[:-2]
        return text

    @staticmethod
    def as_int(value) -> int:
        try:
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return -1
            return int(float(value))
        except (TypeError, ValueError):
            return -1

    @staticmethod
    def normalise_label(value) -> str:
        """Map a dataset label token onto illicit / licit / unknown."""
        token = str(value or "").strip().lower()
        if token in ILLICIT_TOKENS:
            return LABEL_ILLICIT
        if token in LICIT_TOKENS:
            return LABEL_LICIT
        return LABEL_UNKNOWN

    @staticmethod
    def label_to_int(label: str) -> int:
        return label_to_int(label)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def describe(self, report: ValidationReport) -> None:
        """Record what was discovered so the import report is auditable."""
        report.stat("raw_dir", str(self.raw_dir))
        for role, path in sorted(self.files.items()):
            report.stat(f"file:{role}", path.name)
        missing = [role for role in ("transactions", "labels", "edges") if role not in self.files]
        for role in missing:
            if role == "labels":
                report.warning(
                    "missing_labels",
                    "No label file was found; records will be ingested as unlabelled.",
                )
            elif role == "edges":
                report.warning(
                    "missing_edges",
                    "No edge file was found; the transaction graph will be empty.",
                )
