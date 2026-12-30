"""Dataset ingestion orchestration.

``DatasetLoader`` ties the pieces together for one ingestion run:

1. ``discover`` the raw files (pattern-based, never hard-coded names);
2. stream the transaction feature matrix in batches and persist one
   ``transactions`` row per record;
3. stream the label file and attach ground-truth labels;
4. stream the edge list into ``transaction_inputs`` (``relationship='dataset_edge'``);
5. (Elliptic++ only) stream address nodes/labels/edges;
6. write the compressed feature artefact via :class:`FeatureStore`.

Everything is streamed, so memory stays bounded by ``batch_size`` rather than by
the size of the dataset.  The class performs *no* Flask/request work: it only
touches a SQLAlchemy session, which keeps it usable from the CLI, a background
job and the test-suite alike.

Honesty rules enforced here
---------------------------
* Labels are copied verbatim from the label file; missing labels become
  ``unknown`` and are never guessed.
* Anonymised Elliptic transaction ids are stored as-is; no hash is invented.
* Edges record structural links only.  They are neither fraud evidence nor
  proof of ownership.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sqlalchemy import insert, select

from app.dataset import get_adapter
from app.dataset.base_adapter import DatasetFileMissing
from app.dataset.feature_store import FeatureStore, label_to_int
from app.dataset.validation import (
    DatasetValidationError,
    ValidationReport,
)
from app.models import Address, AddressEdge, Transaction, TransactionInput
from app.models.base import utcnow
from app.models.transaction import (
    LABEL_SOURCE_DATASET,
    LABEL_SOURCE_NONE,
    LABEL_UNKNOWN,
    RELATIONSHIP_DATASET_EDGE,
)

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 5000


class DatasetLoaderError(DatasetValidationError):
    """Raised when an ingestion run cannot be completed."""


@dataclass
class IngestSummary:
    """Aggregated result of one ingestion run."""

    n_transactions: int = 0
    n_addresses: int = 0
    n_edges: int = 0
    n_address_edges: int = 0
    n_labelled_illicit: int = 0
    n_labelled_licit: int = 0
    n_unlabelled: int = 0
    n_dropped_duplicates: int = 0
    feature_manifest: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_counts(self) -> dict:
        return {
            "n_transactions": self.n_transactions,
            "n_addresses": self.n_addresses,
            "n_edges": self.n_edges,
            "n_labelled_illicit": self.n_labelled_illicit,
            "n_labelled_licit": self.n_labelled_licit,
            "n_unlabelled": self.n_unlabelled,
        }


class DatasetLoader:
    """Streams a raw dataset into the database and the feature store."""

    def __init__(
        self,
        source: str,
        raw_dir: str | Path,
        processed_dir: str | Path,
        dataset_name: str | None = None,
        overrides: dict[str, str] | None = None,
    ):
        self.source = source
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.dataset_name = dataset_name or self.raw_dir.name
        self.overrides = overrides or {}

        self.adapter = get_adapter(source)(self.raw_dir, self.overrides)
        self.feature_store = FeatureStore(self.processed_dir)
        self.report = ValidationReport(dataset_name=self.dataset_name)
        self._prepared = False

    # ------------------------------------------------------------------
    # Discovery / validation
    # ------------------------------------------------------------------
    def prepare(self) -> ValidationReport:
        """Locate the dataset files and record what was found."""
        try:
            self.adapter.discover()
        except DatasetFileMissing as exc:
            self.report.error("files_missing", str(exc))
            self.report.raise_if_invalid()
            raise

        self.adapter.describe(self.report)
        self.report.stat("source", self.source)
        self.report.stat(
            "roles_found",
            sorted(role for role in self.adapter.files),
        )
        self._prepared = True
        return self.report

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def ingest(
        self,
        session,
        import_record,
        *,
        limit: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        include_edges: bool = True,
    ) -> IngestSummary:
        """Run the full ingestion and return an :class:`IngestSummary`.

        ``limit`` caps the number of transaction records processed; it exists for
        tests and for a quick preview of a very large file.
        """
        if not self._prepared:
            self.prepare()
        self.report.raise_if_invalid()

        summary = IngestSummary()
        summary.warnings = list(self.report.warning_messages())

        labels, label_counts = self.adapter.read_labels()
        self.report.stat("label_rows", label_counts.get("rows", 0))

        n_transactions, n_illicit, n_licit = self._ingest_transactions(
            session, import_record, labels, summary, limit=limit, batch_size=batch_size
        )
        summary.n_transactions = n_transactions
        summary.n_labelled_illicit = n_illicit
        summary.n_labelled_licit = n_licit
        summary.n_unlabelled = n_transactions - n_illicit - n_licit

        if include_edges and self.adapter.files.get("edges"):
            summary.n_edges = self._ingest_edges(
                session, import_record, batch_size=batch_size
            )
        elif not self.adapter.files.get("edges"):
            summary.warnings.append("missing_edges: no edge file; graph will be empty.")

        if self.adapter.provides_addresses and self.adapter.files.get("addresses"):
            self._ingest_addresses(session, import_record, summary, limit=limit, batch_size=batch_size)

        session.flush()
        return summary

    # ------------------------------------------------------------------
    # Transaction level
    # ------------------------------------------------------------------
    def _ingest_transactions(
        self,
        session,
        import_record,
        labels: dict[str, str],
        summary: IngestSummary,
        *,
        limit: int | None,
        batch_size: int,
    ) -> tuple[int, int, int]:
        seen: set[str] = set()
        feature_names: list[str] | None = None

        kept_txids: list[str] = []
        matrices: list[np.ndarray] = []
        time_steps: list[int] = []

        rows: list[dict] = []
        n_illicit = n_licit = 0
        dupe_count = 0

        for block in self.adapter.iter_transaction_chunks():
            names = block["feature_names"]
            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                self.report.warning(
                    "feature_name_drift",
                    "Feature column names changed between chunks; positional columns were used.",
                )

            block_txids = block["txids"]
            matrix = block["features"]
            times = block["time_steps"]

            keep_mask = np.zeros(len(block_txids), dtype=bool)
            for index, txid in enumerate(block_txids):
                if not txid or txid in seen:
                    dupe_count += 1
                    continue
                seen.add(txid)
                keep_mask[index] = True
                kept_txids.append(txid)

            if not keep_mask.any():
                continue

            matrices.append(matrix[keep_mask])

            for txid, t, keep in zip(block_txids, times, keep_mask.tolist()):
                if not keep:
                    continue
                time_steps.append(t)
                label = labels.get(txid, LABEL_UNKNOWN)
                if label == "illicit":
                    n_illicit += 1
                elif label == "licit":
                    n_licit += 1
                rows.append(
                    {
                        "txid": txid,
                        "source": self.source,
                        "dataset_id": import_record.id,
                        "time_step": t if t is not None and t >= 0 else None,
                        "label": label,
                        "label_source": LABEL_SOURCE_DATASET if txid in labels else LABEL_SOURCE_NONE,
                        "features_ref": None,
                    }
                )

            if len(rows) >= batch_size:
                session.execute(insert(Transaction), rows)
                session.flush()
                rows = []

            if limit is not None and len(kept_txids) >= limit:
                logger.info("Reached preview limit of %s transactions.", limit)
                break

        if rows:
            session.execute(insert(Transaction), rows)
            session.flush()

        summary.n_dropped_duplicates = dupe_count
        if dupe_count:
            self.report.warning(
                "duplicate_transaction_ids",
                f"Skipped {dupe_count} duplicate/blank transaction rows.",
            )

        # --- Write the processed feature artefact ---
        if kept_txids and matrices:
            matrix = np.vstack(matrices)
            labels_int = np.array(
                [label_to_int(labels.get(txid)) for txid in kept_txids], dtype=np.int8
            )
            time_array = np.array(time_steps, dtype=np.int16)
            manifest = self.feature_store.write(
                kept_txids,
                matrix,
                labels_int,
                time_array,
                feature_names or [],
                dataset_name=self.dataset_name,
                source=self.source,
            )
            summary.feature_manifest = manifest
            summary.artifacts["features"] = manifest.get("artifact", "features.npz")
            summary.artifacts["features_hash"] = manifest.get("content_hash")
            summary.artifacts["processed_dir"] = str(self.processed_dir)

        return len(kept_txids), n_illicit, n_licit

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------
    def _transaction_id_map(self, session, import_record) -> dict[str, int]:
        rows = session.execute(
            select(Transaction.id, Transaction.txid).where(
                Transaction.dataset_id == import_record.id
            )
        ).all()
        return {txid: pk for pk, txid in rows}

    def _ingest_edges(self, session, import_record, *, batch_size: int) -> int:
        id_map = self._transaction_id_map(session, import_record)
        if not id_map:
            self.report.warning("no_transactions_for_edges", "Edge file present but no transactions were ingested.")
            return 0

        buffer: list[dict] = []
        stored = skipped = 0
        now = utcnow()

        for pairs in self.adapter.iter_edge_chunks():
            for source_txid, target_txid in pairs:
                # ``source -> target`` means ``target`` spends ``source``.
                spender_id = id_map.get(target_txid)
                if spender_id is None:
                    skipped += 1
                    continue
                buffer.append(
                    {
                        "transaction_id": spender_id,
                        "index": 0,
                        "prev_txid": source_txid or None,
                        "prev_transaction_id": id_map.get(source_txid),
                        "value_sats": None,
                        "source": self.source,
                        "relationship": RELATIONSHIP_DATASET_EDGE,
                        "created_at": now,
                    }
                )
                stored += 1
                if len(buffer) >= batch_size:
                    session.execute(insert(TransactionInput), buffer)
                    session.flush()
                    buffer = []

        if buffer:
            session.execute(insert(TransactionInput), buffer)
            session.flush()

        if skipped:
            self.report.warning(
                "edges_referencing_unknown_transactions",
                f"Skipped {skipped} edges whose spending transaction is not in this import.",
            )
        return stored

    # ------------------------------------------------------------------
    # Address level (Elliptic++)
    # ------------------------------------------------------------------
    def _ingest_addresses(
        self,
        session,
        import_record,
        summary: IngestSummary,
        *,
        limit: int | None,
        batch_size: int,
    ) -> None:
        read_address_labels = getattr(self.adapter, "read_address_labels", None)
        address_labels, label_counts = read_address_labels() if read_address_labels else ({}, {})
        self.report.stat("address_label_rows", label_counts.get("rows", 0))

        seen: set[str] = set()
        rows: list[dict] = []
        kept: list[str] = []

        for block in self.adapter.iter_address_chunks():
            for address, t in zip(block["addresses"], block["time_steps"]):
                if not address or address in seen:
                    continue
                seen.add(address)
                kept.append(address)
                rows.append(
                    {
                        "address": address,
                        "source": self.source,
                        "dataset_id": import_record.id,
                        "time_step": t if t is not None and t >= 0 else None,
                        "label": address_labels.get(address, LABEL_UNKNOWN),
                        "label_source": LABEL_SOURCE_DATASET
                        if address in address_labels
                        else LABEL_SOURCE_NONE,
                    }
                )
            if len(rows) >= batch_size:
                session.execute(insert(Address), rows)
                session.flush()
                rows = []
            if limit is not None and len(kept) >= limit:
                break

        if rows:
            session.execute(insert(Address), rows)
            session.flush()

        summary.n_addresses = len(kept)

        if self.adapter.files.get("address_edges") and kept:
            summary.n_address_edges = self._ingest_address_edges(
                session, import_record, batch_size=batch_size
            )

    def _ingest_address_edges(self, session, import_record, *, batch_size: int) -> int:
        rows = session.execute(
            select(Address.id, Address.address).where(Address.dataset_id == import_record.id)
        ).all()
        id_map = {address: pk for pk, address in rows}
        if not id_map:
            return 0

        buffer: list[dict] = []
        stored = skipped = 0
        now = utcnow()

        for pairs in self.adapter.iter_address_edge_chunks():
            for source_addr, target_addr in pairs:
                source_id = id_map.get(source_addr)
                target_id = id_map.get(target_addr)
                if source_id is None or target_id is None:
                    skipped += 1
                    continue
                buffer.append(
                    {
                        "source_address_id": source_id,
                        "target_address_id": target_id,
                        "source": self.source,
                        "relationship": RELATIONSHIP_DATASET_EDGE,
                        "created_at": now,
                    }
                )
                stored += 1
                if len(buffer) >= batch_size:
                    session.execute(insert(AddressEdge), buffer)
                    session.flush()
                    buffer = []

        if buffer:
            session.execute(insert(AddressEdge), buffer)
            session.flush()

        if skipped:
            self.report.warning(
                "address_edges_referencing_unknown_addresses",
                f"Skipped {skipped} address edges whose endpoints are not in this import.",
            )
        return stored
