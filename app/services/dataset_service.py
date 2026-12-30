"""Dataset ingestion service.

Wraps :class:`app.dataset.dataset_loader.DatasetLoader` with database lifecycle
management (a ``DatasetImport`` record per run), path resolution, auditing and
error handling.  Routes and CLI commands call into here; they never touch the
loader or the models directly.

Layout on disk (under ``DATASETS_DIR``)::

    datasets/raw/<dataset>/        original files, never modified
    datasets/processed/<dataset>/  feature.npz + manifest.json

Raw data is kept separate from processed artefacts so preprocessing stays
reproducible and re-runnable.
"""

from __future__ import annotations

import logging
import hashlib
import re
import time
from pathlib import Path

from flask import current_app

from app.dataset.dataset_loader import DatasetLoader, DatasetLoaderError
from app.dataset.validation import DatasetValidationError
from app.extensions import db
from app.models import DatasetImport
from app.models.audit_log import (
    ACTION_DATASET_IMPORT,
    ACTION_DATASET_IMPORT_FAILED,
    STATUS_FAILURE,
    STATUS_SUCCESS,
)
from app.models.base import utcnow
from app.models.dataset_import import (
    SOURCE_ELLIPTIC,
    SOURCE_ELLIPTIC_PLUS,
    SOURCE_SYNTHETIC,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PROCESSING,
    VALID_SOURCES,
)

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def slugify(name: str) -> str:
    """Return a filesystem-safe slug for a dataset name."""
    slug = _SLUG_RE.sub("_", (name or "").strip()).strip("_").lower()
    return slug or "dataset"


def datasets_root() -> Path:
    return Path(current_app.config["DATASETS_DIR"])


def import_paths(name: str) -> tuple[Path, Path]:
    """Return ``(raw_dir, processed_dir)`` for a dataset name."""
    slug = slugify(name)
    root = datasets_root()
    return root / "raw" / slug, root / "processed" / slug


def raw_dataset_checksum(raw_dir: str | Path) -> str | None:
    """SHA-256 an ordered snapshot of regular files in a raw dataset directory."""
    root = Path(raw_dir)
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(
        (item for item in root.rglob("*") if item.is_file()),
        key=lambda item: item.as_posix(),
    ):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
def register_import(
    name: str,
    source: str,
    *,
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    is_synthetic: bool | None = None,
    imported_by=None,
    commit: bool = True,
) -> DatasetImport:
    """Create a ``DatasetImport`` row in the ``uploaded`` state."""
    if source not in VALID_SOURCES:
        raise ValueError(f"Unknown dataset source '{source}'. Known: {sorted(VALID_SOURCES)}.")

    default_raw, default_processed = import_paths(name)
    destination_processed = Path(processed_dir or default_processed)
    feature_artifact = destination_processed / "features.npz"
    if feature_artifact.is_file():
        raise ValueError(
            "A processed dataset with this name already exists. "
            "Use a new dataset name or a versioned name."
        )
    record = DatasetImport(
        name=name,
        source=source,
        is_synthetic=(source == SOURCE_SYNTHETIC) if is_synthetic is None else is_synthetic,
        raw_dir=str(raw_dir or default_raw),
        processed_dir=str(processed_dir or default_processed),
        imported_by=getattr(imported_by, "id", None),
    )
    db.session.add(record)
    if commit:
        db.session.commit()
    return record


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def run_import(import_record: DatasetImport, *, limit: int | None = None, batch_size: int = 5000) -> DatasetImport:
    """Execute one ingestion run and update its ``DatasetImport`` record.

    Never raises: failures are captured on the record (``status='failed'`` plus
    ``error_message``) so the caller can present the error to the user.  Returns
    the refreshed record.
    """
    record_id = import_record.id
    import_record.status = STATUS_PROCESSING
    import_record.started_at = utcnow()
    import_record.error_message = None
    db.session.commit()

    started = time.perf_counter()
    try:
        loader = DatasetLoader(
            source=import_record.source,
            raw_dir=import_record.raw_dir,
            processed_dir=import_record.processed_dir,
            dataset_name=import_record.name,
        )
        loader.prepare()
        loader.report.raise_if_invalid()

        summary = loader.ingest(db.session, import_record, limit=limit, batch_size=batch_size)

        import_record.n_transactions = summary.n_transactions
        import_record.n_addresses = summary.n_addresses
        import_record.n_edges = summary.n_edges + summary.n_address_edges
        import_record.n_labelled_illicit = summary.n_labelled_illicit
        import_record.n_labelled_licit = summary.n_labelled_licit
        import_record.n_unlabelled = summary.n_unlabelled
        import_record.artifacts = summary.artifacts
        import_record.validation_report = loader.report.to_dict()
        import_record.warnings = summary.warnings
        import_record.status = _final_status(summary)
        import_record.file_hash = (
            raw_dataset_checksum(import_record.raw_dir)
            or summary.artifacts.get("features_hash")
        )
        db.session.commit()

        _audit(import_record, STATUS_SUCCESS)
        logger.info(
            "Dataset import %s finished (%s): %s transactions, %s edges",
            record_id,
            import_record.status,
            summary.n_transactions,
            summary.n_edges,
        )
    except (DatasetValidationError, DatasetLoaderError) as exc:
        db.session.rollback()
        import_record = _mark_failed(record_id, str(exc), getattr(exc, "report", None))
        _audit(import_record, STATUS_FAILURE)
        logger.warning("Dataset import %s failed: %s", record_id, exc)
    except Exception as exc:  # pragma: no cover - defensive
        db.session.rollback()
        import_record = _mark_failed(record_id, f"Unexpected error: {exc}", None)
        _audit(import_record, STATUS_FAILURE)
        logger.exception("Dataset import %s crashed", record_id)
    finally:
        import_record.duration_seconds = round(time.perf_counter() - started, 3)
        import_record.finished_at = utcnow()
        try:
            db.session.commit()
        except Exception:  # pragma: no cover - defensive
            db.session.rollback()

    return import_record


def _final_status(summary) -> str:
    """Completed when everything imported cleanly, partial when data was skipped."""
    if summary.warnings:
        return STATUS_PARTIAL
    return STATUS_COMPLETED


def _mark_failed(record_id: int, message: str, report) -> DatasetImport:
    record = db.session.get(DatasetImport, record_id)
    if record is None:  # pragma: no cover - defensive
        raise DatasetLoaderError(message)
    record.status = STATUS_FAILED
    record.error_message = message
    if report is not None:
        record.validation_report = report.to_dict()
    db.session.commit()
    return record


def _audit(import_record: DatasetImport, status: str) -> None:
    from app.services import auth_service

    action = ACTION_DATASET_IMPORT if status == STATUS_SUCCESS else ACTION_DATASET_IMPORT_FAILED
    details = (
        f"source={import_record.source} status={import_record.status} "
        f"transactions={import_record.n_transactions}"
    )
    if status != STATUS_SUCCESS and import_record.error_message:
        details = f"{details} error={import_record.error_message[:200]}"
    auth_service.record_audit(action, status, target=import_record.name, details=details)


# ---------------------------------------------------------------------------
# Convenience flows
# ---------------------------------------------------------------------------
def import_directory(
    source: str,
    name: str,
    raw_dir: str | Path,
    *,
    processed_dir: str | Path | None = None,
    imported_by=None,
    limit: int | None = None,
    batch_size: int = 5000,
) -> DatasetImport:
    """Register and immediately run an import from an existing directory."""
    if source not in (SOURCE_ELLIPTIC, SOURCE_ELLIPTIC_PLUS, SOURCE_SYNTHETIC):
        raise ValueError(f"Unknown dataset source '{source}'.")
    record = register_import(
        name,
        source,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        imported_by=imported_by,
    )
    return run_import(record, limit=limit, batch_size=batch_size)


def create_synthetic_import(
    *,
    name: str = "synthetic-demo",
    imported_by=None,
    limit: int | None = None,
    **generate_kwargs,
) -> DatasetImport:
    """Generate the clearly-labelled synthetic fixture and import it.

    The generator writes into ``datasets/raw/<name>/`` and the run is recorded
    with ``source='synthetic'`` / ``is_synthetic=True`` so it is never mistaken
    for real data.
    """
    from app.dataset.synthetic import generate

    raw_dir, processed_dir = import_paths(name)
    if raw_dir.exists() and any(raw_dir.iterdir()):
        raise ValueError(
            "A synthetic dataset with this name already exists. "
            "Use a new dataset name."
        )
    if (processed_dir / "features.npz").is_file():
        raise ValueError(
            "A processed dataset with this name already exists. "
            "Use a new dataset name."
        )
    metadata = generate(raw_dir, **generate_kwargs)

    record = register_import(
        name,
        SOURCE_SYNTHETIC,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        is_synthetic=True,
        imported_by=imported_by,
    )
    record = run_import(record, limit=limit)
    record.artifacts = {**(record.artifacts or {}), "synthetic_metadata": metadata}
    db.session.commit()
    return record


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------
def list_imports(limit: int | None = None) -> list[DatasetImport]:
    stmt = db.select(DatasetImport).order_by(DatasetImport.created_at.desc())
    if limit is not None:
        stmt = stmt.limit(limit)
    return list(db.session.execute(stmt).scalars().all())


def get_import(import_id: int) -> DatasetImport | None:
    try:
        return db.session.get(DatasetImport, int(import_id))
    except (TypeError, ValueError):
        return None


def latest_usable_import(source: str | None = None) -> DatasetImport | None:
    """Return the most recent completed/partial import (optionally by source)."""
    stmt = db.select(DatasetImport).where(
        DatasetImport.status.in_([STATUS_COMPLETED, STATUS_PARTIAL])
    )
    if source is not None:
        stmt = stmt.where(DatasetImport.source == source)
    stmt = stmt.order_by(DatasetImport.created_at.desc()).limit(1)
    return db.session.execute(stmt).scalar_one_or_none()
