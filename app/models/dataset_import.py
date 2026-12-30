"""Dataset import model.

Every ingestion run (Elliptic, Elliptic++ or the synthetic test set) is recorded
here together with its validation report, row counts and the processed feature
artefacts it produced.  This is what makes preprocessing reproducible and lets
the UI say exactly where a record came from.
"""

from __future__ import annotations

from app.extensions import db
from app.models.base import TimestampMixin

# --- Sources -----------------------------------------------------------------
SOURCE_ELLIPTIC = "elliptic"
SOURCE_ELLIPTIC_PLUS = "elliptic_plus"
SOURCE_SYNTHETIC = "synthetic"
VALID_SOURCES = {SOURCE_ELLIPTIC, SOURCE_ELLIPTIC_PLUS, SOURCE_SYNTHETIC}

# --- Lifecycle states --------------------------------------------------------
STATUS_UPLOADED = "uploaded"
STATUS_PROCESSING = "processing"
STATUS_COMPLETED = "completed"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"


class DatasetImport(TimestampMixin, db.Model):
    """Metadata for one dataset ingestion run."""

    __tablename__ = "dataset_imports"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=False, index=True)
    source = db.Column(db.String(30), nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, default=STATUS_UPLOADED, index=True)

    # True only for the generated test fixture.  Never used for real analysis.
    is_synthetic = db.Column(db.Boolean, nullable=False, default=False)

    # Storage locations (relative to the project datasets/ directory).
    raw_dir = db.Column(db.String(500), nullable=True)
    processed_dir = db.Column(db.String(500), nullable=True)
    file_hash = db.Column(db.String(64), nullable=True, index=True)

    # Row counts recorded during ingestion.
    n_transactions = db.Column(db.Integer, nullable=True)
    n_addresses = db.Column(db.Integer, nullable=True)
    n_edges = db.Column(db.Integer, nullable=True)
    n_labelled_illicit = db.Column(db.Integer, nullable=True)
    n_labelled_licit = db.Column(db.Integer, nullable=True)
    n_unlabelled = db.Column(db.Integer, nullable=True)

    # Machine-readable validation output and provenance.
    validation_report = db.Column(db.JSON, nullable=True)
    warnings = db.Column(db.JSON, nullable=True)
    artifacts = db.Column(db.JSON, nullable=True)
    error_message = db.Column(db.Text, nullable=True)

    started_at = db.Column(db.DateTime(timezone=True), nullable=True)
    finished_at = db.Column(db.DateTime(timezone=True), nullable=True)
    duration_seconds = db.Column(db.Float, nullable=True)

    imported_by = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    importer = db.relationship("User", foreign_keys=[imported_by])

    transactions = db.relationship("Transaction", back_populates="dataset", passive_deletes=True)

    @property
    def is_usable(self) -> bool:
        """True when the import finished well enough to query and analyse."""
        return self.status in {STATUS_COMPLETED, STATUS_PARTIAL}

    def label_distribution(self) -> dict:
        return {
            "illicit": self.n_labelled_illicit or 0,
            "licit": self.n_labelled_licit or 0,
            "unknown": self.n_unlabelled or 0,
        }

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "status": self.status,
            "is_synthetic": self.is_synthetic,
            "file_hash": self.file_hash,
            "counts": {
                "transactions": self.n_transactions,
                "addresses": self.n_addresses,
                "edges": self.n_edges,
                "labels": self.label_distribution(),
            },
            "warnings": self.warnings or [],
            "artifacts": self.artifacts or {},
            "validation_report": self.validation_report or {},
            "error_message": self.error_message,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "duration_seconds": self.duration_seconds,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<DatasetImport {self.id} {self.name!r} source={self.source} status={self.status}>"
