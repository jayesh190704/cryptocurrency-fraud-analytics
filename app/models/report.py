"""Generated report model.

A report is a *materialised artefact*: the investigation service assembles the
evidence, the report service writes a file to disk and records one row here per
format.  Because the row carries the file name, size and status, the download
endpoint never has to guess where an artefact lives or whether it still exists.

Honesty notes
-------------
* ``status`` distinguishes ``ready`` from ``failed`` so a failed render is
  recorded and surfaced rather than silently swallowed.
* The stored ``summary`` is a small snapshot (counts, risk band, model name) used
  for list display only.  The authoritative content is the generated file.
"""

from __future__ import annotations

from app.extensions import db
from app.models.base import TimestampMixin

# Export formats (spec PAGE 9: PDF, CSV, JSON, graph image).
FORMAT_PDF = "pdf"
FORMAT_CSV = "csv"
FORMAT_JSON = "json"
FORMAT_GRAPH = "graph"
FORMAT_ORDER = (FORMAT_PDF, FORMAT_CSV, FORMAT_JSON, FORMAT_GRAPH)
VALID_FORMATS = set(FORMAT_ORDER)

FORMAT_LABELS = {
    FORMAT_PDF: "PDF document",
    FORMAT_CSV: "CSV export",
    FORMAT_JSON: "JSON export",
    FORMAT_GRAPH: "Graph image",
}
FORMAT_MIME_TYPES = {
    FORMAT_PDF: "application/pdf",
    FORMAT_CSV: "text/csv; charset=utf-8",
    FORMAT_JSON: "application/json; charset=utf-8",
    FORMAT_GRAPH: "image/svg+xml; charset=utf-8",
}
FORMAT_EXTENSIONS = {
    FORMAT_PDF: ".pdf",
    FORMAT_CSV: ".csv",
    FORMAT_JSON: ".json",
    FORMAT_GRAPH: ".svg",
}

STATUS_READY = "ready"
STATUS_FAILED = "failed"


class Report(TimestampMixin, db.Model):
    """One generated artefact attached to an investigation."""

    __tablename__ = "reports"
    __table_args__ = (
        db.Index("ix_reports_investigation_format", "investigation_id", "format"),
    )

    id = db.Column(db.Integer, primary_key=True)
    investigation_id = db.Column(
        db.Integer,
        db.ForeignKey("investigations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    format = db.Column(db.String(12), nullable=False, index=True)
    title = db.Column(db.String(200), nullable=False)

    # Relative path inside REPORTS_DIR; the on-disk file is the artefact.
    filename = db.Column(db.String(255), nullable=True)
    mime_type = db.Column(db.String(80), nullable=True)
    size_bytes = db.Column(db.Integer, nullable=True)

    status = db.Column(db.String(20), nullable=False, default=STATUS_READY, index=True)
    error_message = db.Column(db.Text, nullable=True)

    generated_by = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    summary = db.Column(db.JSON, nullable=True)

    investigation = db.relationship(
        "Investigation",
        backref=db.backref(
            "reports", lazy="dynamic", cascade="all, delete-orphan", passive_deletes=True
        ),
    )
    author = db.relationship("User", foreign_keys=[generated_by])

    @property
    def is_ready(self) -> bool:
        return self.status == STATUS_READY

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "investigation_id": self.investigation_id,
            "format": self.format,
            "format_label": FORMAT_LABELS.get(self.format, self.format),
            "title": self.title,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "status": self.status,
            "error_message": self.error_message,
            "summary": self.summary or {},
            "generated_by": self.generated_by,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Report {self.id} inv={self.investigation_id} {self.format} {self.status}>"
