"""Audit trail model.

Every security-relevant event (logins, logouts, failed attempts, later on
dataset imports and report generation) is written here so the platform has a
tamper-evident activity history.
"""

from __future__ import annotations

from app.extensions import db
from app.models.base import utcnow

# Audit action names (kept as constants so callers never typo a string).
ACTION_LOGIN = "auth.login"
ACTION_LOGIN_FAILED = "auth.login_failed"
ACTION_LOGOUT = "auth.logout"
ACTION_USER_CREATED = "auth.user_created"
ACTION_DATASET_IMPORT = "dataset.import"
ACTION_DATASET_IMPORT_FAILED = "dataset.import_failed"
ACTION_MODEL_TRAIN = "model.train"
ACTION_MODEL_ACTIVATE = "model.activate"
ACTION_FRAUD_PREDICT = "fraud.predict"
ACTION_INVESTIGATION_CREATE = "investigation.create"
ACTION_INVESTIGATION_UPDATE = "investigation.update"
ACTION_INVESTIGATION_NOTE = "investigation.note"
ACTION_INVESTIGATION_TRANSACTION = "investigation.transaction"
ACTION_INVESTIGATION_TRACE = "investigation.trace"
ACTION_REPORT_GENERATE = "report.generate"
ACTION_REPORT_GENERATE_FAILED = "report.generate_failed"

# Severity / outcome buckets.
STATUS_SUCCESS = "success"
STATUS_FAILURE = "failure"
STATUS_INFO = "info"
STATUS_WARNING = "warning"


class AuditLog(db.Model):
    """A single recorded platform event."""

    __tablename__ = "audit_logs"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    action = db.Column(db.String(80), nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, default=STATUS_INFO, index=True)
    target = db.Column(db.String(255), nullable=True)
    ip_address = db.Column(db.String(45), nullable=True)
    user_agent = db.Column(db.String(255), nullable=True)
    details = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    user = db.relationship(
        "User",
        backref=db.backref("audit_logs", lazy="dynamic"),
    )

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "action": self.action,
            "status": self.status,
            "target": self.target,
            "ip_address": self.ip_address,
            "details": self.details,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<AuditLog {self.id} {self.action} {self.status}>"
