"""Investigation workspace models."""

from __future__ import annotations

from app.extensions import db
from app.models.base import TimestampMixin

STATUS_OPEN = "open"
STATUS_IN_PROGRESS = "in_progress"
STATUS_CLOSED = "closed"
STATUS_ARCHIVED = "archived"
VALID_STATUSES = {STATUS_OPEN, STATUS_IN_PROGRESS, STATUS_CLOSED, STATUS_ARCHIVED}

# How a transaction became part of an investigation.
RELATION_SEED = "seed"
RELATION_TRACING = "tracing"
RELATION_MANUAL = "manual"
VALID_RELATIONS = {RELATION_SEED, RELATION_TRACING, RELATION_MANUAL}


class Investigation(TimestampMixin, db.Model):
    """A saved investigative case."""

    __tablename__ = "investigations"
    __table_args__ = (db.Index("ix_investigations_status_risk", "status", "risk_level"),)

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, nullable=True)

    status = db.Column(db.String(20), nullable=False, default=STATUS_OPEN, index=True)
    risk_level = db.Column(db.String(20), nullable=False, default="unknown", index=True)
    risk_score = db.Column(db.Float, nullable=True)

    # Starting point of the case.
    start_txid = db.Column(db.String(120), nullable=True, index=True)
    start_address = db.Column(db.String(120), nullable=True, index=True)

    created_by = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    assigned_to = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )

    # Snapshot of the last trace / graph run saved with the case.
    trace_parameters = db.Column(db.JSON, nullable=True)
    trace_result = db.Column(db.JSON, nullable=True)

    closed_at = db.Column(db.DateTime(timezone=True), nullable=True)

    creator = db.relationship("User", foreign_keys=[created_by])
    assignee = db.relationship("User", foreign_keys=[assigned_to])

    transactions = db.relationship(
        "InvestigationTransaction",
        back_populates="investigation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    notes = db.relationship(
        "InvestigationNote",
        back_populates="investigation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="InvestigationNote.created_at.desc()",
    )

    def serialize(self, include_relations: bool = False) -> dict:
        data = {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "status": self.status,
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "start_txid": self.start_txid,
            "start_address": self.start_address,
            "created_by": self.created_by,
            "assigned_to": self.assigned_to,
            "transaction_count": len(self.transactions),
            "note_count": len(self.notes),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "closed_at": self.closed_at.isoformat() if self.closed_at else None,
        }
        if include_relations:
            data["transactions"] = [t.serialize() for t in self.transactions]
            data["notes"] = [n.serialize() for n in self.notes]
        return data

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Investigation {self.id} {self.title!r} status={self.status}>"


class InvestigationTransaction(db.Model):
    """Association between an investigation and a transaction."""

    __tablename__ = "investigation_transactions"
    __table_args__ = (
        db.UniqueConstraint("investigation_id", "transaction_id", name="uq_investigation_transaction"),
    )

    id = db.Column(db.Integer, primary_key=True)
    investigation_id = db.Column(
        db.Integer, db.ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    transaction_id = db.Column(
        db.Integer, db.ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True
    )

    relation = db.Column(db.String(20), nullable=False, default=RELATION_MANUAL)
    note = db.Column(db.Text, nullable=True)
    added_by = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at = db.Column(db.DateTime(timezone=True), nullable=True)

    investigation = db.relationship("Investigation", back_populates="transactions")
    transaction = db.relationship("Transaction")

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "transaction_id": self.transaction_id,
            "txid": self.transaction.txid if self.transaction else None,
            "relation": self.relation,
            "note": self.note,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class InvestigationNote(db.Model):
    """A timestamped note attached to an investigation."""

    __tablename__ = "investigation_notes"

    id = db.Column(db.Integer, primary_key=True)
    investigation_id = db.Column(
        db.Integer, db.ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    author_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    body = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=True)

    investigation = db.relationship("Investigation", back_populates="notes")
    author = db.relationship("User")

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "investigation_id": self.investigation_id,
            "author": self.author.display_name if self.author else None,
            "body": self.body,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
