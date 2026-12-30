"""Bitcoin address model.

Addresses are only populated when the source data actually contains them:
the Elliptic++ release (address-level features and edges) and live
mempool.space lookups.  The base Elliptic release has no address information, so
no address rows are invented for it.
"""

from __future__ import annotations

from app.extensions import db
from app.models.base import TimestampMixin


class Address(TimestampMixin, db.Model):
    """An observed Bitcoin address."""

    __tablename__ = "addresses"
    __table_args__ = (
        db.UniqueConstraint("source", "address", name="uq_addresses_source_address"),
        db.Index("ix_addresses_source_label", "source", "label"),
    )

    id = db.Column(db.Integer, primary_key=True)
    address = db.Column(db.String(120), nullable=False, index=True)
    source = db.Column(db.String(30), nullable=False, default="mempool")

    dataset_id = db.Column(
        db.Integer, db.ForeignKey("dataset_imports.id", ondelete="SET NULL"), nullable=True, index=True
    )
    time_step = db.Column(db.Integer, nullable=True)

    label = db.Column(db.String(20), nullable=True, index=True)
    label_source = db.Column(db.String(30), nullable=True, default="none")

    first_seen = db.Column(db.DateTime(timezone=True), nullable=True)
    last_seen = db.Column(db.DateTime(timezone=True), nullable=True)

    tx_count = db.Column(db.Integer, nullable=True)
    total_received_sats = db.Column(db.BigInteger, nullable=True)
    total_sent_sats = db.Column(db.BigInteger, nullable=True)

    risk_score = db.Column(db.Float, nullable=True)
    risk_category = db.Column(db.String(20), nullable=True, index=True)

    features_ref = db.Column(db.String(255), nullable=True)
    extra = db.Column(db.JSON, nullable=True)

    inputs = db.relationship("TransactionInput", back_populates="address", passive_deletes=True)
    outputs = db.relationship("TransactionOutput", back_populates="address", passive_deletes=True)

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "address": self.address,
            "source": self.source,
            "dataset_id": self.dataset_id,
            "time_step": self.time_step,
            "label": self.label,
            "tx_count": self.tx_count,
            "total_received_sats": self.total_received_sats,
            "total_sent_sats": self.total_sent_sats,
            "risk_score": self.risk_score,
            "risk_category": self.risk_category,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Address {self.id} {self.address} source={self.source}>"


class AddressEdge(db.Model):
    """A directed address→address link taken from an address edge list.

    Only the Elliptic++ release publishes address-level edges (``AddrAddr_edgelist``);
    the base Elliptic release does not.  As with transaction edges, a link is a
    structural observation ("address A's output was consumed by address B"), not
    proof of fraud or of shared ownership.
    """

    __tablename__ = "address_edges"
    __table_args__ = (
        db.Index("ix_address_edges_pair", "source_address_id", "target_address_id"),
    )

    id = db.Column(db.Integer, primary_key=True)

    source_address_id = db.Column(
        db.Integer, db.ForeignKey("addresses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_address_id = db.Column(
        db.Integer, db.ForeignKey("addresses.id", ondelete="CASCADE"), nullable=False, index=True
    )

    source = db.Column(db.String(30), nullable=False, default="elliptic_plus")
    relationship = db.Column(db.String(20), nullable=False, default="dataset_edge")
    created_at = db.Column(db.DateTime(timezone=True), nullable=True)

    source_address = db.relationship("Address", foreign_keys=[source_address_id])
    target_address = db.relationship("Address", foreign_keys=[target_address_id])

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "source_address": self.source_address.address if self.source_address else None,
            "target_address": self.target_address.address if self.target_address else None,
            "relationship": self.relationship,
            "source": self.source,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<AddressEdge {self.id} {self.source_address_id}->{self.target_address_id}>"
