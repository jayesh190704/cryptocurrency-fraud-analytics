"""Bitcoin transaction graph models.

Modelling note — read before using the graph
--------------------------------------------
The platform stores two kinds of relationship, distinguished by
``TransactionInput.relationship``:

``RELATIONSHIP_UTXO``
    A genuine Bitcoin UTXO spend recovered from the live mempool.space API:
    a real input consuming a specific previous output.  Values and addresses are
    known.  This is *observed* on-chain structure.

``RELATIONSHIP_DATASET_EDGE``
    A directed link taken from the Elliptic / Elliptic++ transaction edge list.
    The published datasets are anonymised: transaction ids are integers rather
    than 64-character hashes, addresses are absent from the base Elliptic
    release, and values are not published.  An edge therefore records that
    "transaction A's output was consumed by transaction B" without any claim
    about individual satoshis or real-world ownership.

Neither kind of edge proves fraud, and no edge should be presented as evidence
of a transfer to a named person or entity.
"""

from __future__ import annotations

from app.extensions import db
from app.models.base import TimestampMixin

# --- Sources -----------------------------------------------------------------
SOURCE_ELLIPTIC = "elliptic"
SOURCE_ELLIPTIC_PLUS = "elliptic_plus"
SOURCE_MEMPOOL = "mempool"
SOURCE_SYNTHETIC = "synthetic"
VALID_SOURCES = {SOURCE_ELLIPTIC, SOURCE_ELLIPTIC_PLUS, SOURCE_MEMPOOL, SOURCE_SYNTHETIC}

# --- Labels ------------------------------------------------------------------
LABEL_ILLICIT = "illicit"
LABEL_LICIT = "licit"
LABEL_UNKNOWN = "unknown"
VALID_LABELS = {LABEL_ILLICIT, LABEL_LICIT, LABEL_UNKNOWN}

# Which authority supplied the label.
LABEL_SOURCE_DATASET = "dataset"
LABEL_SOURCE_MODEL = "model"
LABEL_SOURCE_NONE = "none"

# --- Edge semantics ----------------------------------------------------------
RELATIONSHIP_UTXO = "utxo"
RELATIONSHIP_DATASET_EDGE = "dataset_edge"
VALID_RELATIONSHIPS = {RELATIONSHIP_UTXO, RELATIONSHIP_DATASET_EDGE}

# --- Risk buckets ------------------------------------------------------------
RISK_LOW = "low"
RISK_MEDIUM = "medium"
RISK_HIGH = "high"
RISK_UNKNOWN = "unknown"


class Transaction(TimestampMixin, db.Model):
    """A Bitcoin transaction from a dataset import or a live API lookup."""

    __tablename__ = "transactions"
    __table_args__ = (
        db.UniqueConstraint("source", "txid", name="uq_transactions_source_txid"),
        db.Index("ix_transactions_source_label", "source", "label"),
        db.Index("ix_transactions_time_step", "time_step"),
    )

    id = db.Column(db.Integer, primary_key=True)

    # 64-char hash for real transactions, numeric string for the anonymised
    # Elliptic releases, ``SYN-*`` for the generated test fixture.
    txid = db.Column(db.String(120), nullable=False, index=True)
    source = db.Column(db.String(30), nullable=False, default=SOURCE_MEMPOOL)

    dataset_id = db.Column(
        db.Integer, db.ForeignKey("dataset_imports.id", ondelete="SET NULL"), nullable=True, index=True
    )
    dataset = db.relationship("DatasetImport", back_populates="transactions")

    # --- Dataset / temporal context ---
    time_step = db.Column(db.Integer, nullable=True)  # Elliptic 1..49
    timestamp = db.Column(db.DateTime(timezone=True), nullable=True, index=True)
    block_height = db.Column(db.Integer, nullable=True)

    # --- Labels (dataset ground truth; never invented) ---
    label = db.Column(db.String(20), nullable=True, index=True)
    label_source = db.Column(db.String(30), nullable=True, default=LABEL_SOURCE_NONE)

    # --- On-chain metrics (available for live transactions) ---
    size_bytes = db.Column(db.Integer, nullable=True)
    vsize = db.Column(db.Integer, nullable=True)
    weight = db.Column(db.Integer, nullable=True)
    fee_sats = db.Column(db.BigInteger, nullable=True)
    fee_rate = db.Column(db.Float, nullable=True)
    total_input_sats = db.Column(db.BigInteger, nullable=True)
    total_output_sats = db.Column(db.BigInteger, nullable=True)
    input_count = db.Column(db.Integer, nullable=True)
    output_count = db.Column(db.Integer, nullable=True)
    confirmed = db.Column(db.Boolean, nullable=True)
    confirmations = db.Column(db.Integer, nullable=True)

    # --- Derived assessment (written by the risk/prediction services) ---
    risk_score = db.Column(db.Float, nullable=True)
    risk_category = db.Column(db.String(20), nullable=True, index=True)

    # Key into the processed feature store (see app/dataset/feature_store.py).
    features_ref = db.Column(db.String(255), nullable=True)

    extra = db.Column(db.JSON, nullable=True)

    inputs = db.relationship(
        "TransactionInput",
        back_populates="transaction",
        cascade="all, delete-orphan",
        passive_deletes=True,
        foreign_keys="TransactionInput.transaction_id",
    )
    outputs = db.relationship(
        "TransactionOutput",
        back_populates="transaction",
        cascade="all, delete-orphan",
        passive_deletes=True,
        foreign_keys="TransactionOutput.transaction_id",
    )
    predictions = db.relationship(
        "FraudPrediction", back_populates="transaction", passive_deletes=True
    )

    def serialize(self, include_structure: bool = False) -> dict:
        data = {
            "id": self.id,
            "txid": self.txid,
            "source": self.source,
            "dataset_id": self.dataset_id,
            "time_step": self.time_step,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "block_height": self.block_height,
            "label": self.label,
            "label_source": self.label_source,
            "size_bytes": self.size_bytes,
            "fee_sats": self.fee_sats,
            "fee_rate": self.fee_rate,
            "total_input_sats": self.total_input_sats,
            "total_output_sats": self.total_output_sats,
            "input_count": self.input_count,
            "output_count": self.output_count,
            "confirmed": self.confirmed,
            "confirmations": self.confirmations,
            "risk_score": self.risk_score,
            "risk_category": self.risk_category,
        }
        if include_structure:
            data["inputs"] = [i.serialize() for i in self.inputs]
            data["outputs"] = [o.serialize() for o in self.outputs]
        return data

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Transaction {self.id} {self.txid} source={self.source} label={self.label}>"


class TransactionInput(db.Model):
    """An input of a transaction.

    For live Bitcoin data this is a real UTXO spend (``relationship='utxo'``).
    For the anonymised Elliptic edge list it records a transaction→transaction
    link (``relationship='dataset_edge'``) where the value is unknown.
    """

    __tablename__ = "transaction_inputs"
    __table_args__ = (
        db.Index("ix_transaction_inputs_tx_prev", "transaction_id", "prev_txid"),
    )

    id = db.Column(db.Integer, primary_key=True)
    transaction_id = db.Column(
        db.Integer, db.ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    index = db.Column(db.Integer, nullable=False, default=0)

    # Previous transaction being spent (string form always kept so external
    # references survive even when we never ingest that transaction).
    prev_txid = db.Column(db.String(120), nullable=True, index=True)
    prev_transaction_id = db.Column(
        db.Integer, db.ForeignKey("transactions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    prev_vout = db.Column(db.Integer, nullable=True)

    address_id = db.Column(
        db.Integer, db.ForeignKey("addresses.id", ondelete="SET NULL"), nullable=True, index=True
    )
    value_sats = db.Column(db.BigInteger, nullable=True)

    source = db.Column(db.String(30), nullable=False, default=SOURCE_MEMPOOL)
    relationship = db.Column(db.String(20), nullable=False, default=RELATIONSHIP_UTXO)
    created_at = db.Column(db.DateTime(timezone=True), nullable=True)

    transaction = db.relationship(
        "Transaction", back_populates="inputs", foreign_keys=[transaction_id]
    )
    prev_transaction = db.relationship("Transaction", foreign_keys=[prev_transaction_id])
    address = db.relationship("Address", back_populates="inputs")

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "index": self.index,
            "prev_txid": self.prev_txid,
            "prev_vout": self.prev_vout,
            "address": self.address.address if self.address else None,
            "value_sats": self.value_sats,
            "relationship": self.relationship,
            "source": self.source,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<TransactionInput tx={self.transaction_id} prev={self.prev_txid}>"


class TransactionOutput(db.Model):
    """An output of a transaction (real UTXO outputs only)."""

    __tablename__ = "transaction_outputs"
    __table_args__ = (
        db.Index("ix_transaction_outputs_tx_address", "transaction_id", "address_id"),
    )

    id = db.Column(db.Integer, primary_key=True)
    transaction_id = db.Column(
        db.Integer, db.ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    index = db.Column(db.Integer, nullable=False, default=0)

    address_id = db.Column(
        db.Integer, db.ForeignKey("addresses.id", ondelete="SET NULL"), nullable=True, index=True
    )
    value_sats = db.Column(db.BigInteger, nullable=True)
    script_type = db.Column(db.String(40), nullable=True)
    spent = db.Column(db.Boolean, nullable=True)

    source = db.Column(db.String(30), nullable=False, default=SOURCE_MEMPOOL)
    created_at = db.Column(db.DateTime(timezone=True), nullable=True)

    transaction = db.relationship(
        "Transaction", back_populates="outputs", foreign_keys=[transaction_id]
    )
    address = db.relationship("Address", back_populates="outputs")

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "index": self.index,
            "address": self.address.address if self.address else None,
            "value_sats": self.value_sats,
            "script_type": self.script_type,
            "spent": self.spent,
            "source": self.source,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<TransactionOutput tx={self.transaction_id} idx={self.index}>"
