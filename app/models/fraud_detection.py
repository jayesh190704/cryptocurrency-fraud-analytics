"""Machine-learning model registry and prediction records.

Design rule (from the project brief): predictions and evaluation metrics are
only ever written by an actual training / inference run.  Nothing in this module
generates a score on its own.
"""

from __future__ import annotations

from app.extensions import db
from app.models.base import TimestampMixin

TARGET_TRANSACTION = "transaction"
TARGET_ADDRESS = "address"


class MLModelVersion(TimestampMixin, db.Model):
    """A persisted, trained model artefact and its measured performance."""

    __tablename__ = "ml_model_versions"
    __table_args__ = (
        db.UniqueConstraint("name", "version", name="uq_model_name_version"),
    )

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False, index=True)
    version = db.Column(db.String(40), nullable=False)
    algorithm = db.Column(db.String(60), nullable=False)

    dataset_id = db.Column(
        db.Integer, db.ForeignKey("dataset_imports.id", ondelete="SET NULL"), nullable=True
    )

    trained_at = db.Column(db.DateTime(timezone=True), nullable=True)
    training_rows = db.Column(db.Integer, nullable=True)
    test_rows = db.Column(db.Integer, nullable=True)
    feature_count = db.Column(db.Integer, nullable=True)

    feature_names = db.Column(db.JSON, nullable=True)
    hyperparameters = db.Column(db.JSON, nullable=True)

    # Measured on a held-out split — never hand-written.
    metrics = db.Column(db.JSON, nullable=True)

    artifact_path = db.Column(db.String(500), nullable=True)
    is_active = db.Column(db.Boolean, nullable=False, default=False, index=True)
    notes = db.Column(db.Text, nullable=True)

    predictions = db.relationship("FraudPrediction", back_populates="model", passive_deletes=True)

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "algorithm": self.algorithm,
            "dataset_id": self.dataset_id,
            "trained_at": self.trained_at.isoformat() if self.trained_at else None,
            "training_rows": self.training_rows,
            "test_rows": self.test_rows,
            "feature_count": self.feature_count,
            "metrics": self.metrics or {},
            "is_active": self.is_active,
            "artifact_path": self.artifact_path,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<MLModelVersion {self.name} v{self.version} active={self.is_active}>"


class FraudPrediction(TimestampMixin, db.Model):
    """A stored fraud-classification result for a transaction or address."""

    __tablename__ = "fraud_predictions"
    __table_args__ = (
        db.Index("ix_fraud_predictions_txid_created", "txid", "created_at"),
    )

    id = db.Column(db.Integer, primary_key=True)

    target_type = db.Column(db.String(20), nullable=False, default=TARGET_TRANSACTION, index=True)
    txid = db.Column(db.String(120), nullable=True, index=True)
    address = db.Column(db.String(120), nullable=True, index=True)

    transaction_id = db.Column(
        db.Integer, db.ForeignKey("transactions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    address_id = db.Column(
        db.Integer, db.ForeignKey("addresses.id", ondelete="SET NULL"), nullable=True
    )
    model_version_id = db.Column(
        db.Integer, db.ForeignKey("ml_model_versions.id", ondelete="SET NULL"), nullable=True, index=True
    )

    model_name = db.Column(db.String(80), nullable=True)
    model_version = db.Column(db.String(40), nullable=True)

    predicted_class = db.Column(db.String(20), nullable=True, index=True)
    probability = db.Column(db.Float, nullable=True)  # model's illicit probability
    risk_score = db.Column(db.Float, nullable=True)  # 0-100 explainable score
    risk_category = db.Column(db.String(20), nullable=True, index=True)

    # Explainability: the features that pushed the decision.
    contributing_features = db.Column(db.JSON, nullable=True)
    feature_snapshot = db.Column(db.JSON, nullable=True)

    # How the assessment was produced: model / rules / combined.
    prediction_source = db.Column(db.String(20), nullable=False, default="model")
    notes = db.Column(db.Text, nullable=True)

    created_by = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )

    transaction = db.relationship("Transaction", back_populates="predictions")
    model = db.relationship("MLModelVersion", back_populates="predictions")

    def serialize(self) -> dict:
        return {
            "id": self.id,
            "target_type": self.target_type,
            "txid": self.txid,
            "address": self.address,
            "predicted_class": self.predicted_class,
            "probability": self.probability,
            "risk_score": self.risk_score,
            "risk_category": self.risk_category,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "prediction_source": self.prediction_source,
            "contributing_features": self.contributing_features or [],
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<FraudPrediction {self.id} txid={self.txid} score={self.risk_score}>"
