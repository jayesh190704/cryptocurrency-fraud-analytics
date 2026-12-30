"""Fraud prediction service.

Runs the active (or a chosen) trained model against one stored transaction and
persists the result.  It keeps the three risk quantities distinct end to end:

* ``probability``       — the model's illicit probability (a column).
* ``model_score``       — that probability on a 0-100 scale.
* ``rule_score``        — the transparent rule-based score.
* ``risk_score``        — the configurable blended final assessment (a column).

The extra breakdown is stored inside the prediction's JSON snapshot column so
the *Investigation* and *Reports* phases can re-display it without the model
being loaded.

Scope note
----------
The shipped model is trained on the transaction feature set, so predictions are
**transaction-scoped**.  Address-level scoring would need an address feature
matrix (Elliptic++); it is deliberately not faked here.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import select

from app.extensions import db
from app.ml import scoring as ml_scoring
from app.ml import training as ml_training
from app.ml.features import FEATURE_SCHEMA_VERSION
from app.ml.features import FeatureError
from app.ml.features import build_feature_set
from app.ml.provenance import (
    SCHEMA_V3_FEATURE_NAMES,
    feature_schema_fingerprint,
    is_compatible_schema_v3,
)
from app.ml.scoring import RiskConfig
from app.models import FraudPrediction, Transaction
from app.models.audit_log import ACTION_FRAUD_PREDICT, STATUS_SUCCESS
from app.services import dataset_service, ml_service

DECISION_THRESHOLD = 0.5
TARGET_TRANSACTION = "transaction"

DISCLAIMER = (
    "A prediction is a statistical indicator produced from stored data. It is not "
    "proof of criminal conduct, does not attribute an address to any person or "
    "organisation, and must be corroborated by an investigator."
)


class FraudServiceError(Exception):
    """Raised when a prediction cannot be produced."""

    def __init__(self, message: str, code: str = "prediction_failed"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(payload: dict, *, user=None) -> dict:
    """Score one transaction and persist the result."""
    if not isinstance(payload, dict):
        raise FraudServiceError("A JSON object body is required.", "invalid_request")

    target_type = str(payload.get("target_type") or TARGET_TRANSACTION).strip().lower()
    if target_type != TARGET_TRANSACTION:
        raise FraudServiceError(
            "The current model is transaction-scoped; address scoring is not supported yet.",
            "unsupported_target",
        )

    txid = str(payload.get("txid") or "").strip()
    if not txid:
        raise FraudServiceError("A transaction id (txid) is required.", "invalid_request")
    if len(txid) > 120:
        raise FraudServiceError("That transaction id is too long.", "invalid_request")

    model = _resolve_model(payload)
    bundle = ml_service.load_bundle(model)
    if bundle is None:
        raise FraudServiceError(
            "The model artefact could not be loaded. Train the model again.",
            "model_artifact_missing",
        )
    _validate_feature_schema(bundle)
    if list(model.feature_names or []) != list(bundle["feature_names"]):
        raise FraudServiceError(
            "The model registry feature list does not match its stored schema v3 artifact.",
            "feature_schema_mismatch",
        )
    pipeline = bundle["pipeline"]
    model_features = list(bundle.get("feature_names") or [])
    groups = dict(bundle.get("groups") or {})

    import_record = dataset_service.get_import(model.dataset_id)
    if import_record is None:
        raise FraudServiceError(
            "The dataset this model was trained on is no longer available.",
            "dataset_missing",
        )

    try:
        feature_set = build_feature_set(import_record)
    except FeatureError as exc:
        raise FraudServiceError(str(exc), "features_unavailable") from exc

    if bundle.get("feature_schema_fingerprint") != feature_schema_fingerprint(
        feature_set.feature_schema_metadata
    ):
        raise FraudServiceError(
            "The dataset feature provenance does not match this model's recorded "
            "schema v3 contract. Retrain on the current dataset.",
            "feature_schema_mismatch",
        )

    column_index = _align_columns(feature_set.feature_names, model_features)
    position = feature_set.index_of(txid)
    if position is None:
        raise FraudServiceError(
            f"Transaction '{txid}' is not in the feature set for dataset "
            f"'{import_record.name}'. Predictions are limited to imported records.",
            "not_in_feature_set",
        )

    matrix = feature_set.matrix[:, column_index]
    x_row = matrix[position : position + 1]
    raw_score = float(
        ml_training.score_records(
            pipeline,
            x_row,
            score_mode=bundle.get("score_mode", "proba"),
            score_range=bundle.get("score_range"),
        )[0]
    )
    raw_score = float(np.clip(raw_score, 0.0, 1.0))
    was_supervised = model.algorithm in ml_training.SUPERVISED_ALGORITHMS

    if was_supervised:
        probability = raw_score
        predicted_class = "illicit" if probability >= DECISION_THRESHOLD else "licit"
        anomaly_score = None
    else:
        # Isolation Forest has no illicit probability or illicit/licit class.
        probability = None
        predicted_class = "unknown"
        anomaly_score = raw_score

    transaction = db.session.execute(
        select(Transaction).where(Transaction.txid == txid)
    ).scalars().first()

    config = _risk_config(payload.get("risk_config"))
    breakdown = ml_scoring.explainable_risk(
        probability if was_supervised else 0.0,
        out_degree=feature_set.value(txid, "out_degree"),
        in_degree=feature_set.value(txid, "in_degree"),
        config=config,
    )
    contributions, method = ml_scoring.local_contributions(
        pipeline, x_row, model_features, groups
    )
    snapshot = _feature_snapshot(feature_set, txid, contributions)

    was_supervised = model.algorithm in ml_training.SUPERVISED_ALGORITHMS
    if was_supervised:
        final_score = breakdown.final_score
    else:
        # Unsup anomaly score is never called a probability or illicit class.
        final_score = round(anomaly_score * 100.0, 2)
        breakdown.category = ml_scoring.categorise(final_score, config)
        breakdown.final_score = final_score

    record = FraudPrediction(
        target_type=TARGET_TRANSACTION,
        txid=txid,
        transaction_id=getattr(transaction, "id", None),
        model_version_id=model.id,
        model_name=model.name,
        model_version=model.version,
        predicted_class=predicted_class,
        probability=round(probability, 6) if probability is not None else None,
        risk_score=final_score,
        risk_category=breakdown.category,
        contributing_features=contributions,
        feature_snapshot={
            "features": snapshot,
            "risk_breakdown": {
                "probability": None if not was_supervised else breakdown.probability,
                "model_score": None if not was_supervised else breakdown.model_score,
                "rule_score": breakdown.rule_score,
                "final_score": breakdown.final_score,
                "category": breakdown.category,
                "weights": {"model": breakdown.model_weight, "rules": breakdown.rule_weight},
                "rules": breakdown.contributions,
                "contribution_method": method,
                "anomaly_score": anomaly_score,
                "assessment_type": "supervised" if was_supervised else "unsupervised_anomaly",
            },
        },
        prediction_source="combined" if was_supervised else "anomaly",
        created_by=getattr(user, "id", None),
        notes=(
            "Model probability, rule score and final assessment are reported separately; "
            "the final assessment is a configurable blend of the first two."
        ),
    )
    db.session.add(record)
    db.session.commit()

    from app.services import auth_service

    auth_service.record_audit(
        ACTION_FRAUD_PREDICT,
        STATUS_SUCCESS,
        user=user,
        target=txid,
        details=(
            f"model={model.version} probability={record.probability} "
            f"risk_score={record.risk_score} category={record.risk_category}"
        ),
    )

    out = prediction_payload(record)
    if transaction is not None:
        out["ground_truth_label"] = transaction.label
    else:
        out["ground_truth_label"] = None
    out["model"] = {
        "id": model.id,
        "name": model.name,
        "version": model.version,
        "algorithm": model.algorithm,
        "display_name": ml_training.ALGORITHMS.get(model.algorithm, model.algorithm),
        "is_supervised": was_supervised,
        "feature_schema_version": bundle["feature_schema_version"],
        "split_strategy": (model.metrics or {}).get("split", {}).get("strategy"),
    }
    out["feature_schema"] = {
        "version": feature_set.feature_schema_version,
        "approved_raw_feature_count": feature_set.feature_schema_metadata[
            "approved_raw_feature_count"
        ],
        "graph_derived_feature_count": feature_set.feature_schema_metadata[
            "graph_derived_feature_count"
        ],
        "excluded_feature_count": feature_set.feature_schema_metadata[
            "excluded_feature_count"
        ],
        "excluded_feature_reasons": feature_set.feature_schema_metadata[
            "excluded_feature_reasons"
        ],
        "provenance_warning": feature_set.feature_schema_metadata["provenance_warning"],
    }
    out["dataset"] = {
        "id": import_record.id,
        "name": import_record.name,
        "is_synthetic": bool(import_record.is_synthetic),
    }
    out["notes"] = _prediction_notes(record, import_record)
    out["disclaimer"] = DISCLAIMER
    return out


def _validate_feature_schema(bundle: dict) -> None:
    schema = bundle.get("feature_schema")
    feature_names = bundle.get("feature_names")
    if (
        bundle.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
        or not is_compatible_schema_v3(schema)
        or feature_names != list(SCHEMA_V3_FEATURE_NAMES)
        or bundle.get("feature_schema_fingerprint") != feature_schema_fingerprint(schema)
    ):
        raise FraudServiceError(
            "This model uses a missing or incompatible feature schema v3 contract. Its artifact "
            "was retained; train a new model with the current feature schema.",
            "feature_schema_mismatch",
        )


def _resolve_model(payload: dict):
    model_id = payload.get("model_id")
    if model_id in (None, "", "active"):
        model = ml_service.active_model()
        if model is None:
            raise FraudServiceError(
                "No trained model is active. Train a model on the Model Evaluation page first.",
                "no_active_model",
            )
        return model
    model = ml_service.get_model(model_id)
    if model is None:
        raise FraudServiceError(f"Model #{model_id} was not found.", "model_not_found")
    return model


def _align_columns(current: list[str], expected: list[str]) -> list[int]:
    """Require the model and dataset to use the exact same ordered schema."""
    if current != expected or expected != list(SCHEMA_V3_FEATURE_NAMES):
        raise FraudServiceError(
            "The dataset features do not match the model's ordered schema v3 allowlist. "
            "Retrain the model.",
            "feature_mismatch",
        )
    return list(range(len(expected)))


def _risk_config(overrides) -> RiskConfig:
    if overrides is None:
        return ml_scoring.DEFAULT_RISK_CONFIG
    if not isinstance(overrides, dict):
        raise FraudServiceError("risk_config must be an object.", "invalid_request")
    try:
        return RiskConfig.from_overrides(overrides)
    except (TypeError, ValueError) as exc:
        raise FraudServiceError(f"Invalid risk_config: {exc}", "invalid_request") from exc


def _feature_snapshot(feature_set, txid: str, contributions: list[dict]) -> dict:
    """A compact, human-readable snapshot: engineered features + top contributors."""
    snapshot: dict[str, float] = {}
    for name in ("in_degree", "out_degree", "total_degree", "unique_neighbours", "pagerank", "time_step"):
        value = feature_set.value(txid, name)
        if value is not None:
            snapshot[name] = round(float(value), 6)
    for item in contributions:
        name = item.get("feature")
        if name and name not in snapshot:
            snapshot[name] = item.get("value")
    return snapshot


def _prediction_notes(record: FraudPrediction, import_record) -> list[str]:
    notes = [
        "Model probability is the classifier's illicit probability; it is not a statement of guilt.",
        "The rule-based score is built only from stored, observable facts.",
        "The final assessment is a configurable weighted blend of the two.",
    ]
    if bool(getattr(import_record, "is_synthetic", False)):
        notes.append(
            "This prediction used the synthetic test dataset; it demonstrates the pipeline "
            "and is not a real-world result."
        )
    return notes


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------
def _base_query():
    return select(FraudPrediction).order_by(
        FraudPrediction.created_at.desc(), FraudPrediction.id.desc()
    )


def list_predictions(limit: int = 50, *, txid: str | None = None) -> list[FraudPrediction]:
    stmt = _base_query()
    if txid:
        stmt = stmt.where(FraudPrediction.txid == txid)
    stmt = stmt.limit(max(1, min(int(limit), 500)))
    return list(db.session.execute(stmt).scalars().all())


def get_prediction(prediction_id) -> FraudPrediction | None:
    try:
        return db.session.get(FraudPrediction, int(prediction_id))
    except (TypeError, ValueError):
        return None


def prediction_payload(record: FraudPrediction) -> dict:
    """Full API representation, reconstructing the stored risk breakdown."""
    snapshot = record.feature_snapshot or {}
    breakdown = snapshot.get("risk_breakdown", {}) if isinstance(snapshot, dict) else {}
    return {
        "id": record.id,
        "target_type": record.target_type,
        "txid": record.txid,
        "address": record.address,
        "predicted_class": record.predicted_class,
        "probability": record.probability,
        "model_score": breakdown.get("model_score"),
        "rule_score": breakdown.get("rule_score"),
        "risk_score": record.risk_score,
        "risk_category": record.risk_category,
        "model_name": record.model_name,
        "model_version": record.model_version,
        "prediction_source": record.prediction_source,
        "contributing_features": record.contributing_features or [],
        "contribution_method": breakdown.get("contribution_method"),
        "anomaly_score": breakdown.get("anomaly_score"),
        "assessment_type": breakdown.get("assessment_type"),
        "risk_rules": breakdown.get("rules", []),
        "risk_weights": breakdown.get("weights", {}),
        "feature_snapshot": snapshot.get("features", {}),
        "created_at": record.created_at.isoformat() if record.created_at else None,
    }


def recent_predictions(limit: int = 10) -> list[dict]:
    return [prediction_payload(record) for record in list_predictions(limit)]


def prediction_stats() -> dict:
    """Small summary used by the dashboard and the detection page header."""
    total = db.session.execute(
        select(db.func.count()).select_from(FraudPrediction)
    ).scalar_one()
    if not total:
        return {"total": 0, "illicit": 0, "licit": 0, "high_risk": 0, "last_at": None}
    illicit = db.session.execute(
        select(db.func.count()).select_from(FraudPrediction).where(FraudPrediction.predicted_class == "illicit")
    ).scalar_one()
    high_risk = db.session.execute(
        select(db.func.count()).select_from(FraudPrediction).where(FraudPrediction.risk_category == "high")
    ).scalar_one()
    latest = db.session.execute(
        select(FraudPrediction.created_at).order_by(FraudPrediction.created_at.desc()).limit(1)
    ).scalar_one_or_none()
    return {
        "total": int(total),
        "illicit": int(illicit),
        "licit": int(total - illicit),
        "high_risk": int(high_risk),
        "last_at": latest.isoformat() if latest else None,
    }


def latest_for_txid(txid: str) -> dict | None:
    stmt = (
        select(FraudPrediction)
        .where(FraudPrediction.txid == txid)
        .order_by(FraudPrediction.created_at.desc(), FraudPrediction.id.desc())
        .limit(1)
    )
    record = db.session.execute(stmt).scalars().first()
    return prediction_payload(record) if record else None
