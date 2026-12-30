"""Fraud-prediction API tests (PAGE 6 backend).

A real model is trained through the API first, then predictions are requested
for a transaction that is genuinely present in the feature set.
"""

from __future__ import annotations

import pytest

from app.extensions import db
from app.ml.features import build_feature_set
from app.models import AuditLog
from app.models.audit_log import ACTION_FRAUD_PREDICT
from app.services import dataset_service

TRAIN_BODY = {"algorithm": "random_forest", "activate": True, "hyperparameters": {"n_estimators": 25}}


@pytest.fixture()
def trained(admin_client, synthetic_import):
    """Train and activate a model; return a txid that exists in the feature set."""
    response = admin_client.post("/api/models/train", json=TRAIN_BODY)
    assert response.status_code == 201, response.get_json()
    feature_set = build_feature_set(dataset_service.get_import(synthetic_import))
    return feature_set.txids[0]


# ---------------------------------------------------------------------------
# Page + auth
# ---------------------------------------------------------------------------
def test_fraud_page_requires_login(client):
    response = client.get("/fraud")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_fraud_page_renders(auth_client, synthetic_import):
    response = auth_client.get("/fraud")
    assert response.status_code == 200
    assert b"Fraud Detection" in response.data


def test_predict_requires_login(client, synthetic_import):
    response = client.post("/api/fraud/predict", json={"txid": "SYN-000000"})
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "not_authenticated"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_predict_without_active_model(auth_client, synthetic_import):
    response = auth_client.post("/api/fraud/predict", json={"txid": "SYN-000000"})
    assert response.status_code == 409
    assert response.get_json()["error"]["code"] == "no_active_model"


def test_predict_requires_txid(admin_client, trained):
    response = admin_client.post("/api/fraud/predict", json={"txid": "  "})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_predict_rejects_address_target(admin_client, trained):
    response = admin_client.post(
        "/api/fraud/predict", json={"target_type": "address", "txid": trained}
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "unsupported_target"


def test_predict_unknown_txid(admin_client, trained):
    response = admin_client.post("/api/fraud/predict", json={"txid": "NOT-IN-DATASET"})
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_in_feature_set"


# ---------------------------------------------------------------------------
# Successful prediction
# ---------------------------------------------------------------------------
def test_predict_returns_full_breakdown(app, admin_client, trained):
    response = admin_client.post("/api/fraud/predict", json={"txid": trained})
    assert response.status_code == 201
    data = response.get_json()["data"]

    assert data["txid"] == trained
    assert data["predicted_class"] in {"illicit", "licit"}
    assert 0.0 <= data["probability"] <= 1.0
    assert data["model_score"] is not None
    assert data["rule_score"] is not None
    assert 0.0 <= data["risk_score"] <= 100.0
    assert data["risk_category"] in {"low", "medium", "high"}
    assert data["model_version"].startswith("random_forest")
    assert data["created_at"]
    assert "contribution_method" in data
    assert data["notes"]
    assert data["disclaimer"]
    assert data["feature_schema"]["version"] == 3
    assert data["feature_schema"]["approved_raw_feature_count"] == 0
    assert data["feature_schema"]["graph_derived_feature_count"] == 5
    assert data["model"]["split_strategy"] == "temporal"

    audit = db.session.execute(
        db.select(AuditLog).where(AuditLog.action == ACTION_FRAUD_PREDICT)
    ).scalars().all()
    assert len(audit) == 1


def test_isolation_forest_is_reported_as_an_anomaly(admin_client, synthetic_import):
    trained = admin_client.post(
        "/api/models/train",
        json={
            "algorithm": "isolation_forest",
            "activate": True,
            "hyperparameters": {"n_estimators": 25, "contamination": 0.1},
        },
    )
    assert trained.status_code == 201, trained.get_json()

    feature_set = build_feature_set(dataset_service.get_import(synthetic_import))
    response = admin_client.post(
        "/api/fraud/predict",
        json={"txid": feature_set.txids[0]},
    )
    assert response.status_code == 201
    data = response.get_json()["data"]
    assert data["assessment_type"] == "unsupervised_anomaly"
    assert data["predicted_class"] == "unknown"
    assert data["probability"] is None
    assert 0.0 <= data["anomaly_score"] <= 1.0


def test_risk_config_changes_the_blend(admin_client, trained):
    """With rule_weight=0 the final assessment must equal the model score."""
    response = admin_client.post(
        "/api/fraud/predict",
        json={
            "txid": trained,
            "risk_config": {"model_weight": 1.0, "rule_weight": 0.0},
        },
    )
    assert response.status_code == 201
    data = response.get_json()["data"]

    assert data["risk_weights"]["model"] == pytest.approx(1.0)
    assert data["risk_weights"]["rules"] == pytest.approx(0.0)
    assert data["risk_score"] == pytest.approx(data["model_score"], abs=0.05)


def test_prediction_list_and_detail(app, admin_client, trained):
    created = admin_client.post("/api/fraud/predict", json={"txid": trained}).get_json()["data"]

    listing = admin_client.get("/api/fraud/predictions")
    assert listing.status_code == 200
    rows = listing.get_json()["data"]
    assert len(rows) == 1
    assert rows[0]["txid"] == trained

    detail = admin_client.get(f"/api/fraud/{created['id']}")
    assert detail.status_code == 200
    assert detail.get_json()["data"]["id"] == created["id"]


def test_prediction_detail_not_found(auth_client):
    response = auth_client.get("/api/fraud/424242")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "prediction_not_found"


def test_detection_page_renders_with_predictions(admin_client, trained):
    admin_client.post("/api/fraud/predict", json={"txid": trained})
    response = admin_client.get("/fraud")

    assert response.status_code == 200
    assert b"CHAINTRACE_FRAUD" in response.data
    assert trained.encode() in response.data
