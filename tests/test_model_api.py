"""Model registry + training API tests (PAGE 8 backend)."""

from __future__ import annotations

from app.extensions import db
from app.models import AuditLog
from app.models.audit_log import ACTION_MODEL_ACTIVATE, ACTION_MODEL_TRAIN

TRAIN_BODY = {
    "algorithm": "random_forest",
    "test_size": 0.3,
    "activate": True,
    "hyperparameters": {"n_estimators": 25},
}


def _train(client, **overrides):
    body = {**TRAIN_BODY, **overrides}
    return client.post("/api/models/train", json=body)


def test_models_page_requires_login(client):
    response = client.get("/models")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_models_page_renders(admin_client, synthetic_import):
    response = admin_client.get("/models")

    assert response.status_code == 200
    assert b"Model Evaluation" in response.data
    assert b"Train a model" in response.data


def test_train_requires_login(client, synthetic_import):
    response = client.post("/api/models/train", json=TRAIN_BODY)
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "not_authenticated"


def test_investigator_cannot_train_or_activate(auth_client, synthetic_import):
    train = _train(auth_client)
    assert train.status_code == 403
    assert train.get_json()["error"]["code"] == "forbidden"

    activate = auth_client.post("/api/models/999/activate", json={})
    assert activate.status_code == 403


def test_train_unknown_algorithm(admin_client, synthetic_import):
    response = _train(admin_client, algorithm="not-a-model")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "training_failed"


def test_train_without_dataset(admin_client):
    """No import exists -> training cannot proceed."""
    response = _train(admin_client)
    assert response.status_code == 400


def test_train_registers_and_activates(app, admin_client, synthetic_import):
    response = _train(admin_client)
    assert response.status_code == 201
    data = response.get_json()["data"]

    assert data["algorithm"] == "random_forest"
    assert data["version"].startswith("random_forest")
    assert data["is_active"] is True
    assert data["metrics"]["confusion_matrix"]
    assert data["training_notes"]
    assert data["feature_schema_version"] == 3
    assert data["approved_raw_feature_count"] == 0
    assert data["graph_derived_feature_count"] == 5
    assert data["split_strategy"] == "temporal"
    assert data["feature_schema"]["ordered_feature_names"] == [
        "in_degree",
        "out_degree",
        "total_degree",
        "unique_neighbours",
        "avg_neighbour_degree",
    ]

    listing = admin_client.get("/api/models")
    assert listing.status_code == 200
    assert len(listing.get_json()["data"]) == 1

    audit = db.session.execute(
        db.select(AuditLog).where(AuditLog.action == ACTION_MODEL_TRAIN)
    ).scalars().all()
    assert len(audit) == 1


def test_training_registers_without_activation_by_default(admin_client, synthetic_import):
    response = admin_client.post(
        "/api/models/train",
        json={"algorithm": "random_forest", "hyperparameters": {"n_estimators": 10}},
    )

    assert response.status_code == 201, response.get_json()
    result = response.get_json()["data"]
    assert result["is_active"] is False
    assert result["split_strategy"] == "temporal"


def test_evaluation_summary_shape(admin_client, synthetic_import):
    _train(admin_client)
    response = admin_client.get("/api/models/evaluation")
    data = response.get_json()["data"]

    assert data["models"]
    assert data["best_model_id"] == data["models"][0]["id"]
    assert data["active_model_id"] == data["models"][0]["id"]
    assert data["algorithms"]
    assert data["class_distribution"]["illicit"] > 0
    assert data["class_distribution"]["is_synthetic"] is True


def test_model_detail_and_activation(app, admin_client, synthetic_import):
    first = _train(admin_client, activate=False).get_json()["data"]
    second = _train(
        admin_client, algorithm="logistic_regression", activate=True, hyperparameters={}
    ).get_json()["data"]

    assert first["is_active"] is False
    assert second["is_active"] is True

    detail = admin_client.get(f"/api/models/{first['id']}")
    assert detail.status_code == 200
    assert detail.get_json()["data"]["metrics"]["confusion_matrix"]

    activated = admin_client.post(f"/api/models/{first['id']}/activate", json={})
    assert activated.status_code == 200
    assert activated.get_json()["data"]["is_active"] is True

    registry = admin_client.get("/api/models").get_json()["data"]
    assert sum(1 for row in registry if row["is_active"]) == 1

    audit = db.session.execute(
        db.select(AuditLog).where(AuditLog.action == ACTION_MODEL_ACTIVATE)
    ).scalars().all()
    assert len(audit) == 1


def test_model_detail_not_found(admin_client):
    response = admin_client.get("/api/models/9999")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "model_not_found"


def test_evaluation_page_renders_with_a_model(admin_client, synthetic_import):
    _train(admin_client)
    response = admin_client.get("/models")

    assert response.status_code == 200
    assert b"random_forest" in response.data
    assert b"CHAINTRACE_MODELS" in response.data
