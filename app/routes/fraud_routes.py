"""Fraud detection routes.

``GET  /fraud``                       the detection page (HTML)
``POST /api/fraud/predict``           score one transaction
``GET  /api/fraud/predictions``       recent stored predictions
``GET  /api/fraud/<prediction_id>``   one stored prediction

Routes stay thin: validation and orchestration live in
:mod:`app.services.fraud_service`.
"""

from __future__ import annotations

import logging

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.services import dataset_service, fraud_service, ml_service
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

fraud_bp = Blueprint("fraud", __name__)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
@fraud_bp.get("/fraud")
@login_required
def detection_page():
    imports = dataset_service.list_imports(limit=50)
    datasets = [
        {
            "id": record.id,
            "name": record.name,
            "source": record.source,
            "is_synthetic": bool(record.is_synthetic),
            "usable": record.is_usable,
        }
        for record in imports
        if record.is_usable
    ]
    return render_template(
        "fraud_detection.html",
        datasets=datasets,
        models=ml_service.registry_rows(),
        active_model=ml_service.active_model_payload(),
        predictions=fraud_service.recent_predictions(limit=12),
        stats=fraud_service.prediction_stats(),
    )


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@fraud_bp.post("/api/fraud/predict")
@login_required
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        result = fraud_service.predict(payload, user=current_user)
    except fraud_service.FraudServiceError as exc:
        status = 404 if exc.code in {"dataset_missing", "not_in_feature_set", "model_not_found"} else 400
        if exc.code == "no_active_model":
            status = 409
        return api_error(str(exc), status=status, code=exc.code)
    return api_success(result, status=201)


@fraud_bp.get("/api/fraud/predictions")
@login_required
def api_predictions():
    txid = (request.args.get("txid") or "").strip() or None
    try:
        limit = int(request.args.get("limit", 50))
    except (TypeError, ValueError):
        limit = 50
    rows = fraud_service.list_predictions(limit=limit, txid=txid)
    return api_success([fraud_service.prediction_payload(row) for row in rows])


@fraud_bp.get("/api/fraud/<int:prediction_id>")
@login_required
def api_prediction(prediction_id: int):
    record = fraud_service.get_prediction(prediction_id)
    if record is None:
        return api_error(
            "That prediction was not found.", status=404, code="prediction_not_found"
        )
    return api_success(fraud_service.prediction_payload(record))
