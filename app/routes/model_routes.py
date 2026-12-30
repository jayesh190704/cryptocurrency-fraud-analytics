"""Model evaluation routes.

``GET  /models``                          the evaluation page (HTML)
``POST /api/models/train``                train + register a model
``GET  /api/models``                      the model registry
``GET  /api/models/evaluation``           comparison + class distribution
``POST /api/models/<model_id>/activate``  set a model as the active one

Training is compute-heavy, so it is deliberately the only write endpoint here;
everything else reads the persisted registry.
"""

from __future__ import annotations

import logging

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.services import dataset_service, ml_service
from app.utils.authz import admin_required
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

model_bp = Blueprint("models", __name__)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
@model_bp.get("/models")
@login_required
def evaluation_page():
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
        "model_evaluation.html",
        datasets=datasets,
        evaluation=ml_service.evaluation_summary(),
    )


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@model_bp.post("/api/models/train")
@login_required
@admin_required
def api_train():
    payload = request.get_json(silent=True) or {}
    try:
        result = ml_service.train_model(payload, user=current_user)
    except ml_service.MLServiceError as exc:
        return api_error(str(exc), status=400, code="training_failed")
    return api_success(result, status=201)


@model_bp.get("/api/models")
@login_required
def api_list():
    return api_success(ml_service.registry_rows())


@model_bp.get("/api/models/evaluation")
@login_required
def api_evaluation():
    return api_success(ml_service.evaluation_summary())


@model_bp.get("/api/models/<int:model_id>")
@login_required
def api_detail(model_id: int):
    record = ml_service.get_model(model_id)
    if record is None:
        return api_error("That model was not found.", status=404, code="model_not_found")
    return api_success(ml_service.model_payload(record))


@model_bp.post("/api/models/<int:model_id>/activate")
@login_required
@admin_required
def api_activate(model_id: int):
    record = ml_service.activate_model(model_id, user=current_user)
    if record is None:
        return api_error("That model was not found.", status=404, code="model_not_found")
    return api_success(ml_service.model_payload(record))
