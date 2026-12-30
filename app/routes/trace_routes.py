"""Fraud chain tracing routes.

``GET  /trace``                     the interactive tracing page (HTML)
``POST /api/trace/run``             run a forward / backward / bidirectional trace
``GET  /api/trace/history``         recent traces (process-local)
``GET  /api/trace/<trace_id>``      re-fetch a stored trace

Routes only validate input, delegate to :mod:`app.services.trace_service` and
shape the JSON envelope.  All traversal work happens in the analytics / service
layers.
"""

from __future__ import annotations

import logging

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.analytics.graph_builder import GraphBuildError
from app.services import dataset_service, graph_service, trace_service
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

trace_bp = Blueprint("trace", __name__)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
@trace_bp.get("/trace")
@login_required
def tracing_page():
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
    ]
    return render_template(
        "fraud_chain_tracing.html",
        datasets=datasets,
        history=trace_service.history(owner_id=current_user.id),
        stats=graph_service.get_graph_stats(),
    )


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@trace_bp.post("/api/trace/run")
@login_required
def api_run():
    payload = request.get_json(silent=True) or {}
    try:
        result = trace_service.run(payload, owner_id=current_user.id)
    except GraphBuildError as exc:
        return api_error(str(exc), status=400, code="trace_failed")
    except ValueError as exc:
        return api_error(str(exc), status=400, code="invalid_request")
    return api_success(result, status=201)


@trace_bp.get("/api/trace/history")
@login_required
def api_history():
    return api_success(trace_service.history(owner_id=current_user.id))


@trace_bp.get("/api/trace/<trace_id>")
@login_required
def api_get(trace_id: str):
    payload = trace_service.get_trace(trace_id, owner_id=current_user.id)
    if payload is None:
        return api_error(
            "That trace is not available (it may have expired). Run the trace again.",
            status=404,
            code="trace_not_found",
        )
    return api_success(payload)
