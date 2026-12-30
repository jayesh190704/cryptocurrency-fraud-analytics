"""Graph analytics routes.

``GET  /graph``                             the interactive visualization page (HTML)
``POST /api/graph/build``                   build a graph from filter / seed params
``GET  /api/graph/<graph_id>``              re-fetch a previously built graph
``GET  /api/graph/<graph_id>/metrics``      metrics for a built graph
``POST /api/graph/<graph_id>/shortest-path`` hop-shortest path between two nodes

Routes only validate input, delegate to :mod:`app.services.graph_service` and shape
the JSON envelope.  All graph work happens in the service / analytics layers.
"""

from __future__ import annotations

import logging

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.analytics.graph_builder import GraphBuildError
from app.services import dataset_service, graph_service
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

graph_bp = Blueprint("graph", __name__)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
@graph_bp.get("/graph")
@login_required
def visualization_page():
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
        "graph_visualization.html",
        datasets=datasets,
        stats=graph_service.get_graph_stats(),
    )


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@graph_bp.post("/api/graph/build")
@login_required
def api_build():
    payload = request.get_json(silent=True) or {}
    try:
        result = graph_service.build(payload, owner_id=current_user.id)
    except GraphBuildError as exc:
        return api_error(str(exc), status=400, code="graph_build_failed")
    except ValueError as exc:
        return api_error(str(exc), status=400, code="invalid_request")
    return api_success(result, status=201)


@graph_bp.get("/api/graph/<graph_id>")
@login_required
def api_get(graph_id: str):
    entry = graph_service.get_entry(graph_id, owner_id=current_user.id)
    if entry is None:
        return api_error(
            "That graph is not available (it may have expired). Rebuild it.",
            status=404,
            code="graph_not_found",
        )
    return api_success(graph_service.serialise(entry))


@graph_bp.get("/api/graph/<graph_id>/metrics")
@login_required
def api_metrics(graph_id: str):
    metrics = graph_service.get_metrics(graph_id, owner_id=current_user.id)
    if metrics is None:
        return api_error(
            "That graph is not available (it may have expired). Rebuild it.",
            status=404,
            code="graph_not_found",
        )
    return api_success(metrics)


@graph_bp.post("/api/graph/<graph_id>/shortest-path")
@login_required
def api_shortest_path(graph_id: str):
    body = request.get_json(silent=True) or {}
    source = (body.get("source") or "").strip()
    target = (body.get("target") or "").strip()
    if not source or not target:
        return api_error(
            "Both 'source' and 'target' node ids are required.",
            status=400,
            code="invalid_request",
        )
    entry = graph_service.get_entry(graph_id, owner_id=current_user.id)
    if entry is None:
        return api_error(
            "That graph is not available (it may have expired). Rebuild it.",
            status=404,
            code="graph_not_found",
        )
    path = graph_service.find_shortest_path(entry, source, target)
    if path is None:
        return api_error(
            "No path exists between those nodes in this graph.",
            status=404,
            code="no_path",
        )
    return api_success(path)
