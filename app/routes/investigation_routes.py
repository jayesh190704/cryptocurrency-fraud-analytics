"""Investigation workspace routes.

``GET  /investigations``                          the case list page (HTML)
``GET  /investigations/<id>``                     the PAGE 7 workspace (HTML)
``POST /api/investigations``                      open a case
``GET  /api/investigations``                      paginated / filter cases
``GET  /api/investigations/stats``                real case counts
``GET  /api/investigations/users``                assignable accounts
``GET  /api/investigations/<id>``                 full case detail payload
``PUT  /api/investigations/<id>``                 update status / risk / assignee
``POST /api/investigations/<id>/notes``           append a note
``POST /api/investigations/<id>/transactions``    attach a stored transaction
``POST /api/investigations/<id>/trace``           save a trace result with the case
``GET  /api/investigations/<id>/history``         case history (from the audit trail)

Routes only validate input, delegate to :mod:`app.services.investigation_service`
and shape the JSON envelope.  No persistence or evidence logic lives here.
"""

from __future__ import annotations

import logging

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.services import investigation_service as svc
from app.utils.pagination import pagination_meta, parse_pagination
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

investigation_bp = Blueprint("investigations", __name__)

# Business error codes mapped onto HTTP status codes.  Anything unlisted is a
# client error, so it defaults to 400.
_CODE_STATUS = {
    "not_found": 404,
    "forbidden": 403,
    "transaction_not_found": 404,
    "trace_not_found": 404,
    "already_added": 409,
    "invalid_request": 400,
}


def _error(exc: svc.InvestigationError):
    """Translate a service error into the standard JSON error envelope."""
    return api_error(
        str(exc),
        status=_CODE_STATUS.get(exc.code, 400),
        code=exc.code,
    )


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
@investigation_bp.get("/investigations")
@login_required
def index():
    return render_template(
        "investigations.html",
        cases=svc.list_payload(user=current_user),
        stats=svc.stats(),
        users=svc.selectable_users(),
    )


@investigation_bp.get("/investigations/<int:investigation_id>")
@login_required
def detail_page(investigation_id: int):
    record = svc.get(investigation_id)
    if record is None:
        return (
            render_template(
                "investigation_details.html",
                investigation=None,
                investigation_id=investigation_id,
                users=svc.selectable_users(),
            ),
            404,
        )
    try:
        svc.require_access(record, current_user)
    except svc.InvestigationError as exc:
        return (
            render_template(
                "investigation_details.html",
                investigation=None,
                investigation_id=investigation_id,
                users=svc.selectable_users(),
            ),
            403,
        )
    return render_template(
        "investigation_details.html",
        investigation=svc.payload_for(record),
        investigation_id=investigation_id,
        users=svc.selectable_users(),
    )


# ---------------------------------------------------------------------------
# JSON API — collection
# ---------------------------------------------------------------------------
@investigation_bp.post("/api/investigations")
@login_required
def api_create():
    payload = request.get_json(silent=True) or {}
    try:
        result = svc.create(payload, user=current_user)
    except svc.InvestigationError as exc:
        return _error(exc)
    return api_success(result, status=201)


@investigation_bp.get("/api/investigations")
@login_required
def api_list():
    try:
        page, page_size = parse_pagination(
            request.args.get("page"),
            request.args.get("page_size"),
        )
        rows, total = svc.list_investigation_page(
            page=page,
            page_size=page_size,
            status=request.args.get("status"),
            risk=request.args.get("risk"),
            q=request.args.get("q"),
            sort=request.args.get("sort", "updated_at"),
            direction=request.args.get("direction", "desc"),
            user=current_user,
        )
    except svc.InvestigationError as exc:
        return _error(exc)
    except ValueError as exc:
        return api_error(str(exc), status=400, code="invalid_query")

    meta = pagination_meta(page=page, page_size=page_size, total=total)
    meta.update({
        "count": len(rows),
        "stats": svc.stats(),
        "sort": request.args.get("sort", "updated_at"),
        "direction": request.args.get("direction", "desc"),
        "filters": {
            "status": request.args.get("status"),
            "risk": request.args.get("risk"),
            "q": request.args.get("q"),
        },
    })
    return api_success(rows, meta=meta)


@investigation_bp.get("/api/investigations/stats")
@login_required
def api_stats():
    return api_success(svc.stats())


@investigation_bp.get("/api/investigations/users")
@login_required
def api_users():
    return api_success(svc.selectable_users())


# ---------------------------------------------------------------------------
# JSON API — single case
# ---------------------------------------------------------------------------
@investigation_bp.get("/api/investigations/<int:investigation_id>")
@login_required
def api_detail(investigation_id: int):
    try:
        record = svc.require_access(svc.get(investigation_id), current_user)
    except svc.InvestigationError as exc:
        return _error(exc)
    return api_success(svc.detail_payload(record))


@investigation_bp.put("/api/investigations/<int:investigation_id>")
@login_required
def api_update(investigation_id: int):
    payload = request.get_json(silent=True) or {}
    try:
        svc.require_access(svc.get(investigation_id), current_user)
        result = svc.update(investigation_id, payload, user=current_user)
    except svc.InvestigationError as exc:
        return _error(exc)
    return api_success(result)


@investigation_bp.post("/api/investigations/<int:investigation_id>/notes")
@login_required
def api_add_note(investigation_id: int):
    payload = request.get_json(silent=True) or {}
    try:
        svc.require_access(svc.get(investigation_id), current_user)
        note = svc.add_note(investigation_id, payload, user=current_user)
    except svc.InvestigationError as exc:
        return _error(exc)
    return api_success(note, status=201)


@investigation_bp.post("/api/investigations/<int:investigation_id>/transactions")
@login_required
def api_add_transaction(investigation_id: int):
    payload = request.get_json(silent=True) or {}
    try:
        svc.require_access(svc.get(investigation_id), current_user)
        link = svc.add_transaction(investigation_id, payload, user=current_user)
    except svc.InvestigationError as exc:
        return _error(exc)
    return api_success(link, status=201)


@investigation_bp.post("/api/investigations/<int:investigation_id>/trace")
@login_required
def api_save_trace(investigation_id: int):
    payload = request.get_json(silent=True) or {}
    try:
        svc.require_access(svc.get(investigation_id), current_user)
        result = svc.save_trace(investigation_id, payload, user=current_user)
    except svc.InvestigationError as exc:
        return _error(exc)
    return api_success(result, status=201)


@investigation_bp.get("/api/investigations/<int:investigation_id>/history")
@login_required
def api_history(investigation_id: int):
    try:
        svc.require_access(svc.get(investigation_id), current_user)
    except svc.InvestigationError as exc:
        return _error(exc)
    return api_success(svc.history(investigation_id))
