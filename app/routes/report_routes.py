"""Investigation report routes (PAGE 9).

``GET  /reports``                        the reporting page (HTML)
``POST /api/reports/generate``            generate PDF / CSV / JSON / graph artefacts
``GET  /api/reports``                     list generated reports (filter by case)
``GET  /api/reports/stats``               real report counts
``GET  /api/reports/<id>``                one report's metadata
``GET  /api/reports/<id>/preview``        inline preview of what was written
``GET  /api/reports/<id>/download``       authenticated download of the file

Routes only validate input, delegate to :mod:`app.services.report_service` and
shape the JSON envelope.  Files are served through the download endpoint only —
they are never exposed as public static assets.
"""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Blueprint, current_app, render_template, request, send_file
from flask_login import current_user, login_required

from app.models.report import STATUS_READY
from app.services import investigation_service
from app.services import report_service as svc
from app.utils.pagination import pagination_meta, parse_pagination
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

report_bp = Blueprint("reports", __name__)

# Business error codes mapped onto HTTP status codes.  Anything unlisted is a
# client error, so it defaults to 400.
_CODE_STATUS = {
    "not_found": 404,
    "forbidden": 403,
    "invalid_format": 400,
    "invalid_request": 400,
    "no_graph": 409,
}


def _error(exc: svc.ReportError):
    """Translate a service error into the standard JSON error envelope."""
    return api_error(str(exc), status=_CODE_STATUS.get(exc.code, 400), code=exc.code)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
@report_bp.get("/reports")
@login_required
def index():
    """The reporting page: pick a case, choose formats, browse artefacts."""
    return render_template(
        "reports.html",
        reports=svc.list_payload(),
        stats=svc.stats(),
        cases=investigation_service.list_payload(),
    )


# ---------------------------------------------------------------------------
# JSON API — generation
# ---------------------------------------------------------------------------
@report_bp.post("/api/reports/generate")
@login_required
def api_generate():
    """Generate one or more artefacts for a stored investigation."""
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return api_error("A JSON object body is required.", status=400, code="invalid_request")

    investigation_id = payload.get("investigation_id", payload.get("investigationId"))
    if investigation_id in (None, ""):
        return api_error(
            "An investigation_id is required.", status=400, code="invalid_request"
        )

    formats = payload.get("formats")
    if formats is None and payload.get("format") is not None:
        formats = payload.get("format")

    try:
        investigation_service.require_access(
            investigation_service.get(investigation_id),
            current_user,
        )
        created = svc.generate(investigation_id, formats, user=current_user)
    except investigation_service.InvestigationError as exc:
        return api_error(
            str(exc),
            status=403 if exc.code == "forbidden" else 404,
            code=exc.code,
        )
    except svc.ReportError as exc:
        return _error(exc)

    ready = [row for row in created if row["status"] == STATUS_READY]
    failed = [row for row in created if row["status"] != STATUS_READY]
    meta = {
        "investigation_id": created[0]["investigation_id"] if created else investigation_id,
        "count": len(created),
        "ready": len(ready),
        "failed": len(failed),
    }
    return api_success(created, status=201, meta=meta)


# ---------------------------------------------------------------------------
# JSON API — collection
# ---------------------------------------------------------------------------
@report_bp.get("/api/reports")
@login_required
def api_list():
    try:
        page, page_size = parse_pagination(
            request.args.get("page"),
            request.args.get("page_size") or request.args.get("limit"),
        )
        rows, total = svc.list_reports_page(
            page=page,
            page_size=page_size,
            investigation_id=request.args.get("investigation_id"),
            status=request.args.get("status"),
            report_format=request.args.get("type") or request.args.get("format"),
            sort=request.args.get("sort", "created_at"),
            direction=request.args.get("direction", "desc"),
            user=current_user,
        )
    except svc.ReportError as exc:
        return _error(exc)
    except (TypeError, ValueError) as exc:
        return api_error(str(exc), status=400, code="invalid_request")

    meta = pagination_meta(page=page, page_size=page_size, total=total)
    meta.update({
        "count": len(rows),
        "stats": svc.stats(),
        "sort": request.args.get("sort", "created_at"),
        "direction": request.args.get("direction", "desc"),
        "filters": {
            "investigation_id": request.args.get("investigation_id"),
            "status": request.args.get("status"),
            "type": request.args.get("type") or request.args.get("format"),
        },
    })
    return api_success(rows, meta=meta)


@report_bp.get("/api/reports/stats")
@login_required
def api_stats():
    return api_success(svc.stats())


# ---------------------------------------------------------------------------
# JSON API — single report
# ---------------------------------------------------------------------------
@report_bp.get("/api/reports/<int:report_id>")
@login_required
def api_detail(report_id: int):
    report = svc.get(report_id)
    if report is None:
        return api_error("That report was not found.", status=404, code="not_found")
    try:
        investigation_service.require_access(report.investigation, current_user)
    except investigation_service.InvestigationError as exc:
        return api_error(str(exc), status=403, code="forbidden")
    return api_success(svc.payload_for(report))


@report_bp.get("/api/reports/<int:report_id>/preview")
@login_required
def api_preview(report_id: int):
    report = svc.get(report_id)
    if report is None:
        return api_error("That report was not found.", status=404, code="not_found")
    try:
        investigation_service.require_access(report.investigation, current_user)
    except investigation_service.InvestigationError as exc:
        return api_error(str(exc), status=403, code="forbidden")
    return api_success(svc.preview(report))


@report_bp.get("/api/reports/<int:report_id>/download")
@login_required
def api_download(report_id: int):
    """Stream the stored artefact as a file attachment."""
    report = svc.get(report_id)
    if report is None:
        return api_error("That report was not found.", status=404, code="not_found")
    try:
        investigation_service.require_access(report.investigation, current_user)
    except investigation_service.InvestigationError as exc:
        return api_error(str(exc), status=403, code="forbidden")
    if report.status != STATUS_READY:
        return api_error(
            report.error_message or "This report failed to generate.",
            status=409,
            code="report_failed",
        )

    path = svc.file_path(report)
    if path is None or not Path(path).is_file():
        return api_error(
            "The generated file is no longer available on disk.",
            status=404,
            code="file_missing",
        )

    download_name = f"investigation_{report.investigation_id}_{report.format}{Path(report.filename).suffix}"
    response = send_file(
        path,
        as_attachment=True,
        download_name=download_name,
        mimetype=(report.mime_type or "application/octet-stream").split(";")[0].strip(),
        max_age=0,
    )
    if report.mime_type:
        response.headers["Content-Type"] = report.mime_type
    response.headers["Cache-Control"] = "no-store"
    current_app.logger.info(
        "Report %s (%s) downloaded by user %s", report.id, report.format, getattr(current_user, "id", None)
    )
    return response
