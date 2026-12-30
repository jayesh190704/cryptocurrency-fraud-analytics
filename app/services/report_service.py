"""Report generation service.

Turns a stored investigation into downloadable artefacts — PDF, CSV, JSON and a
graph image — and records each one as a :class:`~app.models.report.Report` row.

* Every figure in a report comes from :mod:`app.services.investigation_service`,
  which in turn reads stored rows and the model registry.  Nothing is invented.
* A format that cannot be produced (for example a graph image for a case with no
  saved trace) is recorded as a ``failed`` report with a readable reason rather
  than being dropped or faked.
* Files are written under ``REPORTS_DIR`` (outside ``static/``) and are only
  served through the authenticated download endpoint.

The dependency-free SVG/layout work lives in
:mod:`app.analytics.graph_render`; ReportLab is used for the PDF.
"""

from __future__ import annotations

import csv
import json
import logging
import secrets
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from flask import current_app
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import joinedload
from sqlalchemy import asc, desc, func, or_, select

from app.analytics import graph_render
from app.extensions import db
from app.models.audit_log import (
    ACTION_REPORT_GENERATE,
    ACTION_REPORT_GENERATE_FAILED,
    STATUS_FAILURE,
    STATUS_SUCCESS,
)
from app.models import Investigation
from app.models.base import utcnow
from app.models.report import (
    FORMAT_CSV,
    FORMAT_EXTENSIONS,
    FORMAT_GRAPH,
    FORMAT_JSON,
    FORMAT_LABELS,
    FORMAT_MIME_TYPES,
    FORMAT_ORDER,
    FORMAT_PDF,
    STATUS_FAILED,
    STATUS_READY,
    VALID_FORMATS,
    Report,
)
from app.services import investigation_service, ml_service

logger = logging.getLogger(__name__)

PROJECT_TITLE = (
    "Cloud-Based Cryptocurrency Fraud Chain Tracing and Visualization Using Graph Analytics"
)

DISCLAIMER = (
    "Model outputs and graph-based inferences in this report are investigative indicators, "
    "not proof of criminal conduct. No address is attributed to any person or organisation, "
    "and a published dataset label or risk band describes the record, not its owner."
)

LIST_LIMIT = 200
PREVIEW_CHAR_LIMIT = 200_000

# Ink colours for the print-friendly PDF (the on-screen theme is dark).
_INK = "#1f2937"
_MUTED = "#64748b"
_HEAD_BG = "#eef2fb"
_GRID = "#d7dbe7"


class ReportError(Exception):
    """Raised when a report cannot be produced.

    ``code`` is a stable token that the route layer maps onto an HTTP status.
    """

    def __init__(self, message: str, code: str = "report_error"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def _reports_root() -> Path:
    root = Path(current_app.config["REPORTS_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    return root


def file_path(report: Report) -> Path | None:
    """Resolve a report artefact strictly within the private reports directory."""
    if not report.filename:
        return None
    try:
        root = _reports_root().resolve()
        path = (root / report.filename).resolve()
        relative = path.relative_to(root)
    except (OSError, ValueError):
        return None
    if len(relative.parts) != 1:
        return None
    return path


def file_exists(report: Report) -> bool:
    path = file_path(report)
    return bool(path and path.is_file())


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------
def get(report_id) -> Report | None:
    try:
        return db.session.get(Report, int(report_id))
    except (TypeError, ValueError):
        return None


def list_reports(*, investigation_id=None, limit: int = LIST_LIMIT) -> list[Report]:
    # Eager-load the relationships the list payload reads so rendering a page of
    # reports does not fire one extra query per row.
    stmt = (
        db.select(Report)
        .options(joinedload(Report.investigation), joinedload(Report.author))
        .order_by(Report.created_at.desc(), Report.id.desc())
    )
    if investigation_id is not None:
        stmt = stmt.where(Report.investigation_id == int(investigation_id))
    stmt = stmt.limit(max(1, min(int(limit), 500)))
    return list(db.session.execute(stmt).scalars().all())


VALID_REPORT_SORTS = {
    "created_at": Report.created_at,
    "format": Report.format,
    "status": Report.status,
    "title": Report.title,
}


def list_reports_page(
    *,
    page: int,
    page_size: int,
    investigation_id=None,
    status: str | None = None,
    report_format: str | None = None,
    sort: str = "created_at",
    direction: str = "desc",
    user=None,
) -> tuple[list[dict], int]:
    """Page report records with investigation ownership preserved."""
    stmt = (
        db.select(Report)
        .join(Investigation, Investigation.id == Report.investigation_id)
        .options(joinedload(Report.investigation), joinedload(Report.author))
    )
    count_stmt = (
        select(func.count(Report.id))
        .select_from(Report)
        .join(Investigation, Investigation.id == Report.investigation_id)
    )

    if user is not None and not getattr(user, "is_admin", False):
        ownership = or_(
            Investigation.created_by == getattr(user, "id", None),
            Investigation.assigned_to == getattr(user, "id", None),
        )
        stmt = stmt.where(ownership)
        count_stmt = count_stmt.where(ownership)

    if investigation_id is not None:
        try:
            investigation_id = int(investigation_id)
        except (TypeError, ValueError):
            raise ReportError("investigation_id must be a number.", "invalid_request")
        if investigation_id < 1:
            raise ReportError("investigation_id must be positive.", "invalid_request")
        stmt = stmt.where(Report.investigation_id == investigation_id)
        count_stmt = count_stmt.where(Report.investigation_id == investigation_id)

    if status:
        status = str(status).strip().lower()
        if status not in {STATUS_READY, STATUS_FAILED}:
            raise ReportError("status must be one of: ready, failed.", "invalid_request")
        stmt = stmt.where(Report.status == status)
        count_stmt = count_stmt.where(Report.status == status)

    if report_format:
        report_format = str(report_format).strip().lower()
        if report_format not in VALID_FORMATS:
            raise ReportError(
                "type must be one of: pdf, csv, json, graph.",
                "invalid_request",
            )
        stmt = stmt.where(Report.format == report_format)
        count_stmt = count_stmt.where(Report.format == report_format)

    sort_name = str(sort).strip().lower()
    if sort_name not in VALID_REPORT_SORTS:
        raise ReportError(
            "sort must be one of: created_at, format, status, title.",
            "invalid_request",
        )
    direction_name = str(direction).strip().lower()
    if direction_name not in {"asc", "desc"}:
        raise ReportError("direction must be one of: asc, desc.", "invalid_request")

    total = int(db.session.execute(count_stmt).scalar_one())
    direction_key = desc if direction_name == "desc" else asc
    stmt = stmt.order_by(
        direction_key(VALID_REPORT_SORTS[sort_name]),
        desc(Report.id),
    )
    stmt = stmt.offset((page - 1) * page_size).limit(page_size)
    rows = list(db.session.execute(stmt).scalars().all())
    return [payload_for(row) for row in rows], total


def payload_for(report: Report) -> dict:
    """Report row plus the derived fields the UI needs."""
    data = report.serialize()
    investigation = report.investigation
    author = report.author
    data.update(
        {
            "investigation_title": investigation.title if investigation else None,
            "investigation_status": investigation.status if investigation else None,
            "author": author.display_name if author else None,
            "download_url": f"/api/reports/{report.id}/download",
            "available": file_exists(report),
            "size_label": _size_label(report.size_bytes),
        }
    )
    return data


def _size_label(size) -> str:
    if size is None:
        return "—"
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def list_payload(*, investigation_id=None, limit: int = LIST_LIMIT) -> list[dict]:
    return [payload_for(row) for row in list_reports(investigation_id=investigation_id, limit=limit)]


def stats() -> dict:
    """Real report counts for the page header.

    Counts all report rows once, grouped by format and status.
    """
    stmt = (
        db.select(
            Report.format,
            Report.status,
            func.count(Report.id),
        )
        .group_by(Report.format, Report.status)
    )
    rows = db.session.execute(stmt).all()
    by_format = {fmt: 0 for fmt in FORMAT_ORDER}
    failed = 0
    total = 0
    for fmt, status, count in rows:
        count = int(count)
        total += count
        if fmt in by_format:
            by_format[fmt] += count
        if status == STATUS_FAILED:
            failed += count
    last = db.session.execute(
        db.select(Report.created_at)
        .order_by(Report.created_at.desc(), Report.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    return {
        "total": total,
        "by_format": by_format,
        "failed": failed,
        "last_generated_at": last.isoformat() if last else None,
    }


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def build_report_data(investigation_id) -> dict:
    """Assemble the full, serialisable content of a report.

    Reads through :mod:`app.services.investigation_service` so the report and the
    on-screen workspace can never disagree about the evidence.
    """
    record = investigation_service.get(investigation_id)
    if record is None:
        raise ReportError("That investigation was not found.", "not_found")

    detail = investigation_service.detail_payload(record)
    inv = detail["investigation"]
    snapshot = detail["graph_snapshot"]
    prediction = detail["prediction"]

    return {
        "project_title": PROJECT_TITLE,
        "report_generated_at": utcnow().isoformat(),
        "disclaimer": DISCLAIMER,
        "investigation": {
            "id": inv["id"],
            "title": inv["title"],
            "description": inv.get("description"),
            "status": inv["status"],
            "risk_level": inv["risk_level"],
            "risk_score": inv.get("risk_score"),
            "start_txid": inv.get("start_txid"),
            "start_address": inv.get("start_address"),
            "investigator": (inv.get("investigator") or {}).get("name"),
            "assignee": (inv.get("assignee") or {}).get("name"),
            "created_at": inv.get("created_at"),
            "updated_at": inv.get("updated_at"),
            "closed_at": inv.get("closed_at"),
        },
        "transaction": _transaction_section(detail["seed_transaction"]),
        "addresses": detail["connected_addresses"],
        "related_transactions": detail["related_transactions"],
        "prediction": _prediction_section(prediction),
        "risk_factors": detail["risk_factors"],
        "model": _model_section(),
        "trace": _trace_section(snapshot),
        "path_table": (snapshot or {}).get("path_table") or [],
        "graph": _graph_section(snapshot),
        "notes": inv.get("notes") or [],
        "history": detail["history"],
    }


def _transaction_section(seed: dict | None) -> dict | None:
    if not seed:
        return None
    return {
        "txid": seed.get("txid"),
        "source": seed.get("source"),
        "data_source": seed.get("data_source"),
        "dataset": (seed.get("dataset") or {}).get("name") if seed.get("dataset") else None,
        "time_step": seed.get("time_step"),
        "timestamp": seed.get("timestamp"),
        "label": seed.get("label"),
        "label_source": seed.get("label_source"),
        "risk_category": seed.get("risk_category"),
        "risk_score": seed.get("risk_score"),
        "input_count": seed.get("input_count"),
        "output_count": seed.get("output_count"),
        "total_input_sats": seed.get("total_input_sats"),
        "total_output_sats": seed.get("total_output_sats"),
        "fee_sats": seed.get("fee_sats"),
        "confirmed": seed.get("confirmed"),
        "inputs": [
            {
                "index": item.get("index"),
                "prev_txid": item.get("prev_txid"),
                "address": item.get("address"),
                "value_sats": item.get("value_sats"),
            }
            for item in (seed.get("inputs") or [])
        ],
        "outputs": [
            {
                "index": item.get("index"),
                "address": item.get("address"),
                "value_sats": item.get("value_sats"),
            }
            for item in (seed.get("outputs") or [])
        ],
        "notes": seed.get("notes") or [],
    }


def _prediction_section(prediction: dict | None) -> dict | None:
    if not prediction:
        return None
    return {
        "predicted_class": prediction.get("predicted_class"),
        "probability": prediction.get("probability"),
        "model_score": prediction.get("model_score"),
        "rule_score": prediction.get("rule_score"),
        "risk_score": prediction.get("risk_score"),
        "risk_category": prediction.get("risk_category"),
        "model_name": prediction.get("model_name"),
        "model_version": prediction.get("model_version"),
        "prediction_source": prediction.get("prediction_source"),
        "contribution_method": prediction.get("contribution_method"),
        "created_at": prediction.get("created_at"),
        "contributing_features": prediction.get("contributing_features") or [],
        "risk_rules": prediction.get("risk_rules") or [],
        "risk_weights": prediction.get("risk_weights") or {},
    }


def _model_section() -> dict | None:
    """Metadata of the active model, if one has been trained."""
    payload = ml_service.active_model_payload()
    if not payload:
        return None
    return {
        "name": payload.get("name"),
        "version": payload.get("version"),
        "algorithm": payload.get("display_name") or payload.get("algorithm"),
        "trained_at": payload.get("trained_at"),
        "training_rows": payload.get("training_rows"),
        "test_rows": payload.get("test_rows"),
        "feature_count": payload.get("feature_count"),
        "is_active": payload.get("is_active"),
        "metrics": payload.get("metrics") or {},
    }


def _trace_section(snapshot: dict | None) -> dict | None:
    if not snapshot:
        return None
    summary = snapshot.get("summary") or {}
    trace = snapshot.get("trace") or {}
    params = snapshot.get("params") or {}
    return {
        "trace_id": snapshot.get("trace_id"),
        "graph_type": snapshot.get("graph_type"),
        "seed": snapshot.get("seed"),
        "direction": params.get("direction"),
        "max_depth": params.get("max_depth"),
        "node_count": summary.get("node_count"),
        "edge_count": summary.get("edge_count"),
        "suspicious_nodes": summary.get("suspicious_nodes"),
        "reachable_nodes": trace.get("reachable_nodes"),
        "max_hops": trace.get("max_hops"),
        "saved_at": snapshot.get("created_at"),
    }


def _graph_section(snapshot: dict | None) -> dict | None:
    if not snapshot:
        return None
    return {
        "trace_id": snapshot.get("trace_id"),
        "nodes": snapshot.get("nodes") or [],
        "edges": snapshot.get("edges") or [],
        "paths": snapshot.get("paths") or [],
    }


# ---------------------------------------------------------------------------
# File rendering
# ---------------------------------------------------------------------------
def generate(investigation_id, formats=None, *, user=None) -> list[dict]:
    """Generate the requested formats for a case.  Returns one payload per row."""
    record = investigation_service.get(investigation_id)
    if record is None:
        raise ReportError("That investigation was not found.", "not_found")
    try:
        investigation_service.require_access(record, user)
    except investigation_service.InvestigationError as exc:
        raise ReportError(str(exc), "forbidden") from exc

    wanted = _normalise_formats(formats)
    data = build_report_data(record.id)

    directory = _reports_root() / str(record.id)
    directory.mkdir(parents=True, exist_ok=True)

    created: list[Report] = []
    for fmt in wanted:
        report = _render_one(fmt, data, record, directory, user=user)
        db.session.add(report)
        created.append(report)

    db.session.flush()  # assign ids so the audit target can reference them
    for report in created:
        _audit(report, user=user)
    db.session.commit()

    return [payload_for(report) for report in created]


def _normalise_formats(formats) -> list[str]:
    if formats in (None, ""):
        return list(FORMAT_ORDER)
    if isinstance(formats, str):
        candidates = [formats]
    elif isinstance(formats, (list, tuple, set)):
        candidates = list(formats)
    else:
        raise ReportError("formats must be a list of format names.", "invalid_request")

    chosen: list[str] = []
    for raw in candidates:
        name = str(raw).strip().lower()
        if name not in VALID_FORMATS:
            raise ReportError(
                f"'{raw}' is not a supported format. Choose from: {', '.join(FORMAT_ORDER)}.",
                "invalid_format",
            )
        chosen.append(name)
    if not chosen:
        raise ReportError("At least one format is required.", "invalid_request")
    # De-duplicate while keeping the canonical order.
    return [fmt for fmt in FORMAT_ORDER if fmt in set(chosen)]


def _render_one(fmt: str, data: dict, record, directory: Path, *, user=None) -> Report:
    stem = f"report_{record.id}_{fmt}_{utcnow():%Y%m%d%H%M%S}_{secrets.token_hex(4)}"
    filename = f"{stem}{FORMAT_EXTENSIONS[fmt]}"
    relative = f"{record.id}/{filename}"
    path = directory / filename

    base = {
        "investigation_id": record.id,
        "format": fmt,
        "title": f"{record.title} — {FORMAT_LABELS.get(fmt, fmt)}",
        "mime_type": FORMAT_MIME_TYPES.get(fmt),
        "generated_by": getattr(user, "id", None),
    }

    try:
        if fmt == FORMAT_PDF:
            _write_pdf(data, path)
        elif fmt == FORMAT_CSV:
            _write_csv(data, path)
        elif fmt == FORMAT_JSON:
            _write_json(data, path)
        elif fmt == FORMAT_GRAPH:
            _write_graph(data, path)
        else:  # pragma: no cover - guarded by _normalise_formats
            raise ReportError(f"Unsupported format '{fmt}'.", "invalid_format")
    except ReportError as exc:
        return Report(**base, status=STATUS_FAILED, error_message=str(exc), summary=_summary(data))
    except Exception as exc:  # noqa: BLE001 - surfaced, never swallowed
        logger.exception("Report rendering failed (format=%s)", fmt)
        return Report(
            **base,
            status=STATUS_FAILED,
            error_message=f"Rendering failed: {exc.__class__.__name__}: {exc}",
            summary=_summary(data),
        )

    size = path.stat().st_size if path.exists() else 0
    return Report(
        **base,
        status=STATUS_READY,
        filename=relative,
        size_bytes=size,
        summary=_summary(data),
    )


def _summary(data: dict) -> dict:
    """Small snapshot stored on the row for list display."""
    inv = data["investigation"]
    trace = data.get("trace") or {}
    return {
        "investigation_id": inv["id"],
        "title": inv["title"],
        "status": inv["status"],
        "risk_level": inv["risk_level"],
        "has_trace": bool(data.get("graph")),
        "node_count": trace.get("node_count"),
    }


def _audit(report: Report, *, user) -> None:
    from app.services import auth_service

    action = ACTION_REPORT_GENERATE if report.status == STATUS_READY else ACTION_REPORT_GENERATE_FAILED
    status = STATUS_SUCCESS if report.status == STATUS_READY else STATUS_FAILURE
    details = f"report#{report.id} format={report.format}"
    if report.status == STATUS_READY:
        details += f" size={report.size_bytes}"
    else:
        details += f" error={report.error_message}"
    auth_service.record_audit(
        action,
        status,
        user=user,
        target=f"investigation:{report.investigation_id}",
        details=details,
    )


def _write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _write_graph(data: dict, path: Path) -> None:
    snapshot = {"nodes": (data.get("graph") or {}).get("nodes"), "edges": (data.get("graph") or {}).get("edges")}
    if not snapshot["nodes"]:
        raise ReportError(
            "This investigation has no saved graph, so a graph image cannot be produced. "
            "Run a trace and save it with the case first.",
            "no_graph",
        )
    svg = graph_render.render_svg(
        snapshot,
        title=f"Investigation #{data['investigation']['id']} — graph snapshot",
    )
    path.write_text(svg, encoding="utf-8")


def _write_csv(data: dict, path: Path) -> None:
    rows = _csv_rows(data)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def _csv_rows(data: dict) -> list[list[str]]:
    rows: list[list[str]] = [["section", "key", "value"]]

    def add(section: str, key, value) -> None:
        rows.append(
            [
                _safe_csv_cell(section),
                _safe_csv_cell(key),
                _safe_csv_cell("" if value is None else value),
            ]
        )

    add("report", "project_title", data["project_title"])
    add("report", "generated_at", data["report_generated_at"])
    add("report", "disclaimer", data["disclaimer"])

    inv = data["investigation"]
    for key in (
        "id", "title", "status", "risk_level", "risk_score",
        "start_txid", "start_address", "investigator", "assignee",
        "created_at", "updated_at", "closed_at", "description",
    ):
        add("investigation", key, inv.get(key))

    tx = data.get("transaction")
    if tx:
        for key in (
            "txid", "source", "data_source", "dataset", "time_step", "timestamp",
            "label", "label_source", "risk_category", "risk_score", "input_count",
            "output_count", "total_input_sats", "total_output_sats", "fee_sats", "confirmed",
        ):
            add("transaction", key, tx.get(key))
        for item in tx.get("inputs") or []:
            add("transaction_input", f"index {item.get('index')}",
                f"prev={item.get('prev_txid')} address={item.get('address')} value_sats={item.get('value_sats')}")
        for item in tx.get("outputs") or []:
            add("transaction_output", f"index {item.get('index')}",
                f"address={item.get('address')} value_sats={item.get('value_sats')}")
        for note in tx.get("notes") or []:
            add("transaction_note", "note", note)

    for item in data.get("addresses") or []:
        add("address", item.get("address"),
            f"roles={','.join(item.get('roles') or [])} value_sats={item.get('value_sats')} count={item.get('count')}")

    for item in data.get("related_transactions") or []:
        add("related_transaction", item.get("txid"),
            f"{','.join(item.get('relationships') or [])} direction={item.get('direction')} label={item.get('label')}")

    pred = data.get("prediction")
    if pred:
        for key in (
            "predicted_class", "probability", "model_score", "rule_score", "risk_score",
            "risk_category", "model_name", "model_version", "prediction_source",
            "contribution_method", "created_at",
        ):
            add("prediction", key, pred.get(key))
        for feature in pred.get("contributing_features") or []:
            add("prediction_feature", feature.get("feature"),
                f"value={feature.get('value')} contribution={feature.get('contribution')} direction={feature.get('direction')}")
        for rule in pred.get("risk_rules") or []:
            add("prediction_rule", rule.get("rule", "rule"), f"{rule.get('detail')} weight={rule.get('weight')}")

    for factor in data.get("risk_factors") or []:
        add("risk_factor", factor.get("label"), f"[{factor.get('source')}] {factor.get('detail')}")

    model = data.get("model")
    if model:
        for key in ("name", "version", "algorithm", "trained_at", "training_rows", "test_rows", "feature_count", "is_active"):
            add("model", key, model.get(key))
        for key, value in (model.get("metrics") or {}).items():
            if isinstance(value, (int, float, str)) or value is None:
                add("model_metric", key, value)

    trace = data.get("trace")
    if trace:
        for key in (
            "trace_id", "graph_type", "seed", "direction", "max_depth",
            "node_count", "edge_count", "suspicious_nodes", "reachable_nodes", "max_hops", "saved_at",
        ):
            add("trace", key, trace.get(key))

    for row in data.get("path_table") or []:
        add("path_table", f"hop {row.get('to_hop')}",
            f"{row.get('from_label')} -> {row.get('to_label')} value_sats={row.get('value_sats')} "
            f"edge={'dataset' if row.get('estimated') else 'utxo'} count={row.get('count')}")

    for index, chain in enumerate(data.get("graph", {}).get("paths") if data.get("graph") else [] or [], start=1):
        add("suspicious_chain", f"chain {index}",
            f"{' -> '.join(str(node) for node in chain.get('nodes') or [])} (hops={chain.get('hops')})")

    for note in data.get("notes") or []:
        add("note", note.get("created_at"), f"{note.get('author')}: {note.get('body')}")

    for item in data.get("history") or []:
        actor = (item.get("actor") or {}).get("name")
        add("history", f"{item.get('created_at')} {item.get('action')}", f"{actor} | {item.get('details')}")

    return rows


def _safe_csv_cell(value) -> str:
    """Neutralize spreadsheet formulas in exported text without changing stored data."""
    text = str(value)
    stripped = text.lstrip(" \t\r\n")
    dangerous = ("=", "+", "-", "@", "\t", "\r", "\n")
    if text[:1] in dangerous or (stripped and stripped[:1] in dangerous):
        return "'" + text
    return text


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
class _GraphFlowable(Flowable):
    """Draws a laid-out graph snapshot with plain ReportLab canvas primitives."""

    def __init__(self, drawing: dict, width: float, height: float):
        super().__init__()
        self.drawing = drawing
        self.width = width
        self.height = height

    def draw(self) -> None:
        canvas = self.canv
        source_w = self.drawing["width"] or 1
        source_h = self.drawing["height"] or 1
        scale = min(self.width / source_w, self.height / source_h)

        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#f8fafc"))
        canvas.rect(0, 0, self.width, self.height, stroke=0, fill=1)
        canvas.translate(0, self.height - source_h * scale)
        canvas.scale(scale, scale)

        for edge in self.drawing["edges"]:
            canvas.setStrokeColor(colors.HexColor(edge["color"]))
            canvas.setLineWidth(max(0.4, edge["width"] * 0.6))
            if edge["dashed"]:
                canvas.setDash(4, 3)
            canvas.line(edge["x1"], source_h - edge["y1"], edge["x2"], source_h - edge["y2"])
            canvas.setDash()

        for node in self.drawing["nodes"]:
            y = source_h - node["y"]
            radius = node["radius"]
            canvas.setFillColor(colors.HexColor(node["color"]))
            canvas.setStrokeColor(colors.HexColor(node["border"]))
            if node["suspicious"]:
                canvas.setLineWidth(1.8)
            elif node["seed"]:
                canvas.setLineWidth(1.5)
            else:
                canvas.setLineWidth(0.8)
            canvas.circle(node["x"], y, radius, stroke=1, fill=1)
            canvas.setFillColor(colors.HexColor("#334155"))
            canvas.setFont("Helvetica", 5.5)
            canvas.drawCentredString(node["x"], y - radius - 7, node["label"][:24])
        canvas.restoreState()


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "CTTitle", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=19, leading=23, textColor=colors.HexColor("#0f172a"), spaceAfter=4, alignment=0,
        ),
        "subtitle": ParagraphStyle(
            "CTSubtitle", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13, textColor=colors.HexColor(_MUTED), spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "CTH2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12, leading=15, textColor=colors.HexColor("#0f172a"),
            spaceBefore=12, spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "CTBody", parent=base["BodyText"], fontName="Helvetica",
            fontSize=9, leading=12.5, textColor=colors.HexColor(_INK), spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "CTSmall", parent=base["BodyText"], fontName="Helvetica",
            fontSize=7.8, leading=10.5, textColor=colors.HexColor(_MUTED),
        ),
        "bullet": ParagraphStyle(
            "CTBullet", parent=base["BodyText"], fontName="Helvetica",
            fontSize=9, leading=12.5, textColor=colors.HexColor(_INK),
            leftIndent=10, bulletIndent=2, spaceAfter=3,
        ),
    }


def _p(text, style):
    return Paragraph(xml_escape("" if text is None else str(text)), style)


def _table(rows, *, widths=None, header=True):
    safe = [["" if cell is None else cell for cell in row] for row in rows]
    table = Table(safe, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(_INK)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(_GRID)),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_HEAD_BG)),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    table.setStyle(TableStyle(commands))
    return table


def _kv_table(pairs, styles, label_width=52 * mm):
    rows = [[_p(label, styles["small"]), _p(value, styles["body"])] for label, value in pairs]
    return _table(rows, widths=[label_width, None], header=False)


def _write_pdf(data: dict, path: Path) -> None:
    styles = _styles()
    story = _pdf_story(data, styles)
    doc = BaseDocTemplate(
        str(path),
        pagesize=A4,
        title=f"Investigation #{data['investigation']['id']} report",
        author="ChainTrace",
        subject=PROJECT_TITLE,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=_pdf_footer)])
    doc.build(story)


def _pdf_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(_GRID))
    canvas.setLineWidth(0.4)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(colors.HexColor(_MUTED))
    canvas.drawString(18 * mm, 10.5 * mm, "Investigative indicators only — not proof of criminal conduct.")
    canvas.drawRightString(A4[0] - 18 * mm, 10.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _pdf_story(data: dict, styles: dict) -> list:
    inv = data["investigation"]
    story: list = []

    story.append(_p("Investigation Report", styles["title"]))
    story.append(_p(PROJECT_TITLE, styles["subtitle"]))
    story.append(_p(f"Generated {data['report_generated_at']}", styles["small"]))
    story.append(Spacer(1, 8))

    story.append(_p("Investigation summary", styles["h2"]))
    summary_pairs = [
        ("Investigation ID", f"#{inv['id']}"),
        ("Title", inv["title"]),
        ("Status", str(inv["status"]).replace("_", " ")),
        ("Risk level", inv["risk_level"]),
        ("Risk score", inv.get("risk_score") if inv.get("risk_score") is not None else "Not recorded"),
        ("Investigator", inv.get("investigator") or "—"),
        ("Assignee", inv.get("assignee") or "—"),
        ("Starting transaction", inv.get("start_txid") or "—"),
        ("Starting address", inv.get("start_address") or "—"),
        ("Created", inv.get("created_at") or "—"),
        ("Updated", inv.get("updated_at") or "—"),
        ("Closed", inv.get("closed_at") or "—"),
    ]
    story.append(_kv_table(summary_pairs, styles))
    if inv.get("description"):
        story.append(Spacer(1, 4))
        story.append(_p(inv["description"], styles["body"]))

    # --- transaction ---
    story.append(_p("Transaction details", styles["h2"]))
    tx = data.get("transaction")
    if tx:
        tx_pairs = [
            ("Transaction id", tx.get("txid")),
            ("Source", f"{tx.get('source')} ({tx.get('data_source')})"),
            ("Dataset", tx.get("dataset") or "—"),
            ("Time step", tx.get("time_step") if tx.get("time_step") is not None else "—"),
            ("Timestamp", tx.get("timestamp") or "—"),
            ("Published label", f"{tx.get('label') or 'none'} ({tx.get('label_source') or 'n/a'})"),
            ("Stored risk band", tx.get("risk_category") or "—"),
            ("Inputs / outputs", f"{tx.get('input_count')} / {tx.get('output_count')}"),
            ("Total input (sat)", tx.get("total_input_sats") if tx.get("total_input_sats") is not None else "—"),
            ("Total output (sat)", tx.get("total_output_sats") if tx.get("total_output_sats") is not None else "—"),
            ("Fee (sat)", tx.get("fee_sats") if tx.get("fee_sats") is not None else "—"),
            ("Confirmed", tx.get("confirmed") if tx.get("confirmed") is not None else "—"),
        ]
        story.append(_kv_table(tx_pairs, styles))
        for note in tx.get("notes") or []:
            story.append(Spacer(1, 3))
            story.append(_p(f"• {note}", styles["small"]))
    else:
        story.append(_p("This case has no stored starting transaction.", styles["body"]))

    # --- addresses ---
    story.append(_p("Address information", styles["h2"]))
    addresses = data.get("addresses") or []
    if addresses:
        rows = [["Address", "Role", "Occurrences", "Total value (sat)"]]
        for item in addresses:
            rows.append([
                _p(item.get("address"), styles["small"]),
                _p(", ".join(item.get("roles") or []), styles["small"]),
                _p(item.get("count"), styles["small"]),
                _p(item.get("value_sats") if item.get("value_sats") is not None else "—", styles["small"]),
            ])
        story.append(_table(rows, widths=[None, 28 * mm, 24 * mm, 32 * mm]))
        if data["transaction"] and not (data["transaction"].get("inputs") or data["transaction"].get("outputs")):
            story.append(_p(
                "The dataset release publishes no address-level detail for these records.",
                styles["small"],
            ))
    else:
        story.append(_p("No address detail is published for this record.", styles["body"]))

    # --- detection results ---
    story.append(_p("Fraud detection results", styles["h2"]))
    pred = data.get("prediction")
    if pred:
        rows = [["Quantity", "Value"]]
        rows += [
            ["Predicted class", _p(pred.get("predicted_class"), styles["body"])],
            ["Model probability P(illicit)", _p(pred.get("probability"), styles["body"])],
            ["Model score (probability x 100)", _p(pred.get("model_score"), styles["body"])],
            ["Rule score (transparent facts)", _p(pred.get("rule_score"), styles["body"])],
            ["Final assessment (configurable blend)", _p(pred.get("risk_score"), styles["body"])],
            ["Risk band", _p(pred.get("risk_category"), styles["body"])],
            ["Model", _p(f"{pred.get('model_name')} {pred.get('model_version')}", styles["body"])],
            ["Prediction source", _p(pred.get("prediction_source"), styles["body"])],
            ["Scored at", _p(pred.get("created_at"), styles["body"])],
        ]
        story.append(_table(rows, widths=[62 * mm, None]))
        features = pred.get("contributing_features") or []
        if features:
            story.append(Spacer(1, 5))
            story.append(_p("Top contributing features", styles["body"]))
            feat_rows = [["Feature", "Group", "Value", "Contribution", "Direction"]]
            for feature in features[:12]:
                feat_rows.append([
                    _p(feature.get("feature"), styles["small"]),
                    _p(feature.get("group"), styles["small"]),
                    _p(feature.get("value"), styles["small"]),
                    _p(feature.get("contribution"), styles["small"]),
                    _p(feature.get("direction"), styles["small"]),
                ])
            story.append(_table(feat_rows, widths=[None, 24 * mm, 26 * mm, 26 * mm, 20 * mm]))
    else:
        story.append(_p("No prediction has been stored for this transaction.", styles["body"]))

    # --- risk factors ---
    story.append(_p("Risk factors", styles["h2"]))
    factors = data.get("risk_factors") or []
    if factors:
        for factor in factors:
            detail = factor.get("detail") or ""
            story.append(Paragraph(
                f"<b>{xml_escape(str(factor.get('label')))}</b> [{xml_escape(str(factor.get('source')))}] "
                f"{xml_escape(str(detail))}",
                styles["bullet"],
                bulletText="•",
            ))
    else:
        story.append(_p("No explicit risk factor was recorded.", styles["body"]))

    # --- trace ---
    story.append(_p("Multi-hop trace path", styles["h2"]))
    trace = data.get("trace")
    if trace:
        trace_pairs = [
            ("Trace id", trace.get("trace_id")),
            ("Graph type", trace.get("graph_type")),
            ("Seed", trace.get("seed")),
            ("Direction", trace.get("direction")),
            ("Max depth", trace.get("max_depth")),
            ("Nodes / edges", f"{trace.get('node_count')} / {trace.get('edge_count')}"),
            ("Reachable nodes", trace.get("reachable_nodes")),
            ("Max hops", trace.get("max_hops")),
            ("Flagged nodes", trace.get("suspicious_nodes")),
            ("Saved at", trace.get("saved_at")),
        ]
        story.append(_kv_table(trace_pairs, styles))

        path_table = data.get("path_table") or []
        if path_table:
            story.append(Spacer(1, 5))
            story.append(_p("Transaction path table", styles["body"]))
            rows = [["Hop", "From", "To", "Edge", "Value (sat)"]]
            for row in path_table[:60]:
                rows.append([
                    _p(row.get("to_hop"), styles["small"]),
                    _p(row.get("from_label"), styles["small"]),
                    _p(row.get("to_label"), styles["small"]),
                    _p("dataset" if row.get("estimated") else "utxo spend", styles["small"]),
                    _p(row.get("value_sats") if row.get("value_sats") is not None else "—", styles["small"]),
                ])
            story.append(_table(rows, widths=[16 * mm, None, None, 26 * mm, 28 * mm]))

        chains = (data.get("graph") or {}).get("paths") or []
        if chains:
            story.append(Spacer(1, 5))
            story.append(_p("Flagged chains", styles["body"]))
            for index, chain in enumerate(chains[:20], start=1):
                story.append(_p(
                    f"{index}. " + " \u2192 ".join(str(node) for node in chain.get("nodes") or []) +
                    f"  (hops={chain.get('hops')})",
                    styles["small"],
                ))
    else:
        story.append(_p("No trace result has been saved with this case.", styles["body"]))

    # --- graph image ---
    story.append(_p("Graph visualization", styles["h2"]))
    graph = data.get("graph")
    if graph and graph.get("nodes"):
        drawing = graph_render.layout({"nodes": graph["nodes"], "edges": graph["edges"]})
        story.append(_GraphFlowable(drawing, width=170 * mm, height=105 * mm))
        story.append(Spacer(1, 4))
        story.append(_p(
            "Layout is generated automatically from the stored snapshot and is presentational only. "
            "Yellow-bordered nodes were flagged by the tracing rules; colours reflect published labels.",
            styles["small"],
        ))
    else:
        story.append(_p(
            "No graph snapshot is saved with this case, so no graph is embedded. "
            "Run a trace and save it with the case to include one.",
            styles["body"],
        ))

    # --- model information ---
    story.append(_p("ML model information", styles["h2"]))
    model = data.get("model")
    if model:
        model_pairs = [
            ("Model", f"{model.get('name')} {model.get('version')}"),
            ("Algorithm", model.get("algorithm")),
            ("Trained at", model.get("trained_at")),
            ("Training rows", model.get("training_rows")),
            ("Test rows", model.get("test_rows")),
            ("Feature count", model.get("feature_count")),
        ]
        story.append(_kv_table(model_pairs, styles))
        metrics = {k: v for k, v in (model.get("metrics") or {}).items() if isinstance(v, (int, float, str))}
        if metrics:
            story.append(Spacer(1, 4))
            metric_rows = [["Metric", "Value"]]
            for key, value in metrics.items():
                metric_rows.append([_p(key, styles["small"]), _p(value, styles["small"])])
            story.append(_table(metric_rows, widths=[60 * mm, None], header=True))
        story.append(_p(
            "Metrics are produced by the evaluation run recorded on the Model Evaluation page.",
            styles["small"],
        ))
    else:
        story.append(_p("No model has been trained and activated yet.", styles["body"]))

    # --- notes ---
    story.append(_p("Investigation notes", styles["h2"]))
    notes = data.get("notes") or []
    if notes:
        for note in notes:
            story.append(_p(f"{note.get('created_at')} · {note.get('author') or 'unknown'}", styles["small"]))
            story.append(_p(note.get("body"), styles["body"]))
            story.append(Spacer(1, 3))
    else:
        story.append(_p("No notes have been recorded.", styles["body"]))

    # --- history ---
    story.append(_p("Audit history", styles["h2"]))
    history = data.get("history") or []
    if history:
        rows = [["When", "Action", "Actor", "Details"]]
        for item in history:
            rows.append([
                _p(item.get("created_at"), styles["small"]),
                _p(str(item.get("action")).replace(".", " · "), styles["small"]),
                _p((item.get("actor") or {}).get("name") or "system", styles["small"]),
                _p(item.get("details"), styles["small"]),
            ])
        story.append(_table(rows, widths=[30 * mm, 34 * mm, 28 * mm, None]))
    else:
        story.append(_p("No recorded activity.", styles["body"]))

    story.append(Spacer(1, 10))
    story.append(_p("Disclaimer", styles["h2"]))
    story.append(_p(DISCLAIMER, styles["body"]))
    return story


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------
def preview(report: Report) -> dict:
    """Return an inline preview of what was actually written to disk."""
    if report.status != STATUS_READY:
        return {"kind": "unavailable", "note": report.error_message or "This report failed to generate."}
    path = file_path(report)
    if path is None or not path.is_file():
        return {"kind": "unavailable", "note": "The generated file is no longer available on disk."}

    if report.format == FORMAT_JSON:
        return {"kind": "json", "data": json.loads(path.read_text(encoding="utf-8"))}
    if report.format == FORMAT_CSV:
        return {"kind": "csv", "text": path.read_text(encoding="utf-8")[:PREVIEW_CHAR_LIMIT]}
    if report.format == FORMAT_GRAPH:
        return {"kind": "svg", "svg": path.read_text(encoding="utf-8")[:PREVIEW_CHAR_LIMIT]}
    return {"kind": "binary", "note": "PDF files are downloaded rather than previewed inline."}


__all__ = [
    "DISCLAIMER",
    "PROJECT_TITLE",
    "ReportError",
    "build_report_data",
    "file_exists",
    "file_path",
    "generate",
    "get",
    "list_payload",
    "list_reports",
    "payload_for",
    "preview",
    "stats",
]
