"""Tests for the report generation service, its JSON API and its download endpoint.

The tests build real, stored evidence (transactions, an investigation, a saved
trace) exactly the way the other suites do, then assert on the *artefacts* that
were actually written to disk — not merely on HTTP status codes.
"""

from __future__ import annotations

import csv
import json
import os
from types import SimpleNamespace

import pytest

from app.extensions import db
from app.models import (
    AuditLog,
    Investigation,
    Report,
    Transaction,
    TransactionInput,
)
from app.models.audit_log import (
    ACTION_REPORT_GENERATE,
    ACTION_REPORT_GENERATE_FAILED,
)
from app.models.fraud_detection import FraudPrediction
from app.services import graph_service, report_service, trace_service
from app.analytics.graph_render import render_svg


@pytest.fixture(autouse=True)
def _clear_stores():
    graph_service.clear_store()
    trace_service.clear_store()
    yield
    graph_service.clear_store()
    trace_service.clear_store()


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------
def add_tx(txid, *, label="unknown", source="elliptic", risk_category=None, time_step=None,
           input_count=None, output_count=None):
    row = Transaction(
        txid=txid,
        source=source,
        label=label,
        label_source="dataset",
        risk_category=risk_category,
        time_step=time_step,
        input_count=input_count,
        output_count=output_count,
    )
    db.session.add(row)
    db.session.commit()
    return row


def add_dataset_edge(source_txid, target_txid):
    source = db.session.execute(
        db.select(Transaction).where(Transaction.txid == source_txid)
    ).scalar_one()
    target = db.session.execute(
        db.select(Transaction).where(Transaction.txid == target_txid)
    ).scalar_one()
    db.session.add(
        TransactionInput(
            transaction_id=target.id,
            index=0,
            prev_txid=source_txid,
            prev_transaction_id=source.id,
            relationship="dataset_edge",
            source="elliptic",
        )
    )
    db.session.commit()


def add_prediction(txid, *, probability=0.87, risk_score=81.0, risk_category="high"):
    row = FraudPrediction(
        target_type="transaction",
        txid=txid,
        model_name="fraud-classifier",
        model_version="random_forest-v1",
        predicted_class="illicit",
        probability=probability,
        risk_score=risk_score,
        risk_category=risk_category,
        prediction_source="model",
        contributing_features=[{"feature": "f1", "value": 0.4, "contribution": 0.3, "direction": "increase"}],
        feature_snapshot={"risk_breakdown": {"model_score": probability * 100, "rule_score": 20.0,
                                             "contribution_method": "tree_importance",
                                             "rules": [{"rule": "high_fan_out", "detail": "fan-out >= 5", "weight": 20}],
                                             "weights": {"model": 0.7, "rules": 0.3}},
                          "features": {"f1": 0.4}},
    )
    db.session.add(row)
    db.session.commit()
    return row


def new_case_id(auth_client, **fields):
    payload = {"title": "Case A"}
    payload.update(fields)
    response = auth_client.post("/api/investigations", json=payload)
    assert response.status_code == 201, response.get_json()
    return response.get_json()["data"]["id"]


def case_with_trace(auth_client):
    """A case seeded on 'A' with a saved two-node trace snapshot."""
    add_tx("A", risk_category="high")
    add_tx("B", label="illicit")
    add_dataset_edge("A", "B")
    trace_id = auth_client.post(
        "/api/trace/run",
        json={"graph_type": "transaction", "seed": "A", "direction": "forward", "max_depth": 2},
    ).get_json()["data"]["trace_id"]
    investigation_id = new_case_id(auth_client, title="Traced case", start_txid="A")
    saved = auth_client.post(
        f"/api/investigations/{investigation_id}/trace", json={"trace_id": trace_id}
    )
    assert saved.status_code == 201
    return investigation_id


def generate(auth_client, investigation_id, formats=None):
    body = {"investigation_id": investigation_id}
    if formats is not None:
        body["formats"] = formats
    return auth_client.post("/api/reports/generate", json=body)


def on_disk_path(app, report):
    with app.app_context():
        path = report_service.file_path(report)
        return str(path) if path else None


# ---------------------------------------------------------------------------
# Page & authentication
# ---------------------------------------------------------------------------
def test_page_requires_login(client):
    response = client.get("/reports", follow_redirects=False)
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_page_renders(auth_client):
    response = auth_client.get("/reports")
    assert response.status_code == 200
    assert b"Generated reports" in response.data
    assert b"Generate a report" in response.data


def test_api_requires_authentication(client):
    response = client.get("/api/reports")
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "not_authenticated"


@pytest.mark.parametrize(
    "query",
    [
        "page=0",
        "page_size=101",
        "sort=unknown",
        "direction=sideways",
        "status=unknown",
        "type=txt",
    ],
)
def test_report_api_rejects_invalid_pagination_parameters(auth_client, query):
    response = auth_client.get("/api/reports?" + query)
    assert response.status_code == 400


def test_generate_requires_authentication(client):
    response = client.post("/api/reports/generate", json={"investigation_id": 1})
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def test_generate_all_formats_writes_real_files(auth_client, app):
    investigation_id = case_with_trace(auth_client)
    response = generate(auth_client, investigation_id)
    assert response.status_code == 201, response.get_json()

    body = response.get_json()
    assert body["meta"]["count"] == 4
    assert body["meta"]["ready"] == 4
    assert body["meta"]["failed"] == 0

    kinds = {row["format"] for row in body["data"]}
    assert kinds == {"pdf", "csv", "json", "graph"}

    for row in body["data"]:
        assert row["status"] == "ready", row
        assert row["size_bytes"] > 0
        assert row["available"] is True
        path = on_disk_path(app, db.session.get(Report, row["id"]))
        assert path is not None
        assert os.path.isfile(path)
        assert os.path.getsize(path) > 0

    # The generated_by column must attribute the acting user, not be null.
    stored = db.session.get(Report, body["data"][0]["id"])
    assert stored.generated_by is not None


def test_generate_single_format(auth_client):
    investigation_id = case_with_trace(auth_client)
    response = generate(auth_client, investigation_id, formats=["json"])
    assert response.status_code == 201
    rows = response.get_json()["data"]
    assert len(rows) == 1
    assert rows[0]["format"] == "json"


def test_generate_rejects_unknown_format(auth_client):
    investigation_id = case_with_trace(auth_client)
    response = generate(auth_client, investigation_id, formats=["docx"])
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_format"


def test_generate_unknown_case_returns_404(auth_client):
    response = generate(auth_client, 9999, formats=["json"])
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


def test_generate_requires_investigation_id(auth_client):
    response = auth_client.post("/api/reports/generate", json={"formats": ["json"]})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_graph_export_without_trace_is_recorded_as_failed(auth_client, app):
    investigation_id = new_case_id(auth_client, title="No trace case")
    response = generate(auth_client, investigation_id, formats=["graph"])
    assert response.status_code == 201
    body = response.get_json()
    assert body["meta"]["failed"] == 1

    row = body["data"][0]
    assert row["status"] == "failed"
    assert "graph" in row["error_message"].lower()
    assert row["filename"] is None

    stored = db.session.get(Report, row["id"])
    assert stored.status == "failed"
    assert report_service.file_path(stored) is None or not report_service.file_exists(stored)


def test_generate_writes_success_audit(auth_client):
    investigation_id = case_with_trace(auth_client)
    generate(auth_client, investigation_id, formats=["json"])

    entry = db.session.execute(
        db.select(AuditLog).where(
            AuditLog.action == ACTION_REPORT_GENERATE,
            AuditLog.target == f"investigation:{investigation_id}",
        )
    ).scalar_one_or_none()
    assert entry is not None
    assert "format=json" in entry.details


def test_generate_writes_failure_audit(auth_client):
    investigation_id = new_case_id(auth_client, title="No trace case")
    generate(auth_client, investigation_id, formats=["graph"])

    entry = db.session.execute(
        db.select(AuditLog).where(
            AuditLog.action == ACTION_REPORT_GENERATE_FAILED,
            AuditLog.target == f"investigation:{investigation_id}",
        )
    ).scalar_one_or_none()
    assert entry is not None
    assert "format=graph" in entry.details


# ---------------------------------------------------------------------------
# Artefact content
# ---------------------------------------------------------------------------
def test_json_export_matches_the_case(auth_client):
    investigation_id = case_with_trace(auth_client)
    row = generate(auth_client, investigation_id, formats=["json"]).get_json()["data"][0]

    download = auth_client.get(row["download_url"])
    assert download.status_code == 200
    data = json.loads(download.data.decode("utf-8"))

    assert "Cryptocurrency Fraud Chain Tracing" in data["project_title"]
    assert data["investigation"]["id"] == investigation_id
    assert data["investigation"]["title"] == "Traced case"
    assert "investigative indicators" in data["disclaimer"]
    assert data["graph"]["nodes"]


def test_csv_export_contains_the_required_sections(auth_client):
    investigation_id = case_with_trace(auth_client)
    row = generate(auth_client, investigation_id, formats=["csv"]).get_json()["data"][0]

    download = auth_client.get(row["download_url"])
    assert download.status_code == 200
    text = download.data.decode("utf-8")

    assert text.startswith("section,key,value")
    for section in ("investigation", "transaction", "trace", "path_table", "note", "history"):
        assert f"\n{section}," in text or f"{section}," in text
    assert "Traced case" in text


def test_csv_export_neutralizes_formula_content_without_changing_case_data(
    auth_client,
):
    formula_title = "=1+1"
    investigation_id = new_case_id(
        auth_client, title=formula_title, description="Ordinary description"
    )
    row = generate(auth_client, investigation_id, formats=["csv"]).get_json()["data"][0]
    response = auth_client.get(row["download_url"])
    exported_rows = list(csv.reader(response.data.decode("utf-8").splitlines()))

    title_row = next(
        item
        for item in exported_rows
        if item[0] == "investigation" and item[1] == "title"
    )
    description_row = next(
        item
        for item in exported_rows
        if item[0] == "investigation" and item[1] == "description"
    )
    assert title_row[2] == "'=1+1"
    assert description_row[2] == "Ordinary description"
    assert db.session.get(Investigation, investigation_id).title == formula_title


def test_graph_export_is_a_real_svg(auth_client):
    investigation_id = case_with_trace(auth_client)
    row = generate(auth_client, investigation_id, formats=["graph"]).get_json()["data"][0]

    download = auth_client.get(row["download_url"])
    assert download.status_code == 200
    svg = download.data.decode("utf-8")
    assert svg.lstrip().startswith("<svg")
    assert "<circle" in svg


def test_pdf_export_is_a_valid_pdf(auth_client):
    investigation_id = case_with_trace(auth_client)
    row = generate(auth_client, investigation_id, formats=["pdf"]).get_json()["data"][0]

    download = auth_client.get(row["download_url"])
    assert download.status_code == 200
    assert download.data[:4] == b"%PDF"
    assert download.headers["Content-Type"] == "application/pdf"
    assert "attachment" in download.headers["Content-Disposition"]


def test_report_includes_stored_prediction(auth_client):
    add_tx("risky")
    add_prediction("risky")
    investigation_id = new_case_id(auth_client, title="Predicted", start_txid="risky")
    row = generate(auth_client, investigation_id, formats=["json"]).get_json()["data"][0]

    data = json.loads(auth_client.get(row["download_url"]).data.decode("utf-8"))
    assert data["prediction"]["predicted_class"] == "illicit"
    assert data["prediction"]["probability"] == pytest.approx(0.87)
    assert data["prediction"]["model_score"] == pytest.approx(87.0)
    assert data["prediction"]["risk_rules"]


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def test_download_failed_report_returns_409(auth_client):
    investigation_id = new_case_id(auth_client, title="No trace case")
    row = generate(auth_client, investigation_id, formats=["graph"]).get_json()["data"][0]
    response = auth_client.get(f"/api/reports/{row['id']}/download")
    assert response.status_code == 409
    assert response.get_json()["error"]["code"] == "report_failed"


def test_download_unknown_report_returns_404(auth_client):
    response = auth_client.get("/api/reports/4242/download")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


def test_graph_and_trace_exports_are_restricted_to_investigation_access(
    auth_client, second_auth_client
):
    investigation_id = case_with_trace(auth_client)
    generated = generate(
        auth_client, investigation_id, formats=["graph", "csv"]
    ).get_json()["data"]

    assert {item["format"] for item in generated} == {"graph", "csv"}
    for report in generated:
        download = second_auth_client.get(report["download_url"])
        preview = second_auth_client.get(
            f"/api/reports/{report['id']}/preview"
        )
        assert download.status_code == 403
        assert preview.status_code == 403


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------
def test_preview_json_kind(auth_client):
    investigation_id = case_with_trace(auth_client)
    row = generate(auth_client, investigation_id, formats=["json"]).get_json()["data"][0]
    body = auth_client.get(f"/api/reports/{row['id']}/preview").get_json()["data"]
    assert body["kind"] == "json"
    assert body["data"]["investigation"]["id"] == investigation_id


def test_preview_csv_and_svg_kinds(auth_client):
    investigation_id = case_with_trace(auth_client)
    rows = generate(auth_client, investigation_id, formats=["csv", "graph"]).get_json()["data"]
    by_format = {row["format"]: row for row in rows}

    csv_preview = auth_client.get(f"/api/reports/{by_format['csv']['id']}/preview").get_json()["data"]
    assert csv_preview["kind"] == "csv"
    assert csv_preview["text"].startswith("section,key,value")

    svg_preview = auth_client.get(f"/api/reports/{by_format['graph']['id']}/preview").get_json()["data"]
    assert svg_preview["kind"] == "svg"
    assert "<svg" in svg_preview["svg"]


def test_preview_pdf_is_binary_kind(auth_client):
    investigation_id = case_with_trace(auth_client)
    row = generate(auth_client, investigation_id, formats=["pdf"]).get_json()["data"][0]
    body = auth_client.get(f"/api/reports/{row['id']}/preview").get_json()["data"]
    assert body["kind"] == "binary"


def test_report_path_rejects_parent_directory_traversal(app):
    with app.app_context():
        report = SimpleNamespace(filename="../outside.txt")
        assert report_service.file_path(report) is None


def test_graph_svg_escapes_untrusted_node_text():
    svg = render_svg(
        {"nodes": [{"id": "seed", "label": "<script>alert(1)</script>", "hop": 0}]},
        title="<img src=x onerror=alert(1)>",
    )
    assert "<script>" not in svg
    assert "<img src=x" not in svg
    assert "&lt;script&gt;" in svg


def test_preview_failed_report_is_unavailable(auth_client):
    investigation_id = new_case_id(auth_client, title="No trace case")
    row = generate(auth_client, investigation_id, formats=["graph"]).get_json()["data"][0]
    body = auth_client.get(f"/api/reports/{row['id']}/preview").get_json()["data"]
    assert body["kind"] == "unavailable"


# ---------------------------------------------------------------------------
# Listing & stats
# ---------------------------------------------------------------------------
def test_list_returns_rows_with_stats(auth_client):
    investigation_id = case_with_trace(auth_client)
    generate(auth_client, investigation_id, formats=["json", "csv"])

    response = auth_client.get("/api/reports")
    assert response.status_code == 200
    body = response.get_json()
    assert body["meta"]["count"] == 2
    assert body["meta"]["stats"]["total"] == 2
    assert body["meta"]["stats"]["by_format"]["json"] == 1


def test_list_filters_by_investigation_id(auth_client):
    first = case_with_trace(auth_client)
    second = new_case_id(auth_client, title="Other case")
    generate(auth_client, first, formats=["json"])
    generate(auth_client, second, formats=["json"])

    response = auth_client.get(f"/api/reports?investigation_id={second}")
    items = response.get_json()["data"]
    assert len(items) == 1
    assert items[0]["investigation_id"] == second


def test_report_api_supports_pagination_status_and_type_filters(auth_client):
    investigation_id = case_with_trace(auth_client)
    generate(auth_client, investigation_id, formats=["json", "csv"])

    response = auth_client.get(
        "/api/reports?page=1&page_size=1&status=ready&type=json"
        "&sort=created_at&direction=desc"
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["meta"]["page"] == 1
    assert body["meta"]["page_size"] == 1
    assert body["meta"]["total"] == 1
    assert body["meta"]["total_pages"] == 1


def test_detail_returns_payload_with_download_url(auth_client):
    investigation_id = case_with_trace(auth_client)
    row = generate(auth_client, investigation_id, formats=["json"]).get_json()["data"][0]

    body = auth_client.get(f"/api/reports/{row['id']}").get_json()["data"]
    assert body["download_url"] == f"/api/reports/{row['id']}/download"
    assert body["available"] is True
    assert body["investigation_title"] == "Traced case"
    assert body["author"] == "Test Investigator"


def test_detail_unknown_report_returns_404(auth_client):
    response = auth_client.get("/api/reports/31337")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


def test_stats_endpoint_reports_real_counts(auth_client):
    investigation_id = case_with_trace(auth_client)
    generate(auth_client, investigation_id, formats=["pdf", "json"])

    stats = auth_client.get("/api/reports/stats").get_json()["data"]
    assert stats["total"] == 2
    assert stats["by_format"]["pdf"] == 1
    assert stats["by_format"]["json"] == 1
    assert stats["failed"] == 0
