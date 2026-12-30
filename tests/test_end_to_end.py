"""Phase 9 — final integration.

Two things are asserted here:

1. **All nine pages are connected.**  Every authenticated page must render and
   carry the shared navigation so an investigator can move between every page,
   and every page must be gated behind authentication.
2. **The full investigator workflow works end to end.**  A single test drives the
   real system — import → search → graph → trace → detection → investigation →
   report → download — and checks that the data actually flows from one stage to
   the next (not merely that endpoints answer 200).
"""

from __future__ import annotations

import json

import pytest

from app.extensions import db
from app.ml.features import build_feature_set
from app.models import AuditLog, Report
from app.models.audit_log import ACTION_REPORT_GENERATE
from app.services import dataset_service

# The eight authenticated pages plus the login page (page 1).
APP_PAGES = [
    "/dashboard",
    "/transactions/search",
    "/graph",
    "/trace",
    "/fraud",
    "/investigations",
    "/models",
    "/reports",
]

# Sidebar labels every authenticated page must render (the nine-page workflow).
NAV_LABELS = [
    "Dashboard",
    "Transaction Search",
    "Graph Visualization",
    "Fraud Chain Tracing",
    "Fraud Detection",
    "Investigations",
    "Model Evaluation",
    "Reports",
]


# ---------------------------------------------------------------------------
# Page connectivity
# ---------------------------------------------------------------------------
def test_login_page_is_reachable(client):
    response = client.get("/login")
    assert response.status_code == 200
    assert b"Sign in" in response.data or b"login" in response.data.lower()


@pytest.mark.parametrize("path", APP_PAGES)
def test_every_page_requires_authentication(client, path):
    response = client.get(path, follow_redirects=False)
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


@pytest.mark.parametrize("path", APP_PAGES)
def test_every_page_renders_and_links_the_whole_workflow(auth_client, path):
    response = auth_client.get(path)
    assert response.status_code == 200, path

    body = response.data.decode("utf-8")
    for label in NAV_LABELS:
        assert f"<span>{label}</span>" in body, f"{path} does not link to '{label}'"

    # The shared sidebar renders one anchor per page plus the logout button, and
    # exactly one entry is marked active for the current page.
    assert body.count('class="nav-item') == len(NAV_LABELS) + 1
    assert body.count("nav-item is-active") == 1


def test_root_serves_the_dashboard(auth_client):
    response = auth_client.get("/")
    assert response.status_code == 200
    assert b"Dashboard" in response.data


# ---------------------------------------------------------------------------
# The full investigator workflow
# ---------------------------------------------------------------------------
def test_full_investigator_workflow(app, admin_client, synthetic_import):
    """Until the report is downloaded, each step feeds the next."""
    # --- page 8: train and activate a model on real imported features --------
    trained = admin_client.post(
        "/api/models/train",
        json={"algorithm": "random_forest", "activate": True, "hyperparameters": {"n_estimators": 25}},
    )
    assert trained.status_code == 201, trained.get_json()
    assert trained.get_json()["data"]["is_active"] is True

    feature_set = build_feature_set(dataset_service.get_import(synthetic_import))
    seed_txid = feature_set.txids[0]
    related_txid = feature_set.txids[1]

    # --- page 3: search finds the stored transaction ------------------------
    search = admin_client.get(f"/api/transactions/search?q={seed_txid}")
    assert search.status_code == 200
    assert search.get_json()["meta"]["found"] is True

    # --- page 4: build the transaction graph around that seed ---------------
    graph = admin_client.post(
        "/api/graph/build",
        json={"graph_type": "transaction", "seed": seed_txid, "depth": 3, "direction": "forward"},
    )
    assert graph.status_code == 201, graph.get_json()
    assert graph.get_json()["data"]["nodes"]

    # --- page 5: multi-hop trace produces a durable trace id ----------------
    trace = admin_client.post(
        "/api/trace/run",
        json={"graph_type": "transaction", "seed": seed_txid, "direction": "forward", "max_depth": 3},
    )
    assert trace.status_code == 201, trace.get_json()
    trace_id = trace.get_json()["data"]["trace_id"]

    # --- page 6: explainable prediction for the seed ------------------------
    prediction = admin_client.post("/api/fraud/predict", json={"txid": seed_txid})
    assert prediction.status_code == 201, prediction.get_json()
    risk_score = prediction.get_json()["data"]["risk_score"]
    assert risk_score is not None

    # --- page 7: open a case and record the evidence ------------------------
    created = admin_client.post(
        "/api/investigations",
        json={"title": "Integration case", "description": "End-to-end run", "start_txid": seed_txid},
    )
    assert created.status_code == 201, created.get_json()
    investigation_id = created.get_json()["data"]["id"]

    assert admin_client.post(
        f"/api/investigations/{investigation_id}/notes",
        json={"body": "Reviewed the forward trace and the model explanation."},
    ).status_code == 201
    assert admin_client.post(
        f"/api/investigations/{investigation_id}/transactions",
        json={"txid": related_txid},
    ).status_code == 201
    assert admin_client.post(
        f"/api/investigations/{investigation_id}/trace",
        json={"trace_id": trace_id},
    ).status_code == 201

    detail = admin_client.get(f"/api/investigations/{investigation_id}").get_json()["data"]
    assert detail["investigation"]["has_trace"] is True
    assert len(detail["investigation"]["notes"]) == 1

    # the workspace page itself renders for this case
    workspace = admin_client.get(f"/investigations/{investigation_id}")
    assert workspace.status_code == 200
    assert b'id="cy"' in workspace.data

    # --- page 9: generate every report format -------------------------------
    generated = admin_client.post(
        "/api/reports/generate",
        json={"investigation_id": investigation_id, "formats": ["pdf", "csv", "json", "graph"]},
    )
    assert generated.status_code == 201, generated.get_json()
    body = generated.get_json()
    assert body["meta"]["ready"] == 4, body
    by_format = {row["format"]: row for row in body["data"]}

    # the PDF is a real PDF
    pdf = admin_client.get(by_format["pdf"]["download_url"])
    assert pdf.status_code == 200
    assert pdf.data[:4] == b"%PDF"

    # the JSON export reflects everything the workflow produced
    payload = json.loads(admin_client.get(by_format["json"]["download_url"]).data.decode("utf-8"))
    assert payload["investigation"]["id"] == investigation_id
    assert payload["transaction"]["txid"] == seed_txid
    assert payload["prediction"]["risk_score"] == pytest.approx(risk_score)
    assert payload["trace"]["trace_id"] == trace_id
    assert payload["graph"]["nodes"]
    assert payload["notes"] and payload["history"]
    assert "investigative indicators" in payload["disclaimer"]

    # the graph export is a real SVG of the saved snapshot
    svg = admin_client.get(by_format["graph"]["download_url"])
    assert svg.status_code == 200
    assert svg.data.decode("utf-8").lstrip().startswith("<svg")

    # the CSV export carries the case through the same sections
    csv_text = admin_client.get(by_format["csv"]["download_url"]).data.decode("utf-8")
    assert "Integration case" in csv_text
    assert "section,key,value" in csv_text

    # --- the whole run is auditable -----------------------------------------
    audits = db.session.execute(
        db.select(AuditLog).where(
            AuditLog.action == ACTION_REPORT_GENERATE,
            AuditLog.target == f"investigation:{investigation_id}",
        )
    ).scalars().all()
    assert len(audits) == 4

    # every row is a persisted artefact, not a placeholder
    stored = db.session.execute(
        db.select(Report).where(Report.investigation_id == investigation_id)
    ).scalars().all()
    assert len(stored) == 4
    assert all(row.status == "ready" and row.size_bytes > 0 for row in stored)


def test_report_views_stay_consistent_with_the_case(auth_client, synthetic_import):
    """The list, the detail and the export must agree on the same case."""
    feature_set = build_feature_set(dataset_service.get_import(synthetic_import))
    seed_txid = feature_set.txids[0]

    investigation_id = auth_client.post(
        "/api/investigations", json={"title": "Consistency case", "start_txid": seed_txid}
    ).get_json()["data"]["id"]

    auth_client.post(
        "/api/reports/generate",
        json={"investigation_id": investigation_id, "formats": ["json"]},
    )

    listing = auth_client.get("/api/reports").get_json()["data"]
    assert len(listing) == 1
    report_id = listing[0]["id"]

    detail = auth_client.get(f"/api/reports/{report_id}").get_json()["data"]
    assert detail["investigation_id"] == investigation_id
    assert detail["investigation_title"] == "Consistency case"

    exported = json.loads(auth_client.get(f"/api/reports/{report_id}/download").data.decode("utf-8"))
    assert exported["investigation"]["title"] == detail["investigation_title"]
