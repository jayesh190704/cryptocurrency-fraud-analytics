"""Tests for the investigation workspace service and its JSON API.

Rows are inserted directly into the test database (the same way the ingestion
and tracing suites do) so the investigation layer is exercised against real,
stored evidence rather than fabricated payloads.
"""

from __future__ import annotations

import pytest

from app.extensions import db
from app.models import (
    Address,
    AuditLog,
    Investigation,
    InvestigationNote,
    InvestigationTransaction,
    Transaction,
    TransactionInput,
    TransactionOutput,
)
from app.models.audit_log import (
    ACTION_INVESTIGATION_CREATE,
    ACTION_INVESTIGATION_NOTE,
    ACTION_INVESTIGATION_TRACE,
    ACTION_INVESTIGATION_TRANSACTION,
    ACTION_INVESTIGATION_UPDATE,
)
from app.services import graph_service, investigation_service, trace_service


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


def _address(value):
    row = db.session.execute(
        db.select(Address).where(Address.address == value)
    ).scalar_one_or_none()
    if row is None:
        row = Address(address=value, source="mempool")
        db.session.add(row)
        db.session.flush()
    return row


def add_live_tx(txid, input_addresses, output_addresses):
    tx = Transaction(txid=txid, source="mempool", confirmed=True,
                     input_count=len(input_addresses), output_count=len(output_addresses))
    db.session.add(tx)
    db.session.flush()
    for index, address in enumerate(input_addresses):
        db.session.add(
            TransactionInput(transaction_id=tx.id, index=index, address_id=_address(address).id,
                             value_sats=1000, relationship="utxo", source="mempool")
        )
    for index, address in enumerate(output_addresses):
        db.session.add(
            TransactionOutput(transaction_id=tx.id, index=index, address_id=_address(address).id,
                              value_sats=900, source="mempool")
        )
    db.session.commit()
    return tx


def create_case(auth_client, **fields):
    payload = {"title": "Case A"}
    payload.update(fields)
    return auth_client.post("/api/investigations", json=payload)


def new_case_id(auth_client, **fields):
    response = create_case(auth_client, **fields)
    assert response.status_code == 201, response.get_json()
    return response.get_json()["data"]["id"]


# ---------------------------------------------------------------------------
# Pages & authentication
# ---------------------------------------------------------------------------
def test_list_page_requires_login(client):
    response = client.get("/investigations", follow_redirects=False)
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_list_page_renders(auth_client):
    response = auth_client.get("/investigations")
    assert response.status_code == 200
    assert b"Open a new case" in response.data
    assert b"Investigation cases" in response.data


def test_detail_page_renders_for_existing_case(auth_client):
    investigation_id = new_case_id(auth_client, title="Ransomware outflow")
    page = auth_client.get(f"/investigations/{investigation_id}")
    assert page.status_code == 200
    assert b"Ransomware outflow" in page.data
    assert b"Case controls" in page.data
    assert b'id="cy"' in page.data


def test_detail_page_missing_case_returns_404(auth_client):
    page = auth_client.get("/investigations/9999")
    assert page.status_code == 404
    assert b"was not found" in page.data


def test_api_requires_authentication(client):
    response = client.get("/api/investigations")
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "not_authenticated"


def test_investigation_api_supports_pagination_sorting_and_risk_filter(auth_client):
    new_case_id(auth_client, title="High alpha", risk_level="high")
    new_case_id(auth_client, title="Low beta", risk_level="low")

    response = auth_client.get(
        "/api/investigations?page=1&page_size=1&risk=high"
        "&sort=title&direction=asc"
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["meta"]["page"] == 1
    assert body["meta"]["page_size"] == 1
    assert body["meta"]["total"] == 1
    assert body["meta"]["total_pages"] == 1
    assert len(body["data"]) == 1
    assert body["data"][0]["risk_level"] == "high"


@pytest.mark.parametrize(
    "query",
    [
        "page=0",
        "page_size=101",
        "sort=unknown",
        "direction=sideways",
        "risk=critical",
        "status=unknown_status",
    ],
)
def test_investigation_api_rejects_invalid_pagination_parameters(auth_client, query):
    response = auth_client.get("/api/investigations?" + query)
    assert response.status_code == 400


def test_case_is_forbidden_to_unrelated_investigator(app, auth_client, user):
    investigation_id = new_case_id(auth_client, title="Restricted case")

    with app.app_context():
        from app.services import auth_service
        other = auth_service.create_user(
            "other@example.org",
            "Other#2026",
            "Other Investigator",
            audit=False,
        )
        record = investigation_service.get(investigation_id)
        assert investigation_service.can_access(record, user) is True
        assert investigation_service.can_access(record, other) is False
        try:
            investigation_service.require_access(record, other)
        except investigation_service.InvestigationError as exc:
            assert exc.code == "forbidden"
        else:
            raise AssertionError("Unrelated investigator was allowed to access the case")


# ---------------------------------------------------------------------------
# Creation & validation
# ---------------------------------------------------------------------------
def test_create_requires_title(auth_client):
    response = auth_client.post("/api/investigations", json={"description": "no title"})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_create_persists_case_and_writes_audit(auth_client, app):
    response = create_case(auth_client, title="Phishing cluster", risk_level="medium")
    assert response.status_code == 201
    payload = response.get_json()["data"]
    assert payload["title"] == "Phishing cluster"
    assert payload["status"] == "open"
    assert payload["risk_level"] == "medium"
    assert payload["investigator"]["name"] == "Test Investigator"

    stored = db.session.get(Investigation, payload["id"])
    assert stored is not None
    entry = db.session.execute(
        db.select(AuditLog).where(
            AuditLog.action == ACTION_INVESTIGATION_CREATE,
            AuditLog.target == f"investigation:{payload['id']}",
        )
    ).scalar_one_or_none()
    assert entry is not None


def test_create_rejects_unknown_status(auth_client):
    response = create_case(auth_client, status="pending")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_create_rejects_unknown_risk_level(auth_client):
    response = create_case(auth_client, risk_level="catastrophic")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_create_rejects_out_of_range_score(auth_client):
    response = create_case(auth_client, risk_score=150)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_create_with_unstored_transaction_returns_transaction_not_found(auth_client):
    response = create_case(auth_client, title="Ghost", start_txid="does-not-exist")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "transaction_not_found"


def test_create_with_stored_transaction_links_seed(auth_client, app):
    add_tx("seed-tx")
    response = create_case(auth_client, title="Seeded", start_txid="seed-tx")
    assert response.status_code == 201
    investigation_id = response.get_json()["data"]["id"]

    link = db.session.execute(
        db.select(InvestigationTransaction).where(
            InvestigationTransaction.investigation_id == investigation_id
        )
    ).scalar_one()
    assert link.relation == "seed"
    assert response.get_json()["data"]["transaction_count"] == 1


def test_create_with_initial_note_persists_note(auth_client, app):
    response = create_case(auth_client, title="Noted", initial_note="Opened after alert.")
    investigation_id = response.get_json()["data"]["id"]
    notes = db.session.execute(
        db.select(InvestigationNote).where(
            InvestigationNote.investigation_id == investigation_id
        )
    ).scalars().all()
    assert len(notes) == 1
    assert notes[0].body == "Opened after alert."


# ---------------------------------------------------------------------------
# Listing, filtering and stats
# ---------------------------------------------------------------------------
def test_list_returns_created_cases_with_stats(auth_client):
    new_case_id(auth_client, title="Alpha")
    new_case_id(auth_client, title="Beta", status="closed")

    response = auth_client.get("/api/investigations")
    assert response.status_code == 200
    body = response.get_json()
    assert body["meta"]["count"] == 2
    assert body["meta"]["stats"]["total"] == 2
    assert body["meta"]["stats"]["by_status"]["closed"] == 1


def test_list_filters_by_status(auth_client):
    new_case_id(auth_client, title="Alpha")
    new_case_id(auth_client, title="Beta", status="closed")

    response = auth_client.get("/api/investigations?status=closed")
    items = response.get_json()["data"]
    assert len(items) == 1
    assert items[0]["title"] == "Beta"


def test_list_searches_by_title(auth_client):
    new_case_id(auth_client, title="Ransomware outflow")
    new_case_id(auth_client, title="Exchange deposit")

    response = auth_client.get("/api/investigations?q=ransomware")
    items = response.get_json()["data"]
    assert len(items) == 1
    assert items[0]["title"] == "Ransomware outflow"


def test_stats_endpoint_reports_real_counts(auth_client):
    add_tx("risky", risk_category="high")
    new_case_id(auth_client, title="High case", risk_level="high", start_txid="risky")
    new_case_id(auth_client, title="Other")

    stats = auth_client.get("/api/investigations/stats").get_json()["data"]
    assert stats["total"] == 2
    assert stats["high_risk"] == 1
    assert stats["open"] == 2


# ---------------------------------------------------------------------------
# Updates
# ---------------------------------------------------------------------------
def test_update_changes_status_and_stamps_closed_at(auth_client, app):
    investigation_id = new_case_id(auth_client)
    response = auth_client.put(f"/api/investigations/{investigation_id}", json={"status": "closed"})
    assert response.status_code == 200
    assert response.get_json()["data"]["status"] == "closed"

    stored = db.session.get(Investigation, investigation_id)
    assert stored.closed_at is not None


def test_update_reopening_clears_closed_at(auth_client, app):
    investigation_id = new_case_id(auth_client)
    auth_client.put(f"/api/investigations/{investigation_id}", json={"status": "closed"})
    auth_client.put(f"/api/investigations/{investigation_id}", json={"status": "open"})

    stored = db.session.get(Investigation, investigation_id)
    assert stored.status == "open"
    assert stored.closed_at is None


def test_update_records_which_fields_changed(auth_client):
    investigation_id = new_case_id(auth_client)
    auth_client.put(
        f"/api/investigations/{investigation_id}",
        json={"risk_level": "high", "risk_score": 82.5},
    )
    history = auth_client.get(f"/api/investigations/{investigation_id}/history").get_json()["data"]
    update_entry = next(item for item in history if item["action"] == ACTION_INVESTIGATION_UPDATE)
    assert "risk_level" in update_entry["details"]


def test_update_unknown_case_returns_404(auth_client):
    response = auth_client.put("/api/investigations/4242", json={"status": "closed"})
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


def test_update_without_fields_returns_400(auth_client):
    investigation_id = new_case_id(auth_client)
    response = auth_client.put(f"/api/investigations/{investigation_id}", json={})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_update_rejects_invalid_status(auth_client):
    investigation_id = new_case_id(auth_client)
    response = auth_client.put(f"/api/investigations/{investigation_id}", json={"status": "nope"})
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------
def test_add_note_persists_and_audits(auth_client, app):
    investigation_id = new_case_id(auth_client)
    response = auth_client.post(
        f"/api/investigations/{investigation_id}/notes", json={"body": "Following the fan-out."}
    )
    assert response.status_code == 201
    note = response.get_json()["data"]
    assert note["body"] == "Following the fan-out."
    assert note["author"] == "Test Investigator"

    entry = db.session.execute(
        db.select(AuditLog).where(
            AuditLog.action == ACTION_INVESTIGATION_NOTE,
            AuditLog.target == f"investigation:{investigation_id}",
        )
    ).scalar_one_or_none()
    assert entry is not None


def test_add_note_requires_body(auth_client):
    investigation_id = new_case_id(auth_client)
    response = auth_client.post(f"/api/investigations/{investigation_id}/notes", json={})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_add_note_to_unknown_case_returns_404(auth_client):
    response = auth_client.post("/api/investigations/777/notes", json={"body": "hi"})
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Attaching transactions
# ---------------------------------------------------------------------------
def test_add_transaction_success(auth_client, app):
    add_tx("extra-tx")
    investigation_id = new_case_id(auth_client)
    response = auth_client.post(
        f"/api/investigations/{investigation_id}/transactions",
        json={"txid": "extra-tx", "relation": "tracing"},
    )
    assert response.status_code == 201
    assert response.get_json()["data"]["relation"] == "tracing"

    entry = db.session.execute(
        db.select(AuditLog).where(AuditLog.action == ACTION_INVESTIGATION_TRANSACTION)
    ).scalar_one_or_none()
    assert entry is not None


def test_add_transaction_requires_txid(auth_client):
    investigation_id = new_case_id(auth_client)
    response = auth_client.post(
        f"/api/investigations/{investigation_id}/transactions", json={}
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_add_transaction_with_unstored_txid_returns_404(auth_client):
    investigation_id = new_case_id(auth_client)
    response = auth_client.post(
        f"/api/investigations/{investigation_id}/transactions", json={"txid": "ghost"}
    )
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "transaction_not_found"


def test_add_transaction_duplicate_returns_409(auth_client):
    add_tx("dup-tx")
    investigation_id = new_case_id(auth_client)
    first = auth_client.post(
        f"/api/investigations/{investigation_id}/transactions", json={"txid": "dup-tx"}
    )
    assert first.status_code == 201
    second = auth_client.post(
        f"/api/investigations/{investigation_id}/transactions", json={"txid": "dup-tx"}
    )
    assert second.status_code == 409
    assert second.get_json()["error"]["code"] == "already_added"


# ---------------------------------------------------------------------------
# Saving trace results
# ---------------------------------------------------------------------------
def _run_trace(auth_client, seed):
    return auth_client.post(
        "/api/trace/run",
        json={"graph_type": "transaction", "seed": seed, "direction": "forward", "max_depth": 2},
    ).get_json()["data"]


def test_save_trace_by_id_attaches_graph_snapshot(auth_client):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")
    trace_id = _run_trace(auth_client, "A")["trace_id"]

    investigation_id = new_case_id(auth_client, start_txid="A")
    response = auth_client.post(
        f"/api/investigations/{investigation_id}/trace", json={"trace_id": trace_id}
    )
    assert response.status_code == 201
    assert response.get_json()["data"]["trace_id"] == trace_id

    detail = auth_client.get(f"/api/investigations/{investigation_id}").get_json()["data"]
    assert detail["investigation"]["has_trace"] is True
    assert detail["graph_snapshot"]["trace_id"] == trace_id
    assert any(edge["source"] == "tx:A" for edge in detail["graph_snapshot"]["edges"])


def test_save_trace_with_full_payload(auth_client):
    investigation_id = new_case_id(auth_client)
    snapshot = {
        "trace_id": "manual-1",
        "summary": {"node_count": 2, "edge_count": 1},
        "nodes": [{"id": "tx:A"}],
        "edges": [],
    }
    response = auth_client.post(
        f"/api/investigations/{investigation_id}/trace", json={"trace": snapshot}
    )
    assert response.status_code == 201
    detail = auth_client.get(f"/api/investigations/{investigation_id}").get_json()["data"]
    assert detail["graph_snapshot"]["trace_id"] == "manual-1"


def test_save_trace_unknown_id_returns_trace_not_found(auth_client):
    investigation_id = new_case_id(auth_client)
    response = auth_client.post(
        f"/api/investigations/{investigation_id}/trace", json={"trace_id": "missing"}
    )
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "trace_not_found"


def test_user_cannot_save_another_users_trace_by_id(
    auth_client, second_auth_client
):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")
    trace_id = _run_trace(auth_client, "A")["trace_id"]
    investigation_id = new_case_id(second_auth_client, start_txid="A")

    response = second_auth_client.post(
        f"/api/investigations/{investigation_id}/trace",
        json={"trace_id": trace_id},
    )
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "trace_not_found"


def test_save_trace_requires_payload(auth_client):
    investigation_id = new_case_id(auth_client)
    response = auth_client.post(f"/api/investigations/{investigation_id}/trace", json={})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_save_trace_writes_audit_entry(auth_client, app):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")
    trace_id = _run_trace(auth_client, "A")["trace_id"]
    investigation_id = new_case_id(auth_client, start_txid="A")
    auth_client.post(f"/api/investigations/{investigation_id}/trace", json={"trace_id": trace_id})

    entry = db.session.execute(
        db.select(AuditLog).where(
            AuditLog.action == ACTION_INVESTIGATION_TRACE,
            AuditLog.target == f"investigation:{investigation_id}",
        )
    ).scalar_one_or_none()
    assert entry is not None
    assert trace_id in entry.details


# ---------------------------------------------------------------------------
# Detail payload
# ---------------------------------------------------------------------------
def test_detail_payload_has_every_workspace_section(auth_client):
    add_tx("seed-tx", risk_category="high")
    investigation_id = new_case_id(auth_client, start_txid="seed-tx", risk_level="high")

    body = auth_client.get(f"/api/investigations/{investigation_id}").get_json()["data"]
    for key in (
        "investigation",
        "seed_transaction",
        "connected_addresses",
        "related_transactions",
        "graph_snapshot",
        "prediction",
        "risk_factors",
        "history",
        "disclaimer",
    ):
        assert key in body, f"missing section: {key}"
    assert body["seed_transaction"]["txid"] == "seed-tx"
    assert body["graph_snapshot"] is None
    assert body["prediction"] is None
    assert any(factor["source"] == "investigation" for factor in body["risk_factors"])


def test_detail_exposes_connected_addresses_for_live_seed(auth_client):
    add_live_tx("live-seed", ["bc1qin"], ["bc1qout"])
    investigation_id = new_case_id(auth_client, start_txid="live-seed")

    body = auth_client.get(f"/api/investigations/{investigation_id}").get_json()["data"]
    addresses = {item["address"]: item for item in body["connected_addresses"]}
    assert set(addresses) == {"bc1qin", "bc1qout"}
    assert addresses["bc1qin"]["roles"] == ["input"]
    assert addresses["bc1qin"]["value_sats"] == 1000


def test_detail_lists_related_transactions(auth_client):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")
    investigation_id = new_case_id(auth_client, start_txid="A")

    body = auth_client.get(f"/api/investigations/{investigation_id}").get_json()["data"]
    related = {item["txid"]: item for item in body["related_transactions"]}
    assert "B" in related
    assert "spends-seed" in related["B"]["relationships"]


def test_detail_unknown_case_returns_404(auth_client):
    response = auth_client.get("/api/investigations/31337")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


# ---------------------------------------------------------------------------
# History (read back from the audit trail)
# ---------------------------------------------------------------------------
def test_history_records_every_case_action(auth_client):
    add_tx("extra")
    investigation_id = new_case_id(auth_client, title="History case")
    auth_client.put(f"/api/investigations/{investigation_id}", json={"status": "in_progress"})
    auth_client.post(f"/api/investigations/{investigation_id}/notes", json={"body": "note"})
    auth_client.post(
        f"/api/investigations/{investigation_id}/transactions", json={"txid": "extra"}
    )

    history = auth_client.get(f"/api/investigations/{investigation_id}/history").get_json()["data"]
    actions = {item["action"] for item in history}
    assert {
        ACTION_INVESTIGATION_CREATE,
        ACTION_INVESTIGATION_UPDATE,
        ACTION_INVESTIGATION_NOTE,
        ACTION_INVESTIGATION_TRANSACTION,
    } <= actions
    assert history[0]["actor"]["name"] == "Test Investigator"


def test_history_is_scoped_to_one_case(auth_client):
    first = new_case_id(auth_client, title="First")
    second = new_case_id(auth_client, title="Second")
    auth_client.post(f"/api/investigations/{second}/notes", json={"body": "second only"})

    history = auth_client.get(f"/api/investigations/{first}/history").get_json()["data"]
    assert all(item["action"] == ACTION_INVESTIGATION_CREATE for item in history)


def test_history_for_unknown_case_returns_404(auth_client):
    response = auth_client.get("/api/investigations/5150/history")
    assert response.status_code == 404
