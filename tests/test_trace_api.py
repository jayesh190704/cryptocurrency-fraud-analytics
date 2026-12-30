"""Tests for the fraud-chain tracing service and its JSON API.

Rows are inserted directly into the test database using the same relationship
semantics the ingestion layer uses (``dataset_edge`` links for anonymised
datasets and ``utxo`` input/output structure for live lookups), then the trace
API is exercised end to end.
"""

from __future__ import annotations

import pytest

from app.extensions import db
from app.models import Address, Transaction, TransactionInput, TransactionOutput
from app.services import graph_service, trace_service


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
def add_tx(txid, *, label="unknown", source="elliptic", risk_category=None):
    row = Transaction(
        txid=txid,
        source=source,
        label=label,
        label_source="dataset",
        risk_category=risk_category,
    )
    db.session.add(row)
    db.session.commit()
    return row


def add_dataset_edge(source_txid, target_txid):
    """Record that ``target`` spends an output of ``source`` (dataset edge)."""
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


def _get_or_create_address(value):
    row = db.session.execute(
        db.select(Address).where(Address.address == value)
    ).scalar_one_or_none()
    if row is None:
        row = Address(address=value, source="mempool")
        db.session.add(row)
        db.session.flush()
    return row


def add_live_tx(txid, input_addresses, output_addresses):
    tx = Transaction(txid=txid, source="mempool", confirmed=True)
    db.session.add(tx)
    db.session.flush()
    for index, address in enumerate(input_addresses):
        row = _get_or_create_address(address)
        db.session.add(
            TransactionInput(
                transaction_id=tx.id, index=index, address_id=row.id,
                value_sats=1000, relationship="utxo", source="mempool",
            )
        )
    for index, address in enumerate(output_addresses):
        row = _get_or_create_address(address)
        db.session.add(
            TransactionOutput(
                transaction_id=tx.id, index=index, address_id=row.id,
                value_sats=900, source="mempool",
            )
        )
    db.session.commit()
    return tx


def run(auth_client, **params):
    return auth_client.post("/api/trace/run", json=params)


# ---------------------------------------------------------------------------
# Page & authentication
# ---------------------------------------------------------------------------
def test_trace_page_requires_login(client):
    response = client.get("/trace", follow_redirects=False)
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_trace_page_renders(auth_client):
    response = auth_client.get("/trace")
    assert response.status_code == 200
    assert b"Fraud Chain Tracing" in response.data
    assert b'id="cy"' in response.data
    assert b"Run trace" in response.data


def test_run_requires_authentication(client):
    response = client.post("/api/trace/run", json={"seed": "A"})
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "not_authenticated"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_run_missing_seed_is_rejected(auth_client):
    response = run(auth_client, graph_type="transaction")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_run_invalid_graph_type_is_rejected(auth_client):
    response = run(auth_client, graph_type="wormhole", seed="A")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_run_invalid_direction_is_rejected(auth_client):
    response = run(auth_client, seed="A", direction="sideways")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_run_invalid_risk_threshold_is_rejected(auth_client):
    response = run(auth_client, seed="A", risk_threshold="catastrophic")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_unknown_seed_returns_trace_failed(auth_client):
    response = run(auth_client, graph_type="transaction", seed="does-not-exist")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "trace_failed"


# ---------------------------------------------------------------------------
# Forward / backward tracing
# ---------------------------------------------------------------------------
def test_forward_trace_reports_hops_paths_and_table(app, auth_client):
    add_tx("A")
    add_tx("B")
    add_tx("C")
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")

    data = run(
        auth_client, graph_type="transaction", seed="A", direction="forward", max_depth=3
    ).get_json()["data"]

    assert data["hop_distance"] == {"tx:A": 0, "tx:B": 1, "tx:C": 2}
    assert data["start_points"] == ["tx:A"]
    assert data["end_points"] == ["tx:C"]
    assert data["trace"]["reachable_nodes"] == 2
    assert data["trace"]["max_hops"] == 2

    # The structured path table has one row per traced edge.
    assert [(row["from"], row["to"]) for row in data["path_table"]] == [
        ("tx:A", "tx:B"),
        ("tx:B", "tx:C"),
    ]
    # Every dataset edge is value-less and flagged estimated.
    assert all(row["estimated"] is True for row in data["path_table"])
    assert any("anonymised dataset edge list" in note for note in data["notes"])
    assert "disclaimer" in data


def test_backward_trace_only_follows_spenders(app, auth_client):
    for txid in ("A", "B", "C"):
        add_tx(txid)
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")

    data = run(
        auth_client, graph_type="transaction", seed="C", direction="backward", max_depth=3
    ).get_json()["data"]
    assert data["hop_distance"] == {"tx:C": 0, "tx:B": 1, "tx:A": 2}
    assert data["end_points"] == ["tx:A"]


def test_depth_limit_is_applied(app, auth_client):
    add_tx("A")
    add_tx("B")
    add_tx("C")
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")

    data = run(
        auth_client, graph_type="transaction", seed="A", direction="forward", max_depth=1
    ).get_json()["data"]
    assert set(data["hop_distance"]) == {"tx:A", "tx:B"}


# ---------------------------------------------------------------------------
# Suspicious chains
# ---------------------------------------------------------------------------
def test_suspicious_chain_between_two_illicit_nodes(app, auth_client):
    add_tx("A", label="illicit")
    add_tx("B", label="licit")
    add_tx("C", label="illicit")
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")

    data = run(
        auth_client, graph_type="transaction", seed="A", direction="forward", max_depth=3
    ).get_json()["data"]

    assert len(data["paths"]) == 1
    assert data["paths"][0]["nodes"] == ["tx:A", "tx:B", "tx:C"]
    assert data["paths"][0]["hops"] == 2
    flagged = {node["id"] for node in data["nodes"] if node["suspicious"]}
    assert flagged == {"tx:A", "tx:C"}


def test_no_suspicious_chain_when_only_one_flagged_node(app, auth_client):
    add_tx("A", label="illicit")
    add_tx("B", label="licit")
    add_dataset_edge("A", "B")

    data = run(
        auth_client, graph_type="transaction", seed="A", direction="forward", max_depth=3
    ).get_json()["data"]
    assert data["paths"] == []


def test_risk_threshold_is_recorded_and_a_high_risk_node_is_flagged(app, auth_client):
    add_tx("A")
    add_tx("B", risk_category="high")
    add_dataset_edge("A", "B")

    data = run(
        auth_client,
        graph_type="transaction",
        seed="A",
        direction="forward",
        max_depth=2,
        risk_threshold="high",
    ).get_json()["data"]
    assert data["risk_threshold"] == "high"
    flagged = {node["id"] for node in data["nodes"] if node["suspicious"]}
    assert flagged == {"tx:B"}
    assert any("risk band" in note for note in data["notes"])


# ---------------------------------------------------------------------------
# Address graph (UTXO projection) carries value
# ---------------------------------------------------------------------------
def test_address_graph_trace_publishes_utxo_value(app, auth_client):
    add_live_tx("live1", ["bc1qsource"], ["bc1qdest"])

    data = run(
        auth_client, graph_type="address", seed="bc1qsource", direction="forward", max_depth=1
    ).get_json()["data"]

    assert data["hop_distance"] == {"addr:bc1qsource": 0, "addr:bc1qdest": 1}
    row = data["path_table"][0]
    assert (row["from"], row["to"]) == ("addr:bc1qsource", "addr:bc1qdest")
    assert row["value_sats"] == 900
    assert row["estimated"] is False


# ---------------------------------------------------------------------------
# Registry / history
# ---------------------------------------------------------------------------
def test_trace_can_be_refetched_by_id(app, auth_client):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")

    data = run(auth_client, graph_type="transaction", seed="A", max_depth=2).get_json()["data"]
    trace_id = data["trace_id"]

    fetched = auth_client.get(f"/api/trace/{trace_id}")
    assert fetched.status_code == 200
    assert fetched.get_json()["data"]["trace_id"] == trace_id


def test_trace_history_and_retrieval_are_scoped_to_creator(
    app, auth_client, second_auth_client
):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")
    trace = run(
        auth_client,
        graph_type="transaction",
        seed="A",
        direction="forward",
        max_depth=2,
    ).get_json()["data"]

    own_trace = auth_client.get(f"/api/trace/{trace['trace_id']}")
    own_history = auth_client.get("/api/trace/history")
    assert own_trace.status_code == 200
    assert own_trace.get_json()["data"]["trace_id"] == trace["trace_id"]
    assert [item["trace_id"] for item in own_history.get_json()["data"]] == [
        trace["trace_id"]
    ]

    other_trace = second_auth_client.get(f"/api/trace/{trace['trace_id']}")
    other_history = second_auth_client.get("/api/trace/history")
    assert other_trace.status_code == 404
    assert other_trace.get_json()["error"]["code"] == "trace_not_found"
    assert other_history.status_code == 200
    assert other_history.get_json()["data"] == []


def test_unknown_trace_returns_404(auth_client):
    response = auth_client.get("/api/trace/doesnotexist")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "trace_not_found"


def test_history_lists_recent_traces(app, auth_client):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")

    run(auth_client, graph_type="transaction", seed="A", max_depth=2)

    response = auth_client.get("/api/trace/history")
    assert response.status_code == 200
    items = response.get_json()["data"]
    assert len(items) == 1
    assert items[0]["seed"] == "A"
    assert items[0]["direction"] == "both"

    # The rendered page surfaces the same stored trace.
    page = auth_client.get("/trace")
    assert items[0]["trace_id"].encode() in page.data
