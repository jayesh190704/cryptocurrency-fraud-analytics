"""Tests for graph construction, the graph service and the graph JSON API.

The graphs are built from rows inserted directly into the test database using the
same relationship semantics the ingestion layer uses:
``dataset_edge`` links for anonymised datasets and ``utxo`` input/output structure
for live lookups.
"""

from __future__ import annotations

import pytest

from app.extensions import db
from app.models import Address, Transaction, TransactionInput, TransactionOutput
from app.models.base import utcnow
from app.services import graph_service


@pytest.fixture(autouse=True)
def _clear_graph_store():
    graph_service.clear_store()
    yield
    graph_service.clear_store()


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------
def add_tx(txid, *, label="unknown", source="elliptic", time_step=None, risk_category=None):
    row = Transaction(
        txid=txid,
        source=source,
        label=label,
        label_source="dataset",
        time_step=time_step,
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
            created_at=utcnow(),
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


def build(auth_client, **params):
    return auth_client.post("/api/graph/build", json=params)


# ---------------------------------------------------------------------------
# Page & authentication
# ---------------------------------------------------------------------------
def test_graph_page_requires_login(client):
    response = client.get("/graph", follow_redirects=False)
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_graph_page_renders(auth_client):
    response = auth_client.get("/graph")
    assert response.status_code == 200
    assert b"Graph Visualization" in response.data
    assert b'id="cy"' in response.data


def test_build_requires_authentication(client):
    response = client.post("/api/graph/build", json={"graph_type": "transaction"})
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "not_authenticated"


# ---------------------------------------------------------------------------
# Transaction graph construction
# ---------------------------------------------------------------------------
def test_seeded_transaction_graph_traces_forward(app, auth_client):
    add_tx("A", label="illicit")
    add_tx("B", label="licit")
    add_tx("C", label="unknown")
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")

    response = build(
        auth_client, graph_type="transaction", seed="A", depth=3, direction="forward"
    )
    assert response.status_code == 201

    data = response.get_json()["data"]
    node_ids = {node["id"] for node in data["nodes"]}
    assert node_ids == {"tx:A", "tx:B", "tx:C"}
    assert data["summary"]["edge_count"] == 2
    assert {(edge["source"], edge["target"]) for edge in data["edges"]} == {("tx:A", "tx:B"), ("tx:B", "tx:C")}
    assert data["seed"] == {"kind": "transaction", "value": "A"}


def test_backward_tracing_only_follows_spenders(app, auth_client):
    for txid in ("A", "B", "C"):
        add_tx(txid)
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")

    data = build(auth_client, graph_type="transaction", seed="C", depth=3, direction="backward").get_json()["data"]
    node_ids = {node["id"] for node in data["nodes"]}
    # Backward from C discovers B then A, and never the forward-only neighbour.
    assert node_ids == {"tx:A", "tx:B", "tx:C"}

    data_b = build(auth_client, graph_type="transaction", seed="B", depth=1, direction="backward").get_json()["data"]
    assert {node["id"] for node in data_b["nodes"]} == {"tx:A", "tx:B"}


def test_scope_graph_applies_label_filter(app, auth_client):
    add_tx("i1", label="illicit")
    add_tx("l1", label="licit")
    add_tx("i2", label="illicit")

    data = build(auth_client, graph_type="transaction", labels=["illicit"]).get_json()["data"]
    node_ids = {node["id"] for node in data["nodes"]}
    assert node_ids == {"tx:i1", "tx:i2"}
    assert data["filters"]["labels"] == ["illicit"]


def test_dataset_edges_are_marked_estimated_and_valueless(app, auth_client):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")

    data = build(auth_client, graph_type="transaction", seed="A").get_json()["data"]
    edge = data["edges"][0]
    assert edge["relationship"] == "dataset_edge"
    assert edge["estimated"] is True
    assert edge["value_sats"] is None
    assert any("anonymised dataset edge list" in note for note in data["notes"])


def test_max_nodes_truncation_is_reported(app, auth_client):
    for index in range(6):
        add_tx(f"t{index}")

    data = build(auth_client, graph_type="transaction", max_nodes=3).get_json()["data"]
    assert data["summary"]["node_count"] <= 3
    assert data["summary"]["truncated"] is True


def test_unknown_seed_returns_graph_build_failed(auth_client):
    response = build(auth_client, graph_type="transaction", seed="does-not-exist")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "graph_build_failed"


def test_invalid_graph_type_returns_invalid_request(auth_client):
    response = build(auth_client, graph_type="wormhole")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_invalid_label_filter_is_rejected(auth_client):
    response = build(auth_client, graph_type="transaction", labels=["criminal"])
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


def test_invalid_time_step_range_is_rejected(auth_client):
    response = build(
        auth_client,
        graph_type="transaction",
        time_step_min=10,
        time_step_max=2,
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------
# Address graph (UTXO projection)
# ---------------------------------------------------------------------------
def test_address_graph_projects_utxo_flow(app, auth_client):
    add_live_tx("live1", ["bc1qsource"], ["bc1qdest"])

    data = build(
        auth_client, graph_type="address", seed="bc1qsource", depth=1, direction="forward"
    ).get_json()["data"]
    node_ids = {node["id"] for node in data["nodes"]}
    assert node_ids == {"addr:bc1qsource", "addr:bc1qdest"}
    assert (data["edges"][0]["source"], data["edges"][0]["target"]) == ("addr:bc1qsource", "addr:bc1qdest")
    assert data["edges"][0]["value_sats"] == 900
    assert any("projection" in note for note in data["notes"])


def test_address_graph_seed_requires_stored_address(auth_client):
    response = build(auth_client, graph_type="address", seed="bc1qnotstored")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "graph_build_failed"


# ---------------------------------------------------------------------------
# Registry, get, metrics, shortest path
# ---------------------------------------------------------------------------
def test_built_graph_can_be_refetched_and_gives_metrics(app, auth_client):
    add_tx("A")
    add_tx("B")
    add_tx("C")
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")

    built = build(auth_client, graph_type="transaction", seed="A", depth=3, include_metrics=True).get_json()["data"]
    graph_id = built["graph_id"]
    assert "metrics" in built  # requested eagerly by the caller
    assert built["top_nodes"]["in_degree"][0]["node"] == "tx:B"

    fetched = auth_client.get(f"/api/graph/{graph_id}")
    assert fetched.status_code == 200
    assert fetched.get_json()["data"]["graph_id"] == graph_id

    metrics = auth_client.get(f"/api/graph/{graph_id}/metrics")
    assert metrics.status_code == 200
    body = metrics.get_json()["data"]
    assert body["summary"]["node_count"] == 3
    assert body["summary"]["density"] is not None
    assert body["top_nodes"]["in_degree"][0]["node"] == "tx:B"
    node_metrics = {row["id"]: row for row in body["nodes"]}
    assert node_metrics["tx:B"]["in_degree"] == 1
    assert node_metrics["tx:B"]["out_degree"] == 1


def test_graph_retrieval_metrics_and_paths_are_scoped_to_creator(
    app, auth_client, second_auth_client
):
    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")
    graph_id = build(
        auth_client, graph_type="transaction", seed="A", depth=2
    ).get_json()["data"]["graph_id"]

    own_graph = auth_client.get(f"/api/graph/{graph_id}")
    own_metrics = auth_client.get(f"/api/graph/{graph_id}/metrics")
    own_path = auth_client.post(
        f"/api/graph/{graph_id}/shortest-path",
        json={"source": "tx:A", "target": "tx:B"},
    )
    assert own_graph.status_code == 200
    assert own_metrics.status_code == 200
    assert own_path.status_code == 200

    other_graph = second_auth_client.get(f"/api/graph/{graph_id}")
    other_metrics = second_auth_client.get(f"/api/graph/{graph_id}/metrics")
    other_path = second_auth_client.post(
        f"/api/graph/{graph_id}/shortest-path",
        json={"source": "tx:A", "target": "tx:B"},
    )
    assert other_graph.status_code == 404
    assert other_graph.get_json()["error"]["code"] == "graph_not_found"
    assert other_metrics.status_code == 404
    assert other_metrics.get_json()["error"]["code"] == "graph_not_found"
    assert other_path.status_code == 404
    assert other_path.get_json()["error"]["code"] == "graph_not_found"


def test_get_unknown_graph_returns_404(auth_client):
    response = auth_client.get("/api/graph/doesnotexist")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "graph_not_found"


def test_metrics_for_unknown_graph_returns_404(auth_client):
    response = auth_client.get("/api/graph/doesnotexist/metrics")
    assert response.status_code == 404


def test_shortest_path_endpoint(app, auth_client):
    add_tx("A")
    add_tx("B")
    add_tx("C")
    add_dataset_edge("A", "B")
    add_dataset_edge("B", "C")
    graph_id = build(auth_client, graph_type="transaction", seed="A", depth=3).get_json()["data"]["graph_id"]

    response = auth_client.post(
        f"/api/graph/{graph_id}/shortest-path", json={"source": "tx:A", "target": "tx:C"}
    )
    assert response.status_code == 200
    path = response.get_json()["data"]
    assert path["nodes"] == ["tx:A", "tx:B", "tx:C"]
    assert path["hops"] == 2


def test_shortest_path_reports_no_path_and_missing_params(app, auth_client):
    add_tx("A")
    add_tx("C")
    graph_id = build(auth_client, graph_type="transaction", seed="A").get_json()["data"]["graph_id"]

    no_path = auth_client.post(
        f"/api/graph/{graph_id}/shortest-path", json={"source": "tx:A", "target": "tx:C"}
    )
    assert no_path.status_code == 404
    assert no_path.get_json()["error"]["code"] == "no_path"

    missing = auth_client.post(f"/api/graph/{graph_id}/shortest-path", json={"source": "tx:A"})
    assert missing.status_code == 400
    assert missing.get_json()["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------
# Dashboard statistics
# ---------------------------------------------------------------------------
def test_graph_stats_reflect_stored_rows(app):
    assert graph_service.get_graph_stats()["available"] is False

    add_tx("A")
    add_tx("B")
    add_dataset_edge("A", "B")
    stats = graph_service.get_graph_stats()
    assert stats["available"] is True
    assert stats["transaction_nodes"] == 2
    assert stats["transaction_edges"] == 1
    assert stats["dataset_edges"] == 1
