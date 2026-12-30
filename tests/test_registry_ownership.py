"""Database-independent tests for graph and trace registry ownership."""

import networkx as nx

from app.services.graph_service import GraphEntry, _GraphStore
from app.services.trace_service import TraceEntry, _TraceStore


def test_graph_registry_returns_entries_only_to_their_owner():
    store = _GraphStore()
    entry = GraphEntry(
        graph_id="graph-a",
        owner_id=101,
        graph=nx.DiGraph(),
        graph_type="transaction",
        seed=None,
        params={},
        filters={},
        notes=[],
        truncated=False,
    )
    store.put(entry)

    assert store.get("graph-a", 101) is entry
    assert store.get("graph-a", 202) is None


def test_trace_registry_retrieval_and_history_are_owner_scoped():
    store = _TraceStore()
    entry = TraceEntry(
        trace_id="trace-a",
        owner_id=101,
        payload={"trace_id": "trace-a"},
        summary={"trace_id": "trace-a"},
    )
    store.put(entry)

    assert store.get("trace-a", 101) is entry
    assert store.get("trace-a", 202) is None
    assert store.history(101) == [{"trace_id": "trace-a"}]
    assert store.history(202) == []
