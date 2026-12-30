"""Unit tests for the pure NetworkX chain tracer.

No Flask app and no database are needed: each test builds a small hand-made
directed graph and asserts the exact traversal behaviour (direction, depth
limiting, cycle safety, truncation), the structured path rows and the
stored-evidence-only suspicion logic.
"""

from __future__ import annotations

import networkx as nx
import pytest

from app.analytics import chain_tracer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _chain() -> nx.DiGraph:
    """a -> b -> c -> d, all observed (UTXO) edges."""
    graph = nx.DiGraph()
    for source, target in (("a", "b"), ("b", "c"), ("c", "d")):
        graph.add_edge(source, target, relationship="utxo", value_sats=1000, count=1)
    return graph


def _labelled(graph: nx.DiGraph, node: str, *, label=None, risk=None, node_type="transaction"):
    value = {"txid": node} if node_type == "transaction" else {"address": node}
    graph.add_node(node, node_type=node_type, label=label, risk_category=risk, **value)
    return graph


# ---------------------------------------------------------------------------
# Traversal
# ---------------------------------------------------------------------------
def test_forward_trace_follows_outgoing_edges():
    result = chain_tracer.trace(_chain(), "a", direction="forward", max_depth=5)
    assert result.hop_distance == {"a": 0, "b": 1, "c": 2, "d": 3}
    assert result.depth_reached == 3
    assert result.max_hops == 3
    assert result.end_points == ["d"]
    assert result.node_count == 4
    assert result.truncated is False
    assert result.cycle_detected is False


def test_backward_trace_follows_incoming_edges():
    result = chain_tracer.trace(_chain(), "d", direction="backward", max_depth=5)
    assert result.hop_distance == {"d": 0, "c": 1, "b": 2, "a": 3}
    assert result.end_points == ["a"]


def test_bidirectional_trace_follows_both_ways():
    graph = nx.DiGraph()
    graph.add_edge("up", "seed")
    graph.add_edge("seed", "down")
    result = chain_tracer.trace(graph, "seed", direction="both", max_depth=1)
    assert result.hop_distance == {"seed": 0, "down": 1, "up": 1}


def test_depth_limit_caps_the_walk():
    result = chain_tracer.trace(_chain(), "a", direction="forward", max_depth=1)
    assert set(result.hop_distance) == {"a", "b"}
    assert result.depth_reached == 1


def test_depth_is_clamped_to_the_maximum():
    # Asking for a huge depth cannot exceed the shared ceiling; it never raises.
    result = chain_tracer.trace(_chain(), "a", direction="forward", max_depth=10_000)
    assert result.max_hops <= chain_tracer.MAX_TRACE_DEPTH


def test_cycle_is_detected_and_never_looped():
    graph = nx.DiGraph()
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")
    graph.add_edge("c", "a")  # closes the loop
    result = chain_tracer.trace(graph, "a", direction="forward", max_depth=5)
    assert result.hop_distance == {"a": 0, "b": 1, "c": 2}
    assert result.cycle_detected is True
    assert result.node_count == 3


def test_node_limit_truncates_the_trace():
    result = chain_tracer.trace(_chain(), "a", direction="forward", max_depth=5, max_nodes=2)
    assert result.node_count == 2
    assert result.truncated is True


def test_unknown_seed_raises():
    with pytest.raises(chain_tracer.ChainTraceError):
        chain_tracer.trace(_chain(), "missing")


def test_unknown_direction_raises():
    with pytest.raises(chain_tracer.ChainTraceError):
        chain_tracer.trace(_chain(), "a", direction="sideways")


def test_neighbours_respects_direction():
    graph = nx.DiGraph()
    graph.add_edge("a", "b")
    assert chain_tracer.neighbours(graph, "a", "forward") == {"b"}
    assert chain_tracer.neighbours(graph, "a", "backward") == set()
    assert chain_tracer.neighbours(graph, "a", "both") == {"b"}


# ---------------------------------------------------------------------------
# Suspicion — stored evidence only
# ---------------------------------------------------------------------------
def test_is_suspicious_uses_label_or_risk():
    assert chain_tracer.is_suspicious({"label": "illicit"}, ("high",)) is True
    assert chain_tracer.is_suspicious({"risk_category": "high"}, ("high",)) is True
    assert chain_tracer.is_suspicious({"risk_category": "medium"}, ("high",)) is False
    assert chain_tracer.is_suspicious({"label": "licit"}, ("high",)) is False


def test_suspicious_nodes_lists_flagged_nodes():
    graph = _chain()
    _labelled(graph, "a", label="illicit")
    _labelled(graph, "b", label="licit")
    _labelled(graph, "c", risk="high")
    assert set(chain_tracer.suspicious_nodes(graph, ("high",))) == {"a", "c"}


# ---------------------------------------------------------------------------
# Structured rows
# ---------------------------------------------------------------------------
def test_edge_rows_are_ordered_by_hop_and_mark_estimated():
    graph = nx.DiGraph()
    graph.add_edge("tx:A", "tx:B", relationship="dataset_edge", count=1)
    graph.add_edge("tx:B", "tx:C", relationship="utxo", value_sats=900, count=1, timestamp="2024-01-01T00:00:00")
    for node in ("tx:A", "tx:B", "tx:C"):
        graph.add_node(node, node_type="transaction", txid=node, label="unknown")

    rows = chain_tracer.edge_rows(graph, {"tx:A": 0, "tx:B": 1, "tx:C": 2})
    assert [row["from"] for row in rows] == ["tx:A", "tx:B"]
    first = rows[0]
    assert first["from_hop"] == 0 and first["to_hop"] == 1
    assert first["estimated"] is True
    assert first["value_sats"] is None
    assert rows[1]["estimated"] is False
    assert rows[1]["value_sats"] == 900


def test_path_rows_returns_empty_when_an_edge_is_missing():
    graph = nx.DiGraph()
    graph.add_edge("a", "b")
    graph.add_node("c")
    assert chain_tracer.path_rows(graph, ["a", "b", "c"]) == []


def test_path_rows_describes_each_hop():
    rows = chain_tracer.path_rows(_chain(), ["a", "b", "c"])
    assert [row["hop"] for row in rows] == [1, 2]
    assert rows[0]["from"] == "a" and rows[0]["to"] == "b"


# ---------------------------------------------------------------------------
# Path analysis
# ---------------------------------------------------------------------------
def test_paths_between_returns_simple_paths_shortest_first():
    graph = nx.DiGraph()
    graph.add_edge("a", "c")
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")
    graph.add_edge("c", "a")  # a cycle the path must not loop through
    for node in ("a", "b", "c"):
        graph.add_node(node, node_type="transaction", txid=node)

    paths = chain_tracer.paths_between(graph, "a", "c", max_depth=5)
    assert [path["hops"] for path in paths] == [1, 2]
    assert all(len(set(path["nodes"])) == len(path["nodes"]) for path in paths)


def test_paths_between_honours_the_limit():
    graph = nx.DiGraph()
    graph.add_edge("a", "c")
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")
    for node in ("a", "b", "c"):
        graph.add_node(node, node_type="transaction", txid=node)
    paths = chain_tracer.paths_between(graph, "a", "c", max_depth=5, limit=1)
    assert len(paths) == 1


def test_paths_between_handles_cycles_and_returns_bounded_shortest_paths():
    graph = nx.DiGraph()
    graph.add_edge("a", "b")
    graph.add_edge("b", "a")
    graph.add_edge("b", "c")
    graph.add_edge("c", "d")
    graph.add_node("a", txid="a")
    graph.add_node("b", txid="b")
    graph.add_node("c", txid="c")
    graph.add_node("d", txid="d")

    paths = chain_tracer.paths_between(graph, "a", "d", max_depth=5, limit=3)
    assert len(paths) == 1
    assert paths[0]["nodes"] == ["a", "b", "c", "d"]


def test_suspicious_paths_connect_two_flagged_nodes():
    graph = _chain()
    _labelled(graph, "a", label="illicit")
    _labelled(graph, "b")
    _labelled(graph, "c")
    _labelled(graph, "d", label="illicit")

    paths = chain_tracer.suspicious_paths(graph, max_depth=5, risks=("high",))
    assert len(paths) == 1
    assert paths[0]["nodes"] == ["a", "b", "c", "d"]
    assert paths[0]["hops"] == 3


def test_suspicious_paths_empty_with_a_single_suspect():
    graph = _chain()
    _labelled(graph, "a", label="illicit")
    assert chain_tracer.suspicious_paths(graph, risks=("high",)) == []


# ---------------------------------------------------------------------------
# Summary & labels
# ---------------------------------------------------------------------------
def test_summarise_counts_observed_and_estimated_edges():
    graph = nx.DiGraph()
    graph.add_edge("a", "b", relationship="utxo", value_sats=100)
    graph.add_edge("b", "c", relationship="dataset_edge")
    for node in ("a", "b", "c"):
        graph.add_node(node, node_type="transaction", txid=node, label="unknown")

    result = chain_tracer.trace(graph, "a", direction="forward", max_depth=5)
    summary = chain_tracer.summarise(result, graph)
    assert summary["reachable_nodes"] == 2
    assert summary["max_hops"] == 2
    assert summary["observed_edges"] == 1
    assert summary["estimated_edges"] == 1
    assert summary["hop_histogram"] == {"1": 1, "2": 1}


def test_display_label_shortens_long_values():
    short = chain_tracer.display_label({"node_type": "transaction", "txid": "abc123"})
    assert short == "abc123"
    long_value = "a" * 40
    shortened = chain_tracer.display_label({"node_type": "address", "address": long_value})
    assert len(shortened) < len(long_value)
    assert "…" in shortened
    assert chain_tracer.display_label({"node_type": "transaction"}) == "—"
