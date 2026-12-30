"""Unit tests for the pure NetworkX metric functions.

These need no Flask app or database — they build small hand-made graphs and assert
the exact analytical behaviour (degrees, components, density, centrality,
shortest paths, suspicious-node flagging).
"""

from __future__ import annotations

import networkx as nx

from app.analytics import graph_metrics


def _chain() -> nx.DiGraph:
    """a -> b -> c plus an isolated node d."""
    graph = nx.DiGraph()
    graph.add_edge("a", "b", weight=5, relationship="utxo", value_sats=5, count=1)
    graph.add_edge("b", "c", weight=3, relationship="utxo", value_sats=3, count=1)
    graph.add_node("d")
    return graph


def test_degrees_and_components():
    result = graph_metrics.compute_metrics(_chain())
    nodes = result["nodes"]
    summary = result["summary"]

    assert nodes["a"]["out_degree"] == 1
    assert nodes["a"]["in_degree"] == 0
    assert nodes["b"]["in_degree"] == 1
    assert nodes["b"]["out_degree"] == 1
    assert nodes["c"]["in_degree"] == 1
    assert nodes["d"]["degree"] == 0

    assert nodes["b"]["weighted_in_degree"] == 5
    assert nodes["b"]["weighted_out_degree"] == 3

    assert summary["node_count"] == 4
    assert summary["edge_count"] == 2
    # Weakly-connected: {a,b,c} and {d}.
    assert summary["component_count"] == 2
    assert summary["largest_component"] == 3
    assert summary["isolated_nodes"] == 1
    assert summary["max_in_degree"] == 1
    assert summary["max_out_degree"] == 1


def test_density_and_average_degree():
    graph = nx.DiGraph()
    graph.add_edge("a", "b")
    graph.add_edge("b", "a")
    result = graph_metrics.compute_metrics(graph)
    # 2 directed edges over 2 nodes: 2 / (2 * 1) = 1.0 (fully connected).
    assert result["summary"]["density"] == 1.0
    assert result["summary"]["average_degree"] == 2.0


def test_betweenness_is_skipped_for_large_graphs():
    graph = nx.DiGraph()
    for index in range(7):
        graph.add_edge(f"n{index}", f"n{index + 1}")

    computed = graph_metrics.compute_metrics(graph, betweenness_max_nodes=50)
    assert computed["metrics"]["betweenness"] == graph_metrics.METRIC_STATUS_COMPUTED
    assert computed["nodes"]["n3"]["betweenness"] is not None

    skipped = graph_metrics.compute_metrics(graph, betweenness_max_nodes=3)
    assert skipped["metrics"]["betweenness"] == graph_metrics.METRIC_STATUS_SKIPPED
    assert skipped["nodes"]["n3"]["betweenness"] is None


def test_pagerank_prefers_more_linked_nodes():
    graph = nx.DiGraph()
    graph.add_edge("a", "b")
    graph.add_edge("c", "b")
    result = graph_metrics.compute_metrics(graph)
    assert result["nodes"]["b"]["pagerank"] > result["nodes"]["a"]["pagerank"]


def test_shortest_path_reports_hops_and_edges():
    path = graph_metrics.shortest_path(_chain(), "a", "c")
    assert path["nodes"] == ["a", "b", "c"]
    assert path["hops"] == 2
    assert path["edges"][0]["source"] == "a"
    assert path["edges"][0]["relationship"] == "utxo"


def test_shortest_path_returns_none_when_unreachable_or_unknown():
    graph = _chain()
    assert graph_metrics.shortest_path(graph, "c", "a") is None  # directed, no back edge
    assert graph_metrics.shortest_path(graph, "a", "d") is None  # isolated
    assert graph_metrics.shortest_path(graph, "a", "missing") is None


def test_suspicious_nodes_use_stored_evidence_only():
    graph = nx.DiGraph()
    graph.add_node("x", label="illicit")
    graph.add_node("y", label="licit")
    graph.add_node("z", label="unknown", risk_category="high")
    graph.add_node("w", label="unknown", risk_category="low")

    flagged = set(graph_metrics.suspicious_node_ids(graph))
    assert flagged == {"x", "z"}


def test_empty_graph_yields_zeroed_summary():
    result = graph_metrics.compute_metrics(nx.DiGraph())
    assert result["nodes"] == {}
    assert result["summary"]["node_count"] == 0
    assert result["summary"]["density"] == 0.0


def test_top_nodes_ranks_by_metric():
    result = graph_metrics.compute_metrics(_chain())
    top_in = graph_metrics.top_nodes(_chain(), result, "in_degree", limit=1)
    assert top_in[0]["node"] == "b"
    assert top_in[0]["value"] == 1
