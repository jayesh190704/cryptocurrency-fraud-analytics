"""Graph metrics (NetworkX).

Pure functions over a NetworkX directed graph — no database, no Flask.  Keeping
every metric here means the algorithms can be unit-tested with hand-built graphs
and reasoned about in isolation.

Metric definitions used by the UI
---------------------------------
``in_degree`` / ``out_degree``
    Number of distinct immediate neighbours (parallel spends are aggregated onto a
    single edge in :mod:`app.analytics.graph_builder`).
``weighted_in_degree`` / ``weighted_out_degree``
    Sum of the ``weight`` attribute, which is the satoshi value for live UTXO
    edges and the edge count for anonymised dataset edges.
``pagerank``
    NetworkX PageRank (edge weight used as a strength, not a distance).
``betweenness``
    Fraction of shortest paths passing through a node.  Computed **unweighted** —
    using satoshi value as a "distance" would be meaningless — and skipped for
    graphs above ``betweenness_max_nodes`` because the algorithm is O(V·E).
``component``
    Index of the weakly-connected component (fund-flow components are only weakly
    connected: value can be observed flowing in a direction, not back).
``density``
    Directed density ``m / (n·(n-1))``: how interconnected the returned sub-graph is.

Every metric describes the *returned sub-graph*, never the whole blockchain.
"""

from __future__ import annotations

import logging

import networkx as nx

logger = logging.getLogger(__name__)

DEFAULT_BETWEENNESS_MAX_NODES = 300

# Wellness thresholds shared with the UI so it can flag "skipped" metrics.
METRIC_STATUS_COMPUTED = "computed"
METRIC_STATUS_SKIPPED = "skipped"


def compute_metrics(
    graph: nx.DiGraph, *, betweenness_max_nodes: int = DEFAULT_BETWEENNESS_MAX_NODES
) -> dict:
    """Return per-node metrics and a graph-level summary."""
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()

    if node_count == 0:
        return {
            "nodes": {},
            "summary": _empty_summary(),
            "metrics": {"betweenness": METRIC_STATUS_SKIPPED},
        }

    in_degree = dict(graph.in_degree())
    out_degree = dict(graph.out_degree())
    weighted_in = dict(graph.in_degree(weight="weight"))
    weighted_out = dict(graph.out_degree(weight="weight"))

    if edge_count:
        try:
            pagerank = nx.pagerank(graph, weight="weight")
        except Exception:  # pragma: no cover - defensive; pagerank is robust
            logger.warning("PageRank failed; falling back to uniform values.")
            pagerank = {node: 1.0 / node_count for node in graph.nodes}
    else:
        pagerank = {node: 1.0 / node_count for node in graph.nodes}

    components = list(nx.weakly_connected_components(graph))
    component_id: dict[str, int] = {}
    largest = 0
    for index, component in enumerate(sorted(components, key=len, reverse=True)):
        largest = max(largest, len(component))
        for node in component:
            component_id[node] = index

    betweenness_status = METRIC_STATUS_COMPUTED
    betweenness: dict[str, float] = {}
    if node_count <= betweenness_max_nodes and edge_count:
        betweenness = nx.betweenness_centrality(graph)  # unweighted, by design
    elif node_count > betweenness_max_nodes:
        betweenness_status = METRIC_STATUS_SKIPPED

    nodes: dict[str, dict] = {}
    for node in graph.nodes:
        nodes[node] = {
            "degree": in_degree[node] + out_degree[node],
            "in_degree": in_degree[node],
            "out_degree": out_degree[node],
            "weighted_in_degree": _round(weighted_in[node]),
            "weighted_out_degree": _round(weighted_out[node]),
            "pagerank": _round(pagerank.get(node, 0.0), 8),
            "betweenness": _round(betweenness.get(node), 8) if betweenness else None,
            "component": component_id.get(node, 0),
        }

    summary = {
        "node_count": node_count,
        "edge_count": edge_count,
        "component_count": len(components),
        "largest_component": largest,
        "isolated_nodes": sum(1 for node in graph.nodes if in_degree[node] + out_degree[node] == 0),
        "density": _round(nx.density(graph), 6),
        "average_degree": _round((2 * edge_count) / node_count, 4),
        "max_in_degree": max(in_degree.values()) if in_degree else 0,
        "max_out_degree": max(out_degree.values()) if out_degree else 0,
    }

    return {
        "nodes": nodes,
        "summary": summary,
        "metrics": {"betweenness": betweenness_status,
                    "betweenness_max_nodes": betweenness_max_nodes},
    }


def shortest_path(graph: nx.DiGraph, source: str, target: str) -> dict | None:
    """Return the hop-shortest path between two nodes, or ``None`` if none exists."""
    if source not in graph or target not in graph:
        return None
    try:
        nodes = nx.shortest_path(graph, source=source, target=target)
    except nx.NetworkXNoPath:
        return None
    edges = [
        {"source": nodes[i], "target": nodes[i + 1], **_edge_public(graph[nodes[i]][nodes[i + 1]])}
        for i in range(len(nodes) - 1)
    ]
    return {"nodes": nodes, "edges": edges, "hops": len(nodes) - 1}


def top_nodes(graph: nx.DiGraph, metrics: dict, key: str, limit: int = 5) -> list[dict]:
    """Return the ``limit`` nodes with the highest ``key`` metric."""
    node_metrics = metrics.get("nodes", {})
    ranked = sorted(
        ((node, node_metrics.get(node, {}).get(key) or 0) for node in graph.nodes),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return [{"node": node, "value": value} for node, value in ranked[:limit]]


def suspicious_node_ids(graph: nx.DiGraph) -> list[str]:
    """Nodes flagged as suspicious by *stored* evidence only.

    A node counts as suspicious when the dataset labelled it ``illicit`` or a
    stored risk assessment placed it in the ``high`` category.  No score is
    invented here.
    """
    flagged = []
    for node, data in graph.nodes(data=True):
        if data.get("label") == "illicit" or data.get("risk_category") == "high":
            flagged.append(node)
    return flagged


def _edge_public(data: dict) -> dict:
    return {
        "relationship": data.get("relationship"),
        "value_sats": data.get("value_sats"),
        "count": data.get("count"),
    }


def _round(value, digits: int = 6):
    if value is None:
        return None
    return round(float(value), digits)


def _empty_summary() -> dict:
    return {
        "node_count": 0,
        "edge_count": 0,
        "component_count": 0,
        "largest_component": 0,
        "isolated_nodes": 0,
        "density": 0.0,
        "average_degree": 0.0,
        "max_in_degree": 0,
        "max_out_degree": 0,
    }
