"""Multi-hop fraud chain tracing over a built directed graph.

Pure NetworkX — no database, no Flask — so every traversal can be unit-tested
with a hand-built graph and reasoned about in isolation.

Semantics
---------
The graph is the directed graph produced by :mod:`app.analytics.graph_builder`.

``forward``
    Follow outgoing edges: where value moved *away* from the seed.
``backward``
    Follow incoming edges: where the value at the seed *came from*.
``both``
    Follow both, i.e. the undirected neighbourhood of the seed.

Traversal is breadth-first, cycle-safe (each node is enqueued at most once) and
depth-limited, so a cyclic graph can never cause an infinite loop and a request
can never trigger unbounded work.

Honesty rules carried into the result (project brief §16):

* An edge is *observed* when its relationship is ``utxo`` and *estimated* when it
  comes from the anonymised dataset edge list.  The two are never conflated.
* A path is **not** a claim that a specific satoshi travelled that route.  It is
  a structural chain of stored relationships.
* A node is "suspicious" only when *stored evidence* says so — a dataset
  ``illicit`` label or a stored risk category at/above the requested threshold.
  Nothing is inferred here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import networkx as nx

from app.analytics.graph_builder import (
    DIRECTION_BACKWARD,
    DIRECTION_BOTH,
    DIRECTION_FORWARD,
    MAX_DEPTH,
)
from app.models.transaction import LABEL_ILLICIT, RELATIONSHIP_DATASET_EDGE

logger = logging.getLogger(__name__)

# Tracing shares the builder's depth ceiling so a request can never ask for a
# deeper walk than the graph was actually built to contain.
MAX_TRACE_DEPTH = MAX_DEPTH
DEFAULT_MAX_PATHS = 10
MAX_SUSPECTS = 15

# Risk categories that count as "suspicious" by default (highest band only).
DEFAULT_RISK_BANDS = ("high",)


class ChainTraceError(Exception):
    """Raised when a chain trace cannot be performed for the given input."""


@dataclass
class Trace:
    """The result of a breadth-first trace from a single seed node."""

    seed: str
    direction: str
    hop_distance: dict[str, int]
    depth_reached: int = 0
    truncated: bool = False
    cycle_detected: bool = False
    layers: dict[int, list[str]] = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return len(self.hop_distance)

    @property
    def max_hops(self) -> int:
        return max(self.hop_distance.values()) if self.hop_distance else 0

    @property
    def end_points(self) -> list[str]:
        """Nodes at the greatest reached depth — the trace "leaves"."""
        if not self.hop_distance:
            return []
        deepest = self.max_hops
        return [node for node, hops in self.hop_distance.items() if hops == deepest]


# ---------------------------------------------------------------------------
# Traversal
# ---------------------------------------------------------------------------
def neighbours(graph: nx.DiGraph, node: str, direction: str) -> set[str]:
    """Directed neighbours of ``node`` for the requested direction."""
    if direction == DIRECTION_FORWARD:
        return set(graph.successors(node))
    if direction == DIRECTION_BACKWARD:
        return set(graph.predecessors(node))
    return set(graph.successors(node)) | set(graph.predecessors(node))


def trace(
    graph: nx.DiGraph,
    seed: str,
    *,
    direction: str = DIRECTION_BOTH,
    max_depth: int = MAX_TRACE_DEPTH,
    max_nodes: int | None = None,
) -> Trace:
    """Breadth-first, cycle-safe, depth-limited trace from ``seed``."""
    if seed not in graph:
        raise ChainTraceError("The seed node is not present in the traced graph.")
    if direction not in {DIRECTION_FORWARD, DIRECTION_BACKWARD, DIRECTION_BOTH}:
        raise ChainTraceError(f"Unknown direction '{direction}'.")

    max_depth = max(1, min(int(max_depth), MAX_TRACE_DEPTH))
    node_limit = max_nodes if (max_nodes and max_nodes > 0) else graph.number_of_nodes()

    hop_distance: dict[str, int] = {seed: 0}
    layers: dict[int, list[str]] = {0: [seed]}
    frontier = [seed]
    depth_reached = 0
    truncated = False
    cycle_detected = False

    for depth in range(1, max_depth + 1):
        if not frontier:
            break
        next_frontier: list[str] = []
        for node in frontier:
            for neighbour in sorted(neighbours(graph, node, direction)):
                if neighbour in hop_distance:
                    # Already reached by a shorter (or equal) path: a cycle or a
                    # diamond.  Recorded, never re-visited.
                    cycle_detected = True
                    continue
                if len(hop_distance) >= node_limit:
                    truncated = True
                    break
                hop_distance[neighbour] = depth
                next_frontier.append(neighbour)
            if truncated:
                break
        if not next_frontier:
            break
        layers[depth] = next_frontier
        depth_reached = depth
        frontier = next_frontier
        if truncated:
            break

    return Trace(
        seed=seed,
        direction=direction,
        hop_distance=hop_distance,
        depth_reached=depth_reached,
        truncated=truncated,
        cycle_detected=cycle_detected,
        layers=layers,
    )


# ---------------------------------------------------------------------------
# Suspicion (stored evidence only)
# ---------------------------------------------------------------------------
def is_suspicious(node_data: dict, risks: tuple[str, ...] | set[str]) -> bool:
    """A node is suspicious only when stored evidence says so."""
    if node_data.get("label") == LABEL_ILLICIT:
        return True
    return node_data.get("risk_category") in risks


def suspicious_nodes(graph: nx.DiGraph, risks=DEFAULT_RISK_BANDS) -> list[str]:
    risk_set = set(risks)
    return [node for node, data in graph.nodes(data=True) if is_suspicious(data, risk_set)]


# ---------------------------------------------------------------------------
# Path analysis
# ---------------------------------------------------------------------------
def edge_rows(graph: nx.DiGraph, hop_distance: dict[str, int] | None = None) -> list[dict]:
    """One structured row per traced edge, ordered by hop distance.

    This is the transaction path table the investigator reads: who paid whom,
    how much (when the source publishes it) and whether the link is observed or
    an anonymised dataset edge.
    """
    hop_distance = hop_distance or {}
    rows = []
    for source, target, data in graph.edges(data=True):
        rows.append(
            {
                "from": source,
                "to": target,
                "from_label": display_label(graph.nodes[source]),
                "to_label": display_label(graph.nodes[target]),
                "from_hop": hop_distance.get(source),
                "to_hop": hop_distance.get(target),
                "relationship": data.get("relationship"),
                "value_sats": data.get("value_sats"),
                "count": data.get("count", 1),
                "timestamp": data.get("timestamp"),
                "estimated": data.get("relationship") == RELATIONSHIP_DATASET_EDGE,
            }
        )
    rows.sort(
        key=lambda row: (
            row["from_hop"] if row["from_hop"] is not None else 10**6,
            row["to_hop"] if row["to_hop"] is not None else 10**6,
            row["from"],
        )
    )
    return rows


def path_rows(graph: nx.DiGraph, nodes: list[str]) -> list[dict]:
    """Convert a node sequence into hop-by-hop rows (empty if any edge is missing)."""
    rows = []
    for index in range(len(nodes) - 1):
        source, target = nodes[index], nodes[index + 1]
        if not graph.has_edge(source, target):
            return []
        data = graph[source][target]
        rows.append(
            {
                "index": index,
                "hop": index + 1,
                "from": source,
                "to": target,
                "from_label": display_label(graph.nodes[source]),
                "to_label": display_label(graph.nodes[target]),
                "relationship": data.get("relationship"),
                "value_sats": data.get("value_sats"),
                "count": data.get("count", 1),
                "timestamp": data.get("timestamp"),
                "estimated": data.get("relationship") == RELATIONSHIP_DATASET_EDGE,
            }
        )
    return rows


def paths_between(
    graph: nx.DiGraph,
    source: str,
    target: str,
    *,
    max_depth: int = MAX_TRACE_DEPTH,
    limit: int = DEFAULT_MAX_PATHS,
) -> list[dict]:
    """Bounded *simple* paths from ``source`` to ``target``, shortest first.

    Simple paths never repeat a node, which is how cycles are handled: a cycle
    can contribute to a walk but cannot be looped through in a reported path.
    """
    if source == target or source not in graph or target not in graph:
        return []
    max_depth = max(1, min(int(max_depth), MAX_TRACE_DEPTH))
    results: list[dict] = []
    try:
        for node_sequence in nx.shortest_simple_paths(graph, source, target):
            if len(node_sequence) - 1 > max_depth:
                break
            payload = _path_payload(graph, node_sequence)
            if payload:
                results.append(payload)
            if len(results) >= limit:
                break
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []
    results.sort(key=lambda path: path["hops"])
    return results


def suspicious_paths(
    graph: nx.DiGraph,
    *,
    max_depth: int = MAX_TRACE_DEPTH,
    limit: int = DEFAULT_MAX_PATHS,
    risks=DEFAULT_RISK_BANDS,
    max_suspects: int = MAX_SUSPECTS,
) -> list[dict]:
    """Chains that connect two nodes already flagged by stored evidence.

    Bounded by ``max_suspects`` and ``limit``.  An absence of such a chain is
    **not** evidence of innocence — it only means no qualifying stored link was
    found within the traced sub-graph.
    """
    suspects = suspicious_nodes(graph, risks)[:max_suspects]
    if len(suspects) < 2:
        return []

    results: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    for index, source in enumerate(suspects):
        for target in suspects[index + 1:]:
            found = paths_between(graph, source, target, max_depth=max_depth, limit=1)
            if not found:
                continue
            payload = found[0]
            key = tuple(payload["nodes"])
            if key in seen:
                continue
            seen.add(key)
            results.append(payload)
            if len(results) >= limit:
                results.sort(key=lambda path: path["hops"])
                return results
    results.sort(key=lambda path: path["hops"])
    return results


def summarise(trace_result: Trace, graph: nx.DiGraph, risks=DEFAULT_RISK_BANDS) -> dict:
    """A compact, honest summary of a completed trace."""
    estimated = sum(
        1 for _, _, data in graph.edges(data=True)
        if data.get("relationship") == RELATIONSHIP_DATASET_EDGE
    )
    edge_count = graph.number_of_edges()
    histogram: dict[int, int] = {}
    for hops in trace_result.hop_distance.values():
        if hops:
            histogram[hops] = histogram.get(hops, 0) + 1

    return {
        "seed": trace_result.seed,
        "direction": trace_result.direction,
        "reachable_nodes": trace_result.node_count - 1 if trace_result.node_count else 0,
        "max_hops": trace_result.max_hops,
        "depth_reached": trace_result.depth_reached,
        "hop_histogram": {str(hop): count for hop, count in sorted(histogram.items())},
        "leaf_nodes": trace_result.end_points[:20],
        "truncated": trace_result.truncated,
        "cycle_detected": trace_result.cycle_detected,
        "suspicious_nodes": suspicious_nodes(graph, risks)[:20],
        "estimated_edges": estimated,
        "observed_edges": edge_count - estimated,
        "edge_count": edge_count,
    }


def display_label(node_data: dict) -> str:
    """Short, readable label for a graph node (txid or address)."""
    value = node_data.get("txid") if node_data.get("node_type") == "transaction" else node_data.get("address")
    if not value:
        return "—"
    return value if len(value) <= 18 else f"{value[:8]}…{value[-6:]}"


def _path_payload(graph: nx.DiGraph, nodes: list[str]) -> dict | None:
    rows = path_rows(graph, nodes)
    if not rows:
        return None
    known_values = [row["value_sats"] for row in rows if row["value_sats"] is not None]
    return {
        "nodes": nodes,
        "hops": len(nodes) - 1,
        "rows": rows,
        "value_sats": sum(known_values) if known_values else None,
        "estimated": any(row["estimated"] for row in rows),
    }


__all__ = [
    "ChainTraceError",
    "DEFAULT_MAX_PATHS",
    "DEFAULT_RISK_BANDS",
    "MAX_TRACE_DEPTH",
    "Trace",
    "display_label",
    "edge_rows",
    "is_suspicious",
    "neighbours",
    "path_rows",
    "paths_between",
    "summarise",
    "suspicious_nodes",
    "suspicious_paths",
    "trace",
]
