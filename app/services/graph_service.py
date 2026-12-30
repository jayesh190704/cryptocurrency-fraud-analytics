"""Graph analysis service.

The business layer behind the *Graph Visualization* page and its JSON API.  It

1. validates and normalises build parameters,
2. delegates construction to :mod:`app.analytics.graph_builder`,
3. stores the built NetworkX graph in a small, bounded, in-process registry so the
   metrics endpoint can reuse it instead of rebuilding, and
4. serialises everything into the JSON shape the Cytoscape front-end consumes.

Registry honesty note
---------------------
The registry is process-local (a plain dict guarded by a lock).  That is correct
only for a single-worker deployment. Multiple worker processes are unsupported
until the registry is moved to shared, user-scoped storage. Entries are capped
and expire, and every lookup checks both ownership and expiration.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import networkx as nx
from sqlalchemy import func

from app.analytics import graph_builder, graph_metrics
from app.analytics.graph_builder import (
    DIRECTION_BOTH,
    GRAPH_ADDRESS,
    GRAPH_TRANSACTION,
    VALID_DIRECTIONS,
    VALID_GRAPH_TYPES,
    GraphBuildError,
    GraphFilters,
    GraphResult,
)
from app.extensions import db
from app.models import Address, AddressEdge, Transaction, TransactionInput
from app.models.transaction import LABEL_UNKNOWN, RELATIONSHIP_DATASET_EDGE, RISK_HIGH

logger = logging.getLogger(__name__)

STORE_MAX_ENTRIES = 16
STORE_TTL_SECONDS = 1800

VALID_LABELS = {"illicit", "licit", LABEL_UNKNOWN}
VALID_RISKS = {"low", "medium", "high", LABEL_UNKNOWN}

DISCLAIMER = (
    "Graph edges describe observed on-chain structure or published dataset links. "
    "They are investigative indicators, not proof of criminal conduct, and they imply "
    "no ownership of any address by any person or organisation."
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
@dataclass
class GraphEntry:
    graph_id: str
    owner_id: int
    graph: nx.DiGraph
    graph_type: str
    seed: dict | None
    params: dict
    filters: dict
    notes: list[str]
    truncated: bool
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metrics: dict | None = None
    node_count: int = 0
    edge_count: int = 0


class _GraphStore:
    """A tiny thread-safe LRU/TTL store for built graphs."""

    def __init__(self, max_entries: int = STORE_MAX_ENTRIES, ttl_seconds: int = STORE_TTL_SECONDS):
        self._lock = threading.Lock()
        self._entries: dict[str, GraphEntry] = {}
        self._max = max_entries
        self._ttl = ttl_seconds

    def put(self, entry: GraphEntry) -> str:
        with self._lock:
            self._evict_locked()
            self._entries[entry.graph_id] = entry
            while len(self._entries) > self._max:
                oldest = min(self._entries.values(), key=lambda item: item.created_at)
                self._entries.pop(oldest.graph_id, None)
        return entry.graph_id

    def get(self, graph_id: str, owner_id: int) -> GraphEntry | None:
        with self._lock:
            entry = self._entries.get(graph_id)
            if entry is None or entry.owner_id != owner_id:
                return None
            age = (datetime.now(timezone.utc) - entry.created_at).total_seconds()
            if age > self._ttl:
                self._entries.pop(graph_id, None)
                return None
            return entry

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def _evict_locked(self) -> None:
        now = datetime.now(timezone.utc)
        expired = [
            key for key, entry in self._entries.items()
            if (now - entry.created_at).total_seconds() > self._ttl
        ]
        for key in expired:
            self._entries.pop(key, None)


_store = _GraphStore()


def clear_store() -> None:
    """Drop every cached graph (used by tests and maintenance)."""
    _store.clear()


# ---------------------------------------------------------------------------
# Parameter parsing
# ---------------------------------------------------------------------------
def parse_params(payload: dict | None) -> dict:
    """Validate a raw request body into a normalised parameter dictionary."""
    if payload is not None and not isinstance(payload, dict):
        raise ValueError("A JSON object body is required.")
    payload = payload or {}

    graph_type = (payload.get("graph_type") or GRAPH_TRANSACTION).strip().lower()
    if graph_type not in VALID_GRAPH_TYPES:
        raise ValueError(f"graph_type must be one of: {sorted(VALID_GRAPH_TYPES)}.")

    direction = (payload.get("direction") or DIRECTION_BOTH).strip().lower()
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"direction must be one of: {sorted(VALID_DIRECTIONS)}.")

    seed = payload.get("seed")
    seed = seed.strip() if isinstance(seed, str) else None
    if seed and len(seed) > 120:
        raise ValueError("Seed must be 120 characters or fewer.")

    labels = _clean_choice_list(payload.get("labels"), VALID_LABELS, "labels")
    risks = _clean_choice_list(payload.get("risks"), VALID_RISKS, "risks")

    time_step_min = _optional_int(payload.get("time_step_min"))
    time_step_max = _optional_int(payload.get("time_step_max"))
    if time_step_min is not None and time_step_max is not None and time_step_min > time_step_max:
        raise ValueError("time_step_min cannot be greater than time_step_max.")

    source = _optional_str(payload.get("source"))
    if source is not None and len(source) > 30:
        raise ValueError("Source must be 30 characters or fewer.")

    include_metrics = payload.get("include_metrics", False)
    if not isinstance(include_metrics, bool):
        raise ValueError("include_metrics must be a boolean.")

    return {
        "graph_type": graph_type,
        "seed": seed or None,
        "depth": _clamp_int(payload.get("depth"), default=2, low=1, high=graph_builder.MAX_DEPTH),
        "direction": direction,
        "dataset_id": _optional_int(payload.get("dataset_id"), low=1),
        "source": source,
        "labels": labels,
        "risks": risks,
        "min_value_sats": _optional_int(payload.get("min_value_sats"), low=0),
        "time_step_min": time_step_min,
        "time_step_max": time_step_max,
        "max_nodes": _clamp_int(payload.get("max_nodes"), default=graph_builder.DEFAULT_MAX_NODES, low=1, high=2000),
        "max_edges": _clamp_int(payload.get("max_edges"), default=graph_builder.DEFAULT_MAX_EDGES, low=1, high=5000),
        "include_metrics": include_metrics,
    }


def _clean_choice_list(value, allowed: set[str], field_name: str) -> list[str] | None:
    """Validate a requested label/risk list and return a sorted, JSON-safe list."""
    if value in (None, "", []):
        return None
    if not isinstance(value, (list, tuple, set)):
        raise ValueError(f"'{field_name}' must be a list.")
    cleaned = {str(item).strip().lower() for item in value if str(item).strip()}
    unknown = cleaned - allowed
    if unknown:
        raise ValueError(f"Unknown {field_name}: {sorted(unknown)}. Allowed: {sorted(allowed)}.")
    return sorted(cleaned) or None


def _optional_int(value, *, low: int | None = None) -> int | None:
    if value in (None, ""):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected an integer, got {value!r}.") from exc
    if low is not None and number < low:
        raise ValueError(f"Value must be at least {low}.")
    return number


def _clamp_int(value, *, default: int, low: int, high: int) -> int:
    if value in (None, ""):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected an integer, got {value!r}.") from exc
    return max(low, min(number, high))


def _optional_str(value) -> str | None:
    if value in (None, ""):
        return None
    return str(value).strip().lower() or None


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build(payload: dict | None, *, owner_id: int) -> dict:
    """Build a graph from a raw request body and return its serialised payload."""
    params = parse_params(payload)
    filters = GraphFilters(
        dataset_id=params["dataset_id"],
        source=params["source"],
        labels=params["labels"],
        risks=params["risks"],
        min_value_sats=params["min_value_sats"],
        time_step_min=params["time_step_min"],
        time_step_max=params["time_step_max"],
    )

    result = graph_builder.build_graph(
        db.session,
        graph_type=params["graph_type"],
        seed=params["seed"],
        depth=params["depth"],
        direction=params["direction"],
        filters=filters,
        max_nodes=params["max_nodes"],
        max_edges=params["max_edges"],
    )

    entry = register_graph(result, params, owner_id=owner_id)
    if params["include_metrics"]:
        _ensure_metrics(entry)
    return serialise(entry)


def register_graph(result: GraphResult, params: dict, *, owner_id: int) -> GraphEntry:
    """Register a built graph in the process-local registry and return its entry.

    Public so the tracing service can reuse the same graph payload (nodes, edges,
    notes, disclaimer) without duplicating serialisation.
    """
    entry = GraphEntry(
        graph_id=uuid.uuid4().hex[:12],
        owner_id=owner_id,
        graph=result.graph,
        graph_type=result.graph_type,
        seed=result.seed,
        params=params,
        filters=result.filters,
        notes=list(result.notes),
        truncated=result.truncated,
        node_count=result.node_count,
        edge_count=result.edge_count,
    )
    _store.put(entry)
    return entry


def get_entry(graph_id: str, *, owner_id: int) -> GraphEntry | None:
    return _store.get(graph_id, owner_id)


def _ensure_metrics(entry: GraphEntry) -> dict:
    if entry.metrics is None:
        entry.metrics = graph_metrics.compute_metrics(entry.graph)
    return entry.metrics


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------
def serialise(entry: GraphEntry, *, include_metrics: bool = True) -> dict:
    """Turn a stored graph into the JSON payload the front-end consumes."""
    metrics = _ensure_metrics(entry) if include_metrics else None
    node_metrics = (metrics or {}).get("nodes", {})
    suspicious = set(graph_metrics.suspicious_node_ids(entry.graph))

    nodes = []
    for node_id, data in entry.graph.nodes(data=True):
        nodes.append(_serialise_node(node_id, data, node_metrics.get(node_id), node_id in suspicious))

    edges = []
    for index, (source, target, data) in enumerate(entry.graph.edges(data=True)):
        edges.append(_serialise_edge(index, source, target, data))

    summary = {
        "node_count": entry.node_count,
        "edge_count": entry.edge_count,
        "truncated": entry.truncated,
        "suspicious_nodes": len(suspicious),
    }
    if metrics is not None:
        summary.update(metrics["summary"])

    payload = {
        "graph_id": entry.graph_id,
        "graph_type": entry.graph_type,
        "seed": entry.seed,
        "params": entry.params,
        "filters": entry.filters,
        "created_at": entry.created_at.isoformat(timespec="seconds"),
        "nodes": nodes,
        "edges": edges,
        "summary": summary,
        "notes": entry.notes,
        "disclaimer": DISCLAIMER,
    }
    if metrics is not None:
        payload["metrics"] = metrics["metrics"]
        payload["top_nodes"] = _top_nodes(entry.graph, metrics)
    return payload


def _top_nodes(graph: nx.DiGraph, metrics: dict) -> dict:
    return {
        "in_degree": graph_metrics.top_nodes(graph, metrics, "in_degree"),
        "out_degree": graph_metrics.top_nodes(graph, metrics, "out_degree"),
        "pagerank": graph_metrics.top_nodes(graph, metrics, "pagerank"),
        "betweenness": (
            graph_metrics.top_nodes(graph, metrics, "betweenness")
            if metrics.get("metrics", {}).get("betweenness") == graph_metrics.METRIC_STATUS_COMPUTED
            else []
        ),
    }


def _serialise_node(node_id: str, data: dict, metrics: dict | None, suspicious: bool) -> dict:
    kind = data.get("node_type", "transaction")
    full = data.get("txid") if kind == "transaction" else data.get("address")
    node = {
        "id": node_id,
        "kind": kind,
        "full": full,
        "label": _display_label(full),
        "dataset_label": data.get("label") or LABEL_UNKNOWN,
        "label_source": data.get("label_source"),
        "risk_category": data.get("risk_category"),
        "risk_score": data.get("risk_score"),
        "source": data.get("source"),
        "dataset_id": data.get("dataset_id"),
        "time_step": data.get("time_step"),
        "timestamp": data.get("timestamp"),
        "value_sats": data.get("value_sats"),
        "tx_count": data.get("tx_count"),
        "input_count": data.get("input_count"),
        "output_count": data.get("output_count"),
        "suspicious": suspicious,
    }
    if metrics is not None:
        node["metrics"] = metrics
    return node


def _serialise_edge(index: int, source: str, target: str, data: dict) -> dict:
    timestamp = data.get("timestamp")
    if isinstance(timestamp, datetime):
        timestamp = timestamp.isoformat(timespec="seconds")
    return {
        "id": f"e{index}",
        "source": source,
        "target": target,
        "relationship": data.get("relationship"),
        "source_kind": data.get("source"),
        "value_sats": data.get("value_sats"),
        "count": data.get("count", 1),
        "weight": data.get("weight"),
        "timestamp": timestamp,
        "estimated": data.get("relationship") == RELATIONSHIP_DATASET_EDGE,
    }


def _display_label(value: str | None) -> str:
    if not value:
        return "—"
    if len(value) <= 18:
        return value
    return f"{value[:8]}…{value[-6:]}"


# ---------------------------------------------------------------------------
# Metrics / shortest path
# ---------------------------------------------------------------------------
def get_metrics(graph_id: str, *, owner_id: int) -> dict | None:
    entry = get_entry(graph_id, owner_id=owner_id)
    if entry is None:
        return None
    metrics = _ensure_metrics(entry)
    return {
        "graph_id": graph_id,
        "summary": {
            "node_count": entry.node_count,
            "edge_count": entry.edge_count,
            "truncated": entry.truncated,
            **metrics["summary"],
        },
        "metrics": metrics["metrics"],
        "top_nodes": _top_nodes(entry.graph, metrics),
        "nodes": [
            {"id": node_id, **values} for node_id, values in metrics["nodes"].items()
        ],
    }


def find_shortest_path(entry: GraphEntry, source: str, target: str) -> dict | None:
    return graph_metrics.shortest_path(entry.graph, source, target)


# ---------------------------------------------------------------------------
# Dashboard statistics
# ---------------------------------------------------------------------------
def get_graph_stats() -> dict:
    """Real graph-network statistics derived from stored rows only."""
    n_transactions = _count(Transaction)
    n_addresses = _count(Address)
    if n_transactions == 0 and n_addresses == 0:
        return {"available": False, "reason": "No dataset has been imported yet."}

    transaction_edges = _count(
        TransactionInput, TransactionInput.prev_txid.isnot(None)
    )
    return {
        "available": True,
        "transaction_nodes": n_transactions,
        "address_nodes": n_addresses,
        "transaction_edges": transaction_edges,
        "address_edges": _count(AddressEdge),
        "dataset_edges": _count(
            TransactionInput, TransactionInput.relationship == RELATIONSHIP_DATASET_EDGE
        ),
        "high_risk_nodes": _count(Transaction, Transaction.risk_category == RISK_HIGH),
    }


def _count(model, *criteria) -> int:
    stmt = db.select(func.count(model.id))
    if criteria:
        stmt = stmt.where(*criteria)
    return int(db.session.execute(stmt).scalar_one())


__all__ = [
    "DISCLAIMER",
    "GraphBuildError",
    "build",
    "clear_store",
    "find_shortest_path",
    "get_entry",
    "get_graph_stats",
    "get_metrics",
    "parse_params",
    "register_graph",
    "serialise",
]
