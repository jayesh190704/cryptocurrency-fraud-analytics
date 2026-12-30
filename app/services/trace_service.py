"""Fraud chain tracing service.

The business layer behind the *Fraud Chain Tracing* page and its JSON API.  It

1. validates and normalises the tracing parameters,
2. reuses :mod:`app.analytics.graph_builder` to assemble the bounded
   neighbourhood graph around the seed,
3. runs the breadth-first, cycle-safe trace from
   :mod:`app.analytics.chain_tracer`,
4. attaches the structured path table and the suspicious chains, and
5. keeps a small, bounded trace history so the investigator can revisit a trace.

Reuse note
----------
The graph payload (nodes, edges, notes, disclaimer) is produced by
:func:`app.services.graph_service.register_graph` + ``serialise`` so the tracing
page and the graph page describe the same graph identically — no second
serialiser to drift out of sync.

Registry honesty note
---------------------
The trace history is process-local (a plain dict guarded by a lock).  That is
correct only for a single-worker deployment. Multiple workers are unsupported
until the registry is moved to shared, user-scoped storage. Durable saving of a
trace into an investigation remains separate from this short-lived cache.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.analytics import chain_tracer, graph_builder
from app.analytics.chain_tracer import ChainTraceError
from app.analytics.graph_builder import (
    DIRECTION_BOTH,
    GRAPH_TRANSACTION,
    VALID_DIRECTIONS,
    VALID_GRAPH_TYPES,
    GraphFilters,
)
from app.extensions import db
from app.services import graph_service

logger = logging.getLogger(__name__)

STORE_MAX_ENTRIES = 16
STORE_TTL_SECONDS = 1800
HISTORY_LIMIT = 20

# A risk threshold is a *sensitivity* control: it decides which stored risk
# bands count as suspicious for highlighting.  It never prunes the traced graph,
# so a low-risk seed can still be traced.
RISK_THRESHOLDS: dict[str, tuple[str, ...]] = {
    "low": ("low", "medium", "high"),
    "medium": ("medium", "high"),
    "high": ("high",),
}

TRACE_DISCLAIMER = (
    "A traced chain is a sequence of stored transaction relationships between "
    "pseudonymous identifiers. It is an investigative indicator, not proof of criminal "
    "conduct, and it implies no ownership of any address by any person or organisation."
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
@dataclass
class TraceEntry:
    trace_id: str
    owner_id: int
    payload: dict
    summary: dict
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class _TraceStore:
    """A tiny thread-safe LRU/TTL store for completed traces."""

    def __init__(
        self,
        max_entries: int = STORE_MAX_ENTRIES,
        ttl_seconds: int = STORE_TTL_SECONDS,
        history_limit: int = HISTORY_LIMIT,
    ):
        self._lock = threading.Lock()
        self._entries: dict[str, TraceEntry] = {}
        self._max = max_entries
        self._ttl = ttl_seconds
        self._history_limit = history_limit

    def put(self, entry: TraceEntry) -> str:
        with self._lock:
            self._evict_locked()
            self._entries[entry.trace_id] = entry
            while len(self._entries) > self._max:
                oldest = min(self._entries.values(), key=lambda item: item.created_at)
                self._entries.pop(oldest.trace_id, None)
        return entry.trace_id

    def get(self, trace_id: str, owner_id: int) -> TraceEntry | None:
        with self._lock:
            self._evict_locked()
            entry = self._entries.get(trace_id)
            return entry if entry and entry.owner_id == owner_id else None

    def history(self, owner_id: int) -> list[dict]:
        with self._lock:
            self._evict_locked()
            ordered = sorted(
                (entry for entry in self._entries.values() if entry.owner_id == owner_id),
                key=lambda item: item.created_at,
                reverse=True,
            )
            return [entry.summary for entry in ordered[: self._history_limit]]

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


_store = _TraceStore()


def clear_store() -> None:
    """Drop every cached trace (used by tests and maintenance)."""
    _store.clear()


# ---------------------------------------------------------------------------
# Parameter parsing
# ---------------------------------------------------------------------------
def parse_params(payload: dict | None) -> dict:
    """Validate a raw request body into a normalised tracing-parameter dict."""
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
    seed = seed.strip() if isinstance(seed, str) else ""
    if not seed:
        raise ValueError("A starting transaction id or address is required.")
    if len(seed) > 120:
        raise ValueError("Seed must be 120 characters or fewer.")

    risk_threshold = payload.get("risk_threshold")
    risk_threshold = risk_threshold.strip().lower() if isinstance(risk_threshold, str) else None
    if risk_threshold in ("", "none", "any", "all", "unknown"):
        risk_threshold = None
    if risk_threshold is not None and risk_threshold not in RISK_THRESHOLDS:
        raise ValueError(
            f"risk_threshold must be one of: {sorted(RISK_THRESHOLDS)} or omitted."
        )

    time_step_min = _optional_int(payload.get("time_step_min"))
    time_step_max = _optional_int(payload.get("time_step_max"))
    if time_step_min is not None and time_step_max is not None and time_step_min > time_step_max:
        raise ValueError("time_step_min cannot be greater than time_step_max.")

    source = _optional_str(payload.get("source"))
    if source is not None and len(source) > 30:
        raise ValueError("source must be 30 characters or fewer.")

    return {
        "graph_type": graph_type,
        "seed": seed,
        "direction": direction,
        "max_depth": _clamp_int(
            payload.get("max_depth"), default=2, low=1, high=chain_tracer.MAX_TRACE_DEPTH
        ),
        "dataset_id": _optional_int(payload.get("dataset_id"), low=1),
        "source": source,
        "min_value_sats": _optional_int(payload.get("min_value_sats"), low=0),
        "time_step_min": time_step_min,
        "time_step_max": time_step_max,
        "risk_threshold": risk_threshold,
        "max_nodes": _clamp_int(
            payload.get("max_nodes"), default=graph_builder.DEFAULT_MAX_NODES, low=1, high=2000
        ),
        "max_edges": _clamp_int(
            payload.get("max_edges"), default=graph_builder.DEFAULT_MAX_EDGES, low=1, high=5000
        ),
        "max_paths": _clamp_int(
            payload.get("max_paths"), default=chain_tracer.DEFAULT_MAX_PATHS, low=1, high=50
        ),
    }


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
# Run
# ---------------------------------------------------------------------------
def run(payload: dict | None, *, owner_id: int) -> dict:
    """Run a trace and return the serialised, stored payload."""
    params = parse_params(payload)
    risks = RISK_THRESHOLDS.get(params["risk_threshold"]) or chain_tracer.DEFAULT_RISK_BANDS

    filters = GraphFilters(
        dataset_id=params["dataset_id"],
        source=params["source"],
        min_value_sats=params["min_value_sats"],
        time_step_min=params["time_step_min"],
        time_step_max=params["time_step_max"],
    )

    result = graph_builder.build_graph(
        db.session,
        graph_type=params["graph_type"],
        seed=params["seed"],
        depth=params["max_depth"],
        direction=params["direction"],
        filters=filters,
        max_nodes=params["max_nodes"],
        max_edges=params["max_edges"],
    )

    seed_node = _seed_node_id(result.seed)
    trace_result = chain_tracer.trace(
        result.graph,
        seed_node,
        direction=params["direction"],
        max_depth=params["max_depth"],
        max_nodes=params["max_nodes"],
    )

    entry = graph_service.register_graph(result, params, owner_id=owner_id)
    graph_payload = graph_service.serialise(entry, include_metrics=False)

    suspicious = set(chain_tracer.suspicious_nodes(result.graph, risks))
    trace_id = uuid.uuid4().hex[:12]

    nodes = []
    for node in graph_payload["nodes"]:
        enriched = dict(node)
        enriched["hop"] = trace_result.hop_distance.get(node["id"])
        enriched["suspicious"] = node["id"] in suspicious
        nodes.append(enriched)

    payload_out = {
        **graph_payload,
        "trace_id": trace_id,
        "nodes": nodes,
        "trace": chain_tracer.summarise(trace_result, result.graph, risks),
        "hop_distance": trace_result.hop_distance,
        "start_points": [seed_node],
        "end_points": trace_result.end_points[:20],
        "path_table": chain_tracer.edge_rows(result.graph, trace_result.hop_distance),
        "paths": chain_tracer.suspicious_paths(
            result.graph,
            max_depth=params["max_depth"],
            limit=params["max_paths"],
            risks=risks,
        ),
        "risk_threshold": params["risk_threshold"],
        "notes": _notes(graph_payload.get("notes", []), params, trace_result),
        "disclaimer": TRACE_DISCLAIMER,
    }
    payload_out["summary"]["suspicious_nodes"] = len(suspicious)

    summary = {
        "trace_id": trace_id,
        "seed": params["seed"],
        "graph_type": params["graph_type"],
        "direction": params["direction"],
        "max_depth": params["max_depth"],
        "node_count": payload_out["summary"]["node_count"],
        "edge_count": payload_out["summary"]["edge_count"],
        "suspicious_nodes": len(suspicious),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _store.put(
        TraceEntry(
            trace_id=trace_id,
            owner_id=owner_id,
            payload=payload_out,
            summary=summary,
        )
    )
    return payload_out


def get_trace(trace_id: str, *, owner_id: int) -> dict | None:
    entry = _store.get(trace_id, owner_id)
    return entry.payload if entry else None


def history(*, owner_id: int) -> list[dict]:
    return _store.history(owner_id)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _seed_node_id(seed_info: dict | None) -> str:
    if not seed_info or not seed_info.get("value"):
        raise ChainTraceError("The trace seed could not be resolved to a graph node.")
    if seed_info.get("kind") == "transaction":
        return graph_builder.tx_node(seed_info["value"])
    return graph_builder.addr_node(seed_info["value"])


def _notes(base_notes: list[str], params: dict, trace_result: chain_tracer.Trace) -> list[str]:
    notes = list(base_notes)
    direction_text = {
        "forward": "Forward trace: follow where value moved away from the seed.",
        "backward": "Backward trace: follow where the seed's value came from.",
        "both": "Bidirectional trace: follow value both into and out of the seed.",
    }
    notes.append(direction_text[params["direction"]])
    if trace_result.cycle_detected:
        notes.append(
            "A cycle or repeated node was encountered. Each node is followed once, so a "
            "loop cannot inflate the trace."
        )
    if trace_result.truncated:
        notes.append(
            "The trace reached the node limit and was cut short. Reduce the depth or "
            "narrow the filters for a complete picture."
        )
    notes.append(
        "Hop distances and paths describe stored transaction structure. They are "
        "investigative indicators, not proof that a specific satoshi moved along that route."
    )
    if params["risk_threshold"]:
        notes.append(
            f"Suspicion highlighting uses the '{params['risk_threshold']}' risk band and above, "
            "based on stored risk assessments only."
        )
    return notes


__all__ = [
    "TRACE_DISCLAIMER",
    "clear_store",
    "get_trace",
    "history",
    "parse_params",
    "run",
]
