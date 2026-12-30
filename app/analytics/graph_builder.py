"""Graph construction engine.

Turns stored :class:`~app.models.transaction.Transaction` /
:class:`~app.models.address.Address` rows into a directed NetworkX graph.

Two construction modes, both bounded so a request can never trigger an
unbounded traversal:

``seed`` mode
    A breadth-first "ego graph" around one transaction hash or address, out to
    ``depth`` hops in the requested ``direction``.

``scope`` mode
    A filtered sub-graph over everything already imported (optionally narrowed by
    dataset, source, time-step, label or risk).

Design rules honoured here (project brief §16):

* Parallel spends between the same pair of nodes are aggregated onto one edge
  carrying a ``count``, so degree/centrality algorithms stay well-defined.
* Dataset edges carry no satoshi value; only live UTXO edges do.  Values are
  therefore ``None`` where the source does not publish them — never invented.
* Every result carries human-readable ``notes`` describing what the graph does
  and does not represent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
from sqlalchemy import select

from app.models import Address, AddressEdge, Transaction, TransactionInput, TransactionOutput
from app.models.transaction import (
    LABEL_UNKNOWN,
    RELATIONSHIP_DATASET_EDGE,
    RELATIONSHIP_UTXO,
    SOURCE_MEMPOOL,
)

logger = logging.getLogger(__name__)

GRAPH_TRANSACTION = "transaction"
GRAPH_ADDRESS = "address"
VALID_GRAPH_TYPES = {GRAPH_TRANSACTION, GRAPH_ADDRESS}

DIRECTION_FORWARD = "forward"
DIRECTION_BACKWARD = "backward"
DIRECTION_BOTH = "both"
VALID_DIRECTIONS = {DIRECTION_FORWARD, DIRECTION_BACKWARD, DIRECTION_BOTH}

DEFAULT_MAX_NODES = 150
DEFAULT_MAX_EDGES = 400
DEFAULT_DEPTH = 2
MAX_DEPTH = 5


class GraphBuildError(Exception):
    """Raised when a graph cannot be built from the supplied parameters."""


@dataclass
class GraphFilters:
    """Narrowing options applied while selecting nodes (and, for scope graphs, edges)."""

    dataset_id: int | None = None
    source: str | None = None
    labels: set[str] | None = None
    risks: set[str] | None = None
    min_value_sats: int | None = None
    time_step_min: int | None = None
    time_step_max: int | None = None

    def scope_conditions(self):
        """Conditions that define the *universe* of eligible nodes."""
        conditions = []
        if self.dataset_id is not None:
            conditions.append(Transaction.dataset_id == self.dataset_id)
        if self.source is not None:
            conditions.append(Transaction.source == self.source)
        if self.time_step_min is not None:
            conditions.append(Transaction.time_step >= self.time_step_min)
        if self.time_step_max is not None:
            conditions.append(Transaction.time_step <= self.time_step_max)
        return conditions

    def inclusion_conditions(self):
        """Label / risk conditions (scope graphs only; ego graphs stay complete)."""
        conditions = []
        if self.labels:
            conditions.append(Transaction.label.in_(sorted(self.labels)))
        if self.risks:
            conditions.append(Transaction.risk_category.in_(sorted(self.risks)))
        return conditions

    def as_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "source": self.source,
            "labels": sorted(self.labels) if self.labels else None,
            "risks": sorted(self.risks) if self.risks else None,
            "min_value_sats": self.min_value_sats,
            "time_step_min": self.time_step_min,
            "time_step_max": self.time_step_max,
        }


@dataclass
class GraphResult:
    """A built graph plus the metadata the UI / API needs to describe it."""

    graph: nx.DiGraph
    graph_type: str
    seed: dict | None = None
    truncated: bool = False
    notes: list[str] = field(default_factory=list)
    filters: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.graph.number_of_edges()


# ---------------------------------------------------------------------------
# Node key helpers
# ---------------------------------------------------------------------------
def tx_node(txid: str) -> str:
    return f"tx:{txid}"


def addr_node(address: str) -> str:
    return f"addr:{address}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build_graph(
    session,
    *,
    graph_type: str = GRAPH_TRANSACTION,
    seed: str | None = None,
    depth: int = DEFAULT_DEPTH,
    direction: str = DIRECTION_BOTH,
    filters: GraphFilters | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_edges: int = DEFAULT_MAX_EDGES,
) -> GraphResult:
    """Build a directed graph and return it with its descriptive metadata."""
    if graph_type not in VALID_GRAPH_TYPES:
        raise GraphBuildError(f"Unknown graph type '{graph_type}'.")
    if direction not in VALID_DIRECTIONS:
        raise GraphBuildError(f"Unknown direction '{direction}'.")

    filters = filters or GraphFilters()
    max_nodes = max(1, min(int(max_nodes), 2000))
    max_edges = max(1, min(int(max_edges), 5000))
    depth = max(1, min(int(depth), MAX_DEPTH))

    if graph_type == GRAPH_TRANSACTION:
        return _build_transaction_graph(
            session, seed=seed, depth=depth, direction=direction,
            filters=filters, max_nodes=max_nodes, max_edges=max_edges,
        )
    return _build_address_graph(
        session, seed=seed, depth=depth, direction=direction,
        filters=filters, max_nodes=max_nodes, max_edges=max_edges,
    )


# ---------------------------------------------------------------------------
# Transaction graph
# ---------------------------------------------------------------------------
def _build_transaction_graph(
    session, *, seed, depth, direction, filters, max_nodes, max_edges
) -> GraphResult:
    scope = filters.scope_conditions()
    truncated = False
    seed_info = None

    if seed:
        seed_row = _find_transaction(session, seed, scope)
        if seed_row is None:
            raise GraphBuildError(
                "No stored transaction matches that seed. Import a dataset that "
                "contains it, or search for it on the Transaction Search page first."
            )
        txids, truncated = _trace_transaction_ids(
            session, seed_row.txid, depth=depth, direction=direction,
            scope=scope, max_nodes=max_nodes,
        )
        seed_info = {"kind": "transaction", "value": seed_row.txid}
        inclusion = []
    else:
        txids = _select_transactions(session, scope + filters.inclusion_conditions(), max_nodes)
        inclusion = filters.inclusion_conditions()
        if len(txids) >= max_nodes:
            truncated = True

    if not txids:
        raise GraphBuildError(
            "No transactions matched those filters. Import a dataset or widen the filters."
        )

    rows = _load_transactions(session, txids)
    graph = nx.DiGraph()
    for txid in txids:
        row = rows.get(txid)
        if row is not None:
            graph.add_node(tx_node(txid), **_transaction_node_attrs(row))

    _add_transaction_edges(session, graph, txids, filters=filters, max_edges=max_edges)

    notes = _transaction_notes(graph)
    if direction != DIRECTION_BOTH and seed:
        notes.append(
            f"Neighbourhood expanded {direction} only; the opposite direction was not followed."
        )
    if truncated:
        notes.append(
            f"The neighbourhood reached the configured limit of {max_nodes} nodes and was "
            "cut short. Reduce the depth or narrow the filters to see a complete picture."
        )

    return GraphResult(
        graph=graph,
        graph_type=GRAPH_TRANSACTION,
        seed=seed_info,
        truncated=truncated,
        notes=notes,
        filters=filters.as_dict(),
        params={"seed": seed, "depth": depth, "direction": direction,
                "max_nodes": max_nodes, "max_edges": max_edges},
    )


def _find_transaction(session, txid: str, scope) -> Transaction | None:
    stmt = select(Transaction).where(Transaction.txid == txid)
    if scope:
        stmt = stmt.where(*scope)
    stmt = stmt.order_by(Transaction.id.asc()).limit(1)
    return session.execute(stmt).scalar_one_or_none()


def _select_transactions(session, conditions, limit: int) -> list[str]:
    stmt = select(Transaction.txid).order_by(Transaction.id.asc()).limit(limit)
    if conditions:
        stmt = stmt.where(*conditions)
    return [row[0] for row in session.execute(stmt).all()]


def _load_transactions(session, txids: list[str]) -> dict[str, Transaction]:
    if not txids:
        return {}
    rows = session.execute(
        select(Transaction).where(Transaction.txid.in_(txids))
    ).scalars().all()
    return {row.txid: row for row in rows}


def _trace_transaction_ids(
    session, seed_txid: str, *, depth: int, direction: str, scope, max_nodes: int
) -> tuple[list[str], bool]:
    """Breadth-first ego-graph collection of transaction ids."""
    visited: list[str] = [seed_txid]
    visited_set = {seed_txid}
    frontier = [seed_txid]
    truncated = False

    for _ in range(depth):
        if not frontier:
            break
        neighbours: set[str] = set()
        if direction in (DIRECTION_FORWARD, DIRECTION_BOTH):
            neighbours |= _child_txids(session, frontier, scope)
        if direction in (DIRECTION_BACKWARD, DIRECTION_BOTH):
            neighbours |= _parent_txids(session, frontier, scope)
        new = sorted(neighbours - visited_set)
        if not new:
            break
        room = max_nodes - len(visited)
        if len(new) > room:
            new = new[:room]
            truncated = True
        visited.extend(new)
        visited_set.update(new)
        frontier = new
        if len(visited) >= max_nodes:
            truncated = True
            break

    return visited, truncated


def _child_txids(session, frontier: list[str], scope) -> set[str]:
    """Transactions that spend an output of a frontier transaction."""
    stmt = (
        select(Transaction.txid)
        .join(TransactionInput, TransactionInput.transaction_id == Transaction.id)
        .where(TransactionInput.prev_txid.in_(frontier))
    )
    if scope:
        stmt = stmt.where(*scope)
    return {row[0] for row in session.execute(stmt).all()}


def _parent_txids(session, frontier: list[str], scope) -> set[str]:
    """Transactions whose output is spent by a frontier transaction."""
    prev_stmt = (
        select(TransactionInput.prev_txid)
        .join(Transaction, TransactionInput.transaction_id == Transaction.id)
        .where(Transaction.txid.in_(frontier), TransactionInput.prev_txid.isnot(None))
    )
    if scope:
        prev_stmt = prev_stmt.where(*scope)
    prev_txids = {row[0] for row in session.execute(prev_stmt).all() if row[0]}
    if not prev_txids:
        return set()

    stmt = select(Transaction.txid).where(Transaction.txid.in_(prev_txids))
    if scope:
        stmt = stmt.where(*scope)
    return {row[0] for row in session.execute(stmt).all()}


def _add_transaction_edges(session, graph: nx.DiGraph, txids, *, filters, max_edges: int) -> None:
    """Add ``spender -> spender`` edges aggregated per (prev, spender) pair."""
    if not txids:
        return
    txid_set = set(txids)

    rows = session.execute(
        select(Transaction.txid, TransactionInput).join(
            TransactionInput, TransactionInput.transaction_id == Transaction.id
        ).where(Transaction.txid.in_(txids))
    ).all()

    if not rows:
        return

    tx_rows = _load_transactions(session, list(txid_set))
    timestamps = {txid: row.timestamp for txid, row in tx_rows.items()}

    for spender_txid, entry in rows:
        prev = entry.prev_txid
        if not prev or prev not in txid_set or prev == spender_txid:
            continue
        if filters.min_value_sats is not None and entry.value_sats is not None:
            if entry.value_sats < filters.min_value_sats:
                continue

        source = tx_node(prev)
        target = tx_node(spender_txid)
        if graph.has_edge(source, target):
            data = graph[source][target]
            data["count"] += 1
            if entry.value_sats is not None:
                data["value_sats"] = (data["value_sats"] or 0) + entry.value_sats
                data["weight"] = data["value_sats"]
            if entry.relationship == RELATIONSHIP_UTXO:
                data["relationship"] = RELATIONSHIP_UTXO
        else:
            if graph.number_of_edges() >= max_edges:
                continue
            graph.add_edge(
                source,
                target,
                relationship=entry.relationship,
                source=entry.source,
                value_sats=entry.value_sats,
                weight=entry.value_sats if entry.value_sats is not None else 1,
                count=1,
                timestamp=timestamps.get(spender_txid),
            )


# ---------------------------------------------------------------------------
# Address graph
# ---------------------------------------------------------------------------
def _build_address_graph(
    session, *, seed, depth, direction, filters, max_nodes, max_edges
) -> GraphResult:
    truncated = False
    seed_info = None

    conditions = []
    if filters.dataset_id is not None:
        conditions.append(Address.dataset_id == filters.dataset_id)
    if filters.source is not None:
        conditions.append(Address.source == filters.source)
    if filters.time_step_min is not None:
        conditions.append(Address.time_step >= filters.time_step_min)
    if filters.time_step_max is not None:
        conditions.append(Address.time_step <= filters.time_step_max)

    if seed:
        seed_row = _find_address(session, seed, conditions)
        if seed_row is None:
            raise GraphBuildError(
                "No stored address matches that seed. Addresses come from live "
                "mempool.space lookups or the Elliptic++ (address-level) release."
            )
        addresses, truncated = _trace_address_ids(
            session, seed_row.address, depth=depth, direction=direction,
            conditions=conditions, max_nodes=max_nodes,
        )
        seed_info = {"kind": "address", "value": seed_row.address}
    else:
        if filters.labels:
            conditions.append(Address.label.in_(sorted(filters.labels)))
        if filters.risks:
            conditions.append(Address.risk_category.in_(sorted(filters.risks)))
        addresses = _select_addresses(session, conditions, max_nodes)
        if len(addresses) >= max_nodes:
            truncated = True

    if not addresses:
        raise GraphBuildError(
            "No addresses matched those filters. Address-level data comes from live "
            "lookups or the Elliptic++ release."
        )

    rows = _load_addresses(session, addresses)
    graph = nx.DiGraph()
    for address in addresses:
        row = rows.get(address)
        if row is not None:
            graph.add_node(addr_node(address), **_address_node_attrs(row))

    _add_address_edges(session, graph, addresses, filters=filters, max_edges=max_edges)

    notes = [
        "Address graph: an edge means value moved from one address towards another. "
        "For live UTXO data this is a *projection* of the transaction graph "
        "(inputs → outputs of the same transaction) and does not prove that a specific "
        "satoshi travelled that path.",
        "Addresses are not people or organisations; no ownership is implied.",
    ]
    if truncated:
        notes.append(
            f"The neighbourhood reached the configured limit of {max_nodes} nodes and was "
            "cut short. Narrow the filters to see a complete picture."
        )

    return GraphResult(
        graph=graph,
        graph_type=GRAPH_ADDRESS,
        seed=seed_info,
        truncated=truncated,
        notes=notes,
        filters=filters.as_dict(),
        params={"seed": seed, "depth": depth, "direction": direction,
                "max_nodes": max_nodes, "max_edges": max_edges},
    )


def _find_address(session, address: str, conditions) -> Address | None:
    stmt = select(Address).where(Address.address == address)
    if conditions:
        stmt = stmt.where(*conditions)
    stmt = stmt.order_by(Address.id.asc()).limit(1)
    return session.execute(stmt).scalar_one_or_none()


def _select_addresses(session, conditions, limit: int) -> list[str]:
    stmt = select(Address.address).order_by(Address.id.asc()).limit(limit)
    if conditions:
        stmt = stmt.where(*conditions)
    return [row[0] for row in session.execute(stmt).all()]


def _load_addresses(session, addresses: list[str]) -> dict[str, Address]:
    if not addresses:
        return {}
    rows = session.execute(
        select(Address).where(Address.address.in_(addresses))
    ).scalars().all()
    return {row.address: row for row in rows}


def _address_neighbours(session, frontier: list[str], direction: str) -> set[str]:
    """Address neighbours via the published edge list plus the live UTXO projection."""
    neighbours = _dataset_address_neighbours(session, frontier, direction)
    neighbours |= _utxo_address_neighbours(session, frontier, direction)
    return neighbours


def _dataset_address_neighbours(session, frontier: list[str], direction: str) -> set[str]:
    ids = select(Address.id).where(Address.address.in_(frontier))
    neighbours: set[str] = set()
    if direction in (DIRECTION_FORWARD, DIRECTION_BOTH):
        rows = session.execute(
            select(Address.address)
            .join(AddressEdge, AddressEdge.target_address_id == Address.id)
            .where(AddressEdge.source_address_id.in_(ids))
        ).all()
        neighbours |= {row[0] for row in rows}
    if direction in (DIRECTION_BACKWARD, DIRECTION_BOTH):
        rows = session.execute(
            select(Address.address)
            .join(AddressEdge, AddressEdge.source_address_id == Address.id)
            .where(AddressEdge.target_address_id.in_(ids))
        ).all()
        neighbours |= {row[0] for row in rows}
    return neighbours


def _utxo_address_neighbours(session, frontier: list[str], direction: str) -> set[str]:
    """Project input→output address flow for transactions touching the frontier."""
    frontier_ids = select(Address.id).where(Address.address.in_(frontier))
    neighbours: set[str] = set()

    if direction in (DIRECTION_FORWARD, DIRECTION_BOTH):
        # Transactions where a frontier address appears as an INPUT → their output addresses.
        in_tx = select(TransactionInput.transaction_id).where(
            TransactionInput.address_id.in_(frontier_ids)
        )
        rows = session.execute(
            select(Address.address)
            .join(TransactionOutput, TransactionOutput.address_id == Address.id)
            .where(TransactionOutput.transaction_id.in_(in_tx))
        ).all()
        neighbours |= {row[0] for row in rows}
    if direction in (DIRECTION_BACKWARD, DIRECTION_BOTH):
        out_tx = select(TransactionOutput.transaction_id).where(
            TransactionOutput.address_id.in_(frontier_ids)
        )
        rows = session.execute(
            select(Address.address)
            .join(TransactionInput, TransactionInput.address_id == Address.id)
            .where(TransactionInput.transaction_id.in_(out_tx))
        ).all()
        neighbours |= {row[0] for row in rows}
    return neighbours


def _trace_address_ids(
    session, seed_address: str, *, depth: int, direction: str, conditions, max_nodes: int
) -> tuple[list[str], bool]:
    visited = [seed_address]
    visited_set = {seed_address}
    frontier = [seed_address]
    truncated = False

    for _ in range(depth):
        if not frontier:
            break
        neighbours = _address_neighbours(session, frontier, direction) - visited_set
        if not neighbours:
            break
        new = sorted(neighbours)
        room = max_nodes - len(visited)
        if len(new) > room:
            new = new[:room]
            truncated = True
        # Only keep addresses we can actually resolve within the scope conditions.
        resolvable = set(_select_addresses(session, conditions + [Address.address.in_(new)], len(new)))
        new = [value for value in new if value in resolvable]
        if not new:
            break
        visited.extend(new)
        visited_set.update(new)
        frontier = new
        if len(visited) >= max_nodes:
            truncated = True
            break

    return visited, truncated


def _add_address_edges(session, graph: nx.DiGraph, addresses, *, filters, max_edges: int) -> None:
    address_set = set(addresses)
    rows = _load_addresses(session, addresses)
    id_to_address = {row.id: value for value, row in rows.items()}
    address_to_id = {value: row.id for value, row in rows.items()}

    # --- Published address edges ---
    if address_to_id:
        edges = session.execute(
            select(AddressEdge).where(
                AddressEdge.source_address_id.in_(id_to_address.keys()),
                AddressEdge.target_address_id.in_(id_to_address.keys()),
            )
        ).scalars().all()
        for edge in edges:
            source = id_to_address.get(edge.source_address_id)
            target = id_to_address.get(edge.target_address_id)
            if not source or not target or source == target:
                continue
            _add_edge(graph, addr_node(source), addr_node(target),
                      relationship=edge.relationship, source_name=edge.source,
                      value_sats=None, max_edges=max_edges)

    # --- Live UTXO projection: input addresses → output addresses per transaction ---
    ids = list(id_to_address.keys())
    if not ids:
        return
    in_rows = session.execute(
        select(TransactionInput.transaction_id, TransactionInput.address_id, TransactionInput.value_sats)
        .where(TransactionInput.address_id.in_(ids))
    ).all()
    out_rows = session.execute(
        select(TransactionOutput.transaction_id, TransactionOutput.address_id, TransactionOutput.value_sats)
        .where(TransactionOutput.address_id.in_(ids))
    ).all()

    inputs_by_tx: dict[int, list[tuple]] = {}
    for tx_id, address_id, value in in_rows:
        inputs_by_tx.setdefault(tx_id, []).append((address_id, value))
    outputs_by_tx: dict[int, list[tuple]] = {}
    for tx_id, address_id, value in out_rows:
        outputs_by_tx.setdefault(tx_id, []).append((address_id, value))

    for tx_id, inputs in inputs_by_tx.items():
        outputs = outputs_by_tx.get(tx_id)
        if not outputs:
            continue
        for in_addr_id, _in_value in inputs:
            source = id_to_address.get(in_addr_id)
            if not source or source not in address_set:
                continue
            for out_addr_id, out_value in outputs:
                target = id_to_address.get(out_addr_id)
                if not target or target not in address_set or target == source:
                    continue
                if filters.min_value_sats is not None and out_value is not None:
                    if out_value < filters.min_value_sats:
                        continue
                _add_edge(graph, addr_node(source), addr_node(target),
                          relationship=RELATIONSHIP_UTXO, source_name=SOURCE_MEMPOOL,
                          value_sats=out_value, max_edges=max_edges)


def _add_edge(graph, source, target, *, relationship, source_name, value_sats, max_edges) -> None:
    if graph.has_edge(source, target):
        data = graph[source][target]
        data["count"] += 1
        if value_sats is not None:
            data["value_sats"] = (data["value_sats"] or 0) + value_sats
            data["weight"] = data["value_sats"]
        if relationship == RELATIONSHIP_UTXO:
            data["relationship"] = RELATIONSHIP_UTXO
        return
    if graph.number_of_edges() >= max_edges:
        return
    graph.add_edge(
        source, target,
        relationship=relationship,
        source=source_name,
        value_sats=value_sats,
        weight=value_sats if value_sats is not None else 1,
        count=1,
        timestamp=None,
    )


# ---------------------------------------------------------------------------
# Node attribute builders
# ---------------------------------------------------------------------------
def _transaction_node_attrs(row: Transaction) -> dict[str, Any]:
    return {
        "node_type": "transaction",
        "txid": row.txid,
        "label": row.label or LABEL_UNKNOWN,
        "label_source": row.label_source,
        "risk_score": row.risk_score,
        "risk_category": row.risk_category,
        "source": row.source,
        "dataset_id": row.dataset_id,
        "time_step": row.time_step,
        "timestamp": row.timestamp.isoformat() if row.timestamp else None,
        "block_height": row.block_height,
        "value_sats": row.total_output_sats,
        "input_count": row.input_count,
        "output_count": row.output_count,
    }


def _address_node_attrs(row: Address) -> dict[str, Any]:
    return {
        "node_type": "address",
        "address": row.address,
        "label": row.label or LABEL_UNKNOWN,
        "label_source": row.label_source,
        "risk_score": row.risk_score,
        "risk_category": row.risk_category,
        "source": row.source,
        "dataset_id": row.dataset_id,
        "time_step": row.time_step,
        "timestamp": None,
        "tx_count": row.tx_count,
        "value_sats": row.total_received_sats,
    }


def _transaction_notes(graph: nx.DiGraph) -> list[str]:
    dataset_edges = sum(
        1 for _, _, data in graph.edges(data=True)
        if data.get("relationship") == RELATIONSHIP_DATASET_EDGE
    )
    notes = [
        "An edge A → B means transaction B spent an output of transaction A "
        "(observed on-chain structure, or the anonymised dataset edge list).",
        "Graph metrics are computed on this returned sub-graph only, not on the whole "
        "blockchain.",
    ]
    if dataset_edges:
        notes.append(
            f"{dataset_edges} edge(s) come from the anonymised dataset edge list: they record "
            "a structural link only, and the datasets publish no satoshi amounts."
        )
    return notes
