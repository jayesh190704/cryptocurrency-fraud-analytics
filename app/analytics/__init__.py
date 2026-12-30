"""Graph analytics package.

Modules here are deliberately free of Flask and request state: they operate on a
SQLAlchemy session (``graph_builder``) or on a plain NetworkX graph
(``graph_metrics``).  That keeps every algorithm independently unit-testable and
reusable from the CLI, a background job or the request cycle alike.

Two graph models are supported, mirroring the two kinds of relationship stored by
the ingestion layer (see :mod:`app.models.transaction`):

``transaction``
    Nodes are transactions; a directed edge ``A -> B`` means "B spent an output of
    A".  This is *observed* structure for live UTXO data and a structural link for
    the anonymised Elliptic edge list.

``address``
    Nodes are addresses; a directed edge ``A -> B`` means value moved from address
    A towards address B.  For live UTXO data this is a *projection* of the
    transaction graph (inputs -> outputs of the same transaction) and therefore
    carries a documented attribution assumption; for Elliptic++ it is the published
    address edge list.
"""

from __future__ import annotations

from app.analytics.graph_builder import (
    GraphBuildError,
    GraphFilters,
    GraphResult,
    build_graph,
)
from app.analytics.graph_metrics import compute_metrics, shortest_path
from app.analytics.chain_tracer import (
    ChainTraceError,
    Trace,
    paths_between,
    suspicious_paths,
    trace,
)

__all__ = [
    "ChainTraceError",
    "GraphBuildError",
    "GraphFilters",
    "GraphResult",
    "Trace",
    "build_graph",
    "compute_metrics",
    "paths_between",
    "shortest_path",
    "suspicious_paths",
    "trace",
]
