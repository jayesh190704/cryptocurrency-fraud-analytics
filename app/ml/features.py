"""Feature engineering for the fraud-detection models.

The default schema v3 matrix contains only a row-aligned allowlist of as-of graph
features. Raw columns remain available as provenance metadata, not model inputs.
Schema v2 can be built explicitly for legacy inspection only.

``graph`` (engineered here)
    In/out/total degree, unique neighbours, and average neighbour degree.
    PageRank remains in v2 but is excluded from v3 because existing feasibility
    limits can substitute zero values on larger graphs.

``temporal``
    The dataset time step where the release provides one.

Leakage rule
------------
Raw columns and time-step metadata are not predictive inputs in v3. Graph
features use only structures observable through each transaction's time step.
Stored labels are used for supervised targets and evaluation, never as graph
features.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx
import numpy as np
from sqlalchemy import select

from app.dataset.feature_store import FeatureStore, int_to_label
from app.extensions import db
from app.ml.provenance import (
    FEATURE_SCHEMA_V2,
    FEATURE_SCHEMA_VERSION,
    SCHEMA_V3_FEATURE_NAMES,
    build_feature_schema,
)
from app.models import Transaction, TransactionInput

# Feature provenance groups — used for the explainability panel.
GROUP_DATASET = "dataset"
GROUP_DEGREE = "degree"
GROUP_NEIGHBOURHOOD = "neighbourhood"
GROUP_CENTRALITY = "centrality"
GROUP_TEMPORAL = "temporal"

# Engineered feature order (kept stable so stored artefacts stay reusable).
ENGINEERED_FEATURES: tuple[str, ...] = (
    "in_degree",
    "out_degree",
    "total_degree",
    "unique_neighbours",
    "avg_neighbour_degree",
    "pagerank",
    "time_step",
)
ENGINEERED_GROUPS: dict[str, str] = {
    "in_degree": GROUP_DEGREE,
    "out_degree": GROUP_DEGREE,
    "total_degree": GROUP_DEGREE,
    "unique_neighbours": GROUP_NEIGHBOURHOOD,
    "avg_neighbour_degree": GROUP_NEIGHBOURHOOD,
    "pagerank": GROUP_CENTRALITY,
    "time_step": GROUP_TEMPORAL,
}

# Bound per-snapshot and cumulative PageRank work so temporal recomputation stays
# feasible; omitted centrality remains zero and is recorded in ``notes``.
PAGERANK_NODE_LIMIT = 20000
PAGERANK_CUMULATIVE_NODE_LIMIT = 100000
GRAPH_AVAILABILITY_POLICY = (
    "At time step T, features use only dataset transactions with known time steps "
    "<= T and edges whose two endpoints are both available by T. A complete time "
    "step is treated as observable together; nodes with unknown time are excluded."
)

LABEL_ILLICIT_INT = 1
LABEL_LICIT_INT = 0
LABEL_UNKNOWN_INT = -1


class FeatureError(Exception):
    """Raised when a usable feature matrix cannot be built."""


@dataclass
class FeatureSet:
    """A row-aligned feature matrix plus everything needed to explain it."""

    txids: list[str]
    matrix: np.ndarray
    labels: np.ndarray
    time_steps: np.ndarray
    feature_names: list[str]
    groups: dict[str, str]
    dataset_id: int | None = None
    dataset_name: str | None = None
    is_synthetic: bool = False
    feature_schema_version: int = FEATURE_SCHEMA_VERSION
    raw_feature_names: list[str] = field(default_factory=list)
    graph_feature_names: list[str] = field(default_factory=list)
    feature_schema_metadata: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._index = {txid: position for position, txid in enumerate(self.txids)}

    # --- shape ------------------------------------------------------------
    @property
    def n_rows(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.matrix.shape[1])

    # --- selection --------------------------------------------------------
    @property
    def labelled_mask(self) -> np.ndarray:
        """Boolean mask selecting rows with a supervised label."""
        return (self.labels == LABEL_ILLICIT_INT) | (self.labels == LABEL_LICIT_INT)

    @property
    def class_distribution(self) -> dict:
        return {
            "illicit": int(np.sum(self.labels == LABEL_ILLICIT_INT)),
            "licit": int(np.sum(self.labels == LABEL_LICIT_INT)),
            "unknown": int(np.sum(self.labels == LABEL_UNKNOWN_INT)),
        }

    def index_of(self, txid: str) -> int | None:
        return self._index.get(str(txid))

    def row(self, txid: str) -> np.ndarray | None:
        position = self.index_of(txid)
        if position is None:
            return None
        return self.matrix[position : position + 1]

    def value(self, txid: str, feature_name: str) -> float | None:
        """Return one named feature value for a single record."""
        position = self.index_of(txid)
        if position is None or feature_name not in self.feature_names:
            return None
        column = self.feature_names.index(feature_name)
        value = float(self.matrix[position, column])
        return None if np.isnan(value) else value

    def label_of(self, txid: str) -> str:
        position = self.index_of(txid)
        if position is None:
            return "unknown"
        return int_to_label(int(self.labels[position]))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def build_feature_set(
    import_record,
    *,
    session=None,
    schema_version: int = FEATURE_SCHEMA_VERSION,
) -> FeatureSet:
    """Build the training matrix for one ``DatasetImport``.

    Raises :class:`FeatureError` when the processed feature artefact is missing
    or empty, so the caller can present an actionable message instead of an
    opaque stack trace.

    Schema v3 is the default and contains only the approved as-of graph features.
    Schema v2 remains available only when explicitly requested for legacy
    inspection; the training and prediction paths reject it.
    """
    if schema_version not in {FEATURE_SCHEMA_V2, FEATURE_SCHEMA_VERSION}:
        raise FeatureError(f"Unsupported feature schema version: {schema_version}.")

    session = session or db.session
    store = FeatureStore(import_record.processed_dir)
    try:
        batch = store.read()
    except FileNotFoundError as exc:
        raise FeatureError(
            "No processed feature artefact for this dataset. Run the dataset "
            "import again so features.npz is written."
        ) from exc

    if len(batch) == 0 or batch.matrix.size == 0:
        raise FeatureError("The processed feature artefact is empty; nothing to train on.")

    txids = [str(value) for value in batch.txids.tolist()]
    raw = np.asarray(batch.matrix, dtype=np.float64)
    dataset_feature_names = [str(name) for name in batch.feature_names]
    time_steps = np.asarray(batch.time_steps, dtype=np.int32).reshape(-1)
    labels = np.asarray(batch.labels, dtype=np.int8).reshape(-1)
    if not (
        len(txids) == raw.shape[0] == len(time_steps) == len(labels)
    ):
        raise FeatureError("The processed feature artefact has misaligned transaction rows.")
    if raw.shape[1] != len(dataset_feature_names):
        raise FeatureError("The processed feature names do not match the feature matrix.")
    structure, structure_notes = _graph_features(
        session,
        import_record.id,
        txids,
        time_steps,
        include_pagerank=schema_version == FEATURE_SCHEMA_V2,
    )
    notes = list(structure_notes)
    notes.append(f"Graph availability policy: {GRAPH_AVAILABILITY_POLICY}")

    if schema_version == FEATURE_SCHEMA_V2:
        notes.append(
            "Legacy schema v2 includes imported raw columns with unverified temporal "
            "provenance; this schema is not eligible for training or prediction."
        )
        time_column = time_steps.astype(np.float64).reshape(-1, 1)
        matrix = np.hstack([raw, structure, time_column])
        feature_names = [*dataset_feature_names, *ENGINEERED_FEATURES]
        groups = {name: GROUP_DATASET for name in dataset_feature_names}
        groups.update(ENGINEERED_GROUPS)
        feature_schema_metadata = {
            "schema_version": FEATURE_SCHEMA_V2,
            "ordered_feature_names": feature_names,
        }
        graph_feature_names = list(ENGINEERED_FEATURES[:-1])
    else:
        feature_schema_metadata = build_feature_schema(
            getattr(import_record, "source", "unknown"),
            dataset_feature_names,
            GRAPH_AVAILABILITY_POLICY,
        )
        feature_names = list(feature_schema_metadata["ordered_feature_names"])
        if feature_names != list(SCHEMA_V3_FEATURE_NAMES):
            raise FeatureError("The v3 provenance registry does not match its feature allowlist.")
        if not np.any(structure[:, : len(SCHEMA_V3_FEATURE_NAMES)]):
            raise FeatureError(
                "Schema v3 graph features are unavailable because this dataset has no "
                "eligible transaction edges."
            )
        matrix = structure[:, : len(SCHEMA_V3_FEATURE_NAMES)]
        groups = {
            "in_degree": GROUP_DEGREE,
            "out_degree": GROUP_DEGREE,
            "total_degree": GROUP_DEGREE,
            "unique_neighbours": GROUP_NEIGHBOURHOOD,
            "avg_neighbour_degree": GROUP_NEIGHBOURHOOD,
        }
        graph_feature_names = feature_names.copy()
        notes.extend(
            [
                feature_schema_metadata["provenance_warning"],
                (
                    f"Schema v3 excludes {feature_schema_metadata['excluded_feature_count']} "
                    "unapproved, metadata, or conditionally available feature(s)."
                ),
            ]
        )

    return FeatureSet(
        txids=txids,
        matrix=matrix.astype(np.float64, copy=False),
        labels=labels,
        time_steps=time_steps,
        feature_names=feature_names,
        groups=groups,
        dataset_id=getattr(import_record, "id", None),
        dataset_name=getattr(import_record, "name", None),
        is_synthetic=bool(getattr(import_record, "is_synthetic", False)),
        feature_schema_version=schema_version,
        raw_feature_names=dataset_feature_names,
        graph_feature_names=graph_feature_names,
        feature_schema_metadata=feature_schema_metadata,
        notes=notes,
    )


def _graph_features(
    session,
    dataset_id: int,
    txids: list[str],
    time_steps: np.ndarray,
    *,
    include_pagerank: bool,
) -> tuple[np.ndarray, list[str]]:
    """Fetch stored edges and compute their as-of-time structural features."""
    rows = session.execute(
        select(TransactionInput.prev_txid, Transaction.txid)
        .join(Transaction, Transaction.id == TransactionInput.transaction_id)
        .where(Transaction.dataset_id == dataset_id)
        .where(TransactionInput.prev_txid.is_not(None))
    ).all()

    return build_temporal_graph_features(
        txids,
        time_steps,
        ((source, target) for source, target in rows),
        include_pagerank=include_pagerank,
    )


def build_temporal_graph_features(
    txids: list[str],
    time_steps: np.ndarray,
    edges: Iterable[tuple[str | None, str | None]],
    *,
    include_pagerank: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Compute each node's graph features from the graph observable at its time.

    All transactions in a time step are treated as available together. Edges
    enter the graph only once both endpoint transactions are known.
    """
    time_steps = np.asarray(time_steps, dtype=np.int32).reshape(-1)
    if len(txids) != len(time_steps):
        raise FeatureError("Transaction IDs and time steps must have matching rows.")
    if len(set(txids)) != len(txids):
        raise FeatureError("Transaction IDs must be unique to build graph features.")

    notes: list[str] = []
    n = len(txids)
    block = np.zeros((n, len(ENGINEERED_FEATURES) - 1), dtype=np.float64)
    position_by_txid = {txid: position for position, txid in enumerate(txids)}
    nodes_by_step: dict[int, list[str]] = defaultdict(list)
    for txid, step in zip(txids, time_steps):
        if step >= 0:
            nodes_by_step[int(step)].append(txid)

    edges_by_step: dict[int, list[tuple[str, str]]] = defaultdict(list)
    excluded_edges = 0
    for source_value, target_value in edges:
        source = str(source_value) if source_value else ""
        target = str(target_value) if target_value else ""
        if not source or not target or source == target:
            continue
        source_position = position_by_txid.get(source)
        target_position = position_by_txid.get(target)
        if source_position is None or target_position is None:
            excluded_edges += 1
            continue
        source_step = int(time_steps[source_position])
        target_step = int(time_steps[target_position])
        if source_step < 0 or target_step < 0:
            excluded_edges += 1
            continue
        available_step = max(source_step, target_step)
        edges_by_step[available_step].append((source, target))

    unknown_time_nodes = int(np.sum(time_steps < 0))
    if unknown_time_nodes:
        notes.append(
            f"Graph features are zero for {unknown_time_nodes:,} rows with unknown time."
        )
    if excluded_edges:
        notes.append(
            f"Excluded {excluded_edges:,} graph edges with missing or unknown-time endpoints."
        )

    graph = nx.DiGraph()
    in_degrees: dict[str, int] = defaultdict(int)
    out_degrees: dict[str, int] = defaultdict(int)
    degrees: dict[str, int] = defaultdict(int)
    neighbours_by_node: dict[str, set[str]] = defaultdict(set)
    steps = sorted(nodes_by_step)
    cumulative_nodes = 0
    pagerank_node_steps = 0
    for step in steps:
        cumulative_nodes += len(nodes_by_step[step])
        pagerank_node_steps += cumulative_nodes
    compute_pagerank = include_pagerank and (
        n <= PAGERANK_NODE_LIMIT
        and pagerank_node_steps <= PAGERANK_CUMULATIVE_NODE_LIMIT
    )
    if not include_pagerank:
        notes.append("PageRank not computed because schema v3 excludes the feature.")
    elif not compute_pagerank:
        notes.append(
            "PageRank omitted for all time steps: graph size or cumulative "
            f"time-step work exceeds the feasibility limits ({PAGERANK_NODE_LIMIT:,} "
            f"rows, {PAGERANK_CUMULATIVE_NODE_LIMIT:,} node-steps)."
        )

    for step in steps:
        current_nodes = nodes_by_step[step]
        graph.add_nodes_from(current_nodes)
        for source, target in edges_by_step.get(step, ()):
            if graph.has_edge(source, target):
                continue
            graph.add_edge(source, target)
            out_degrees[source] += 1
            in_degrees[target] += 1
            degrees[source] += 1
            degrees[target] += 1
            neighbours_by_node[source].add(target)
            neighbours_by_node[target].add(source)

        for txid in current_nodes:
            position = position_by_txid[txid]
            in_degree = in_degrees[txid]
            out_degree = out_degrees[txid]
            neighbours = neighbours_by_node[txid]
            avg_degree = (
                float(np.mean([degrees[node] for node in neighbours]))
                if neighbours
                else 0.0
            )
            block[position, 0] = in_degree
            block[position, 1] = out_degree
            block[position, 2] = in_degree + out_degree
            block[position, 3] = len(neighbours)
            block[position, 4] = avg_degree

        if compute_pagerank and graph.number_of_edges():
            try:
                ranks = nx.pagerank(graph, alpha=0.85, max_iter=100, tol=1.0e-08)
            except nx.PowerIterationFailedConvergence:  # pragma: no cover - defensive
                ranks = {}
                notes.append(
                    f"PageRank did not converge at time step {step}; that step's "
                    "centrality feature is zero."
                )
            for txid in current_nodes:
                block[position_by_txid[txid], 5] = float(ranks.get(txid, 0.0))

    if not edges_by_step:
        notes.append("No eligible stored transaction edges; graph features are zero.")

    return block, notes
