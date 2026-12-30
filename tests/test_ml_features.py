"""Feature-engineering tests for the ML layer.

Verifies the matrix is built from the real processed artefact, that the
engineered structural columns are appended, and — importantly — that no label
information leaks into the feature space.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.dataset.feature_store import FeatureStore
from app.ml import features as ml_features
from app.ml.features import (
    ENGINEERED_FEATURES,
    FEATURE_SCHEMA_VERSION,
    LABEL_ILLICIT_INT,
    LABEL_LICIT_INT,
    LABEL_UNKNOWN_INT,
    FeatureError,
    build_feature_set,
    build_temporal_graph_features,
)
from app.services import dataset_service


def _feature_set(synthetic_import):
    return build_feature_set(dataset_service.get_import(synthetic_import))


def test_matrix_shape_matches_manifest(app, synthetic_import):
    feature_set = _feature_set(synthetic_import)

    assert feature_set.n_rows == 200
    assert feature_set.n_features == len(feature_set.feature_names)
    assert feature_set.feature_schema_version == FEATURE_SCHEMA_VERSION == 3
    assert feature_set.n_features == 5
    assert feature_set.feature_names == [
        "in_degree",
        "out_degree",
        "total_degree",
        "unique_neighbours",
        "avg_neighbour_degree",
    ]
    assert feature_set.raw_feature_names == [f"f{index}" for index in range(1, 11)]
    assert feature_set.feature_schema_metadata["approved_raw_feature_count"] == 0
    assert feature_set.feature_schema_metadata["graph_derived_feature_count"] == 5
    assert feature_set.feature_schema_metadata["excluded_feature_count"] == 12
    for name in feature_set.graph_feature_names:
        assert name in feature_set.feature_names


def test_class_distribution_sums_to_rows(app, synthetic_import):
    feature_set = _feature_set(synthetic_import)
    distribution = feature_set.class_distribution

    assert distribution["illicit"] > 0
    assert distribution["licit"] > 0
    assert distribution["unknown"] > 0
    assert distribution["illicit"] + distribution["licit"] + distribution["unknown"] == 200


def test_labelled_mask_excludes_unknown(app, synthetic_import):
    feature_set = _feature_set(synthetic_import)
    labelled = feature_set.labelled_mask

    assert labelled.sum() == feature_set.class_distribution["illicit"] + feature_set.class_distribution["licit"]
    assert not set(np.unique(feature_set.labels[labelled]).tolist()) - {
        LABEL_ILLICIT_INT,
        LABEL_LICIT_INT,
    }
    # Unknown rows carry the sentinel value.
    assert (feature_set.labels == LABEL_UNKNOWN_INT).any()


def test_lookup_helpers(app, synthetic_import):
    feature_set = _feature_set(synthetic_import)
    txid = feature_set.txids[0]

    assert feature_set.index_of(txid) == 0
    assert feature_set.index_of("does-not-exist") is None
    assert feature_set.row(txid).shape == (1, feature_set.n_features)
    assert feature_set.row("does-not-exist") is None
    assert feature_set.time_steps[0] >= 0
    assert feature_set.value(txid, "time_step") is None
    assert feature_set.value(txid, "nope") is None


def test_labels_never_become_features(app, synthetic_import):
    """The leakage rule: engineered names must not encode a label."""
    for name in ENGINEERED_FEATURES:
        assert "label" not in name.lower()
        assert "class" not in name.lower()


def test_graph_features_are_populated(app, synthetic_import):
    """The synthetic fixture plants edges, so degree features are non-zero."""
    feature_set = _feature_set(synthetic_import)
    out_column = feature_set.feature_names.index("out_degree")
    in_column = feature_set.feature_names.index("in_degree")
    total = feature_set.matrix[:, out_column].sum() + feature_set.matrix[:, in_column].sum()

    assert total > 0


def test_future_edges_do_not_change_historical_graph_features():
    txids = ["early-source", "early-target", "future-target"]
    time_steps = np.array([0, 0, 1], dtype=np.int32)

    historical, _ = build_temporal_graph_features(
        txids, time_steps, [("early-source", "early-target")]
    )
    with_future_edge, _ = build_temporal_graph_features(
        txids,
        time_steps,
        [
            ("early-source", "early-target"),
            ("early-target", "future-target"),
        ],
    )

    np.testing.assert_array_equal(with_future_edge[:2], historical[:2])
    assert with_future_edge[2, 0] == 1
    assert with_future_edge[1, 1] == 0


def test_unknown_time_and_unseen_nodes_are_excluded():
    txids = ["known", "later", "unknown-time"]
    time_steps = np.array([0, 1, -1], dtype=np.int32)

    features, notes = build_temporal_graph_features(
        txids,
        time_steps,
        [
            ("known", "later"),
            ("later", "unknown-time"),
            ("not-in-dataset", "known"),
        ],
    )

    assert features[1, 0] == 1
    np.testing.assert_array_equal(features[2], np.zeros(features.shape[1]))
    assert any("unknown-time endpoints" in note for note in notes)
    assert any("unknown time" in note for note in notes)


def test_temporal_graph_features_are_repeatable():
    txids = ["a", "b", "c"]
    time_steps = np.array([0, 1, 2], dtype=np.int32)
    edges = [("a", "b"), ("b", "c")]

    first, _ = build_temporal_graph_features(txids, time_steps, edges)
    second, _ = build_temporal_graph_features(txids, time_steps, edges)

    np.testing.assert_array_equal(first, second)


def test_missing_artefact_raises(app):
    record = dataset_service.register_import("no-artifact", dataset_service.SOURCE_SYNTHETIC)
    with pytest.raises(FeatureError):
        build_feature_set(record)


def test_legacy_schema_v2_is_explicit_and_unchanged(app, synthetic_import):
    record = dataset_service.get_import(synthetic_import)
    legacy = build_feature_set(record, schema_version=2)

    assert legacy.feature_schema_version == 2
    assert legacy.n_features == 10 + len(ENGINEERED_FEATURES)
    assert legacy.feature_names[:10] == [f"f{index}" for index in range(1, 11)]


def test_v3_assembly_excludes_raw_columns_and_time_step(monkeypatch):
    class Batch:
        txids = np.array(["tx-a", "tx-b"])
        matrix = np.full((2, 165), 999.0)
        feature_names = [f"f{index}" for index in range(1, 166)]
        time_steps = np.array([1, 2], dtype=np.int32)
        labels = np.array([0, 1], dtype=np.int8)

        def __len__(self):
            return len(self.txids)

    graph = np.zeros((2, len(ENGINEERED_FEATURES) - 1), dtype=np.float64)
    graph[:, 0] = [1, 2]
    graph[:, 1] = [2, 3]
    monkeypatch.setattr(FeatureStore, "read", lambda self: Batch())
    monkeypatch.setattr(
        ml_features,
        "_graph_features",
        lambda session, dataset_id, txids, time_steps, **kwargs: (graph, []),
    )
    record = SimpleNamespace(
        processed_dir="unused",
        id=1,
        name="elliptic-fixture",
        source="elliptic",
        is_synthetic=False,
    )

    built = build_feature_set(record, session=object())

    assert built.feature_names == [
        "in_degree",
        "out_degree",
        "total_degree",
        "unique_neighbours",
        "avg_neighbour_degree",
    ]
    np.testing.assert_array_equal(built.matrix, graph[:, :5])
    assert not np.any(built.matrix == 999.0)
    assert "time_step" not in built.feature_names
    assert built.feature_schema_metadata["approved_raw_feature_count"] == 0
    assert built.feature_schema_metadata["excluded_feature_count"] == 167

    legacy = build_feature_set(record, session=object(), schema_version=2)
    assert legacy.feature_schema_version == 2
    assert legacy.feature_names == [*Batch.feature_names, *ENGINEERED_FEATURES]
    assert legacy.matrix.shape == (2, 165 + len(ENGINEERED_FEATURES))
    np.testing.assert_array_equal(legacy.matrix[:, :165], Batch.matrix)
