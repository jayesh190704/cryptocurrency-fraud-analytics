"""Training + metric tests for v3 features and temporal evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml import training as T
from app.ml.evaluation import classification_metrics, curve_points
from app.ml.features import (
    FEATURE_SCHEMA_VERSION,
    GRAPH_AVAILABILITY_POLICY,
    FeatureSet,
    build_feature_set,
)
from app.ml.provenance import SCHEMA_V3_FEATURE_NAMES, build_feature_schema, feature_schema_fingerprint
from app.services.fraud_service import (
    FraudServiceError,
    _align_columns,
    _validate_feature_schema,
)
from app.services import dataset_service

SUPERVISED = [
    T.ALGORITHM_LOGISTIC,
    T.ALGORITHM_RANDOM_FOREST,
    T.ALGORITHM_GRADIENT_BOOSTING,
]
# Small estimators keep the suite fast without changing the code paths.
FAST = {
    T.ALGORITHM_RANDOM_FOREST: {"n_estimators": 30},
    T.ALGORITHM_GRADIENT_BOOSTING: {"n_estimators": 30},
    T.ALGORITHM_ISOLATION_FOREST: {"n_estimators": 30},
}


@pytest.fixture()
def feature_set(app, synthetic_import):
    return build_feature_set(dataset_service.get_import(synthetic_import))


@pytest.mark.parametrize("algorithm", SUPERVISED)
def test_supervised_training_produces_valid_metrics(feature_set, algorithm):
    result = T.train(feature_set, algorithm, hyperparameters=FAST.get(algorithm, {}))

    metrics = result.metrics
    assert result.is_supervised is True
    assert result.score_mode == "proba"
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    matrix = metrics["confusion_matrix"]
    assert len(matrix) == 2 and len(matrix[0]) == 2
    assert metrics["roc_auc"] is not None

    labelled = int(feature_set.labelled_mask.sum())
    assert result.train_rows + result.validation_rows + result.test_rows == labelled
    assert result.train_rows > result.test_rows


def test_split_is_stratified(feature_set):
    result = T.train(
        feature_set,
        T.ALGORITHM_RANDOM_FOREST,
        hyperparameters=FAST[T.ALGORITHM_RANDOM_FOREST],
        split_strategy="stratified",
    )

    assert result.class_distribution["train"]["illicit"] > 0
    assert result.class_distribution["train"]["licit"] > 0
    assert result.class_distribution["test"]["illicit"] > 0
    assert result.class_distribution["test"]["licit"] > 0


def test_curves_are_paired(feature_set):
    result = T.train(feature_set, T.ALGORITHM_LOGISTIC)

    roc = result.metrics["roc_curve"]
    pr = result.metrics["pr_curve"]
    assert len(roc["x"]) == len(roc["y"]) > 0
    assert len(pr["x"]) == len(pr["y"]) > 0


def test_isolation_forest_is_unsupervised(feature_set):
    result = T.train(
        feature_set,
        T.ALGORITHM_ISOLATION_FOREST,
        hyperparameters=FAST[T.ALGORITHM_ISOLATION_FOREST],
        split_strategy="stratified",
    )

    assert result.is_supervised is False
    assert result.score_mode == "anomaly"
    assert result.test_rows == 0
    assert result.metrics["split"]["strategy"] == "in_sample"
    assert result.metrics.get("roc_auc") is None
    assert 0.0 <= result.metrics["flagged_ratio"] <= 1.0
    assert result.metrics.get("labelled_overlap") is not None


def test_unknown_algorithm_raises(feature_set):
    with pytest.raises(T.TrainingError):
        T.train(feature_set, "not-a-model")


def test_invalid_test_size_raises(feature_set):
    with pytest.raises(T.TrainingError):
        T.train(feature_set, T.ALGORITHM_LOGISTIC, test_size=0.95)


def test_score_records_supervised_range(feature_set):
    result = T.train(feature_set, T.ALGORITHM_LOGISTIC)
    scores = T.score_records(result.pipeline, feature_set.matrix[:5])

    assert scores.shape == (5,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_score_records_anomaly_range(feature_set):
    result = T.train(feature_set, T.ALGORITHM_ISOLATION_FOREST, hyperparameters=FAST[T.ALGORITHM_ISOLATION_FOREST])
    scores = T.score_records(
        result.pipeline,
        feature_set.matrix[:5],
        score_mode="anomaly",
        score_range=result.score_range,
    )

    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_temporal_split_is_supported(feature_set):
    result = T.train(
        feature_set,
        T.ALGORITHM_LOGISTIC,
        test_size=0.3,
        hyperparameters={"C": 1.0, "max_iter": 1000},
        split_strategy="temporal",
    )
    assert result.train_rows > 0
    assert result.test_rows > 0
    assert result.validation_rows > 0
    assert result.metrics["split"]["train"]["time_step_max"] < result.metrics["split"]["validation"]["time_step_min"]
    assert result.metrics["split"]["validation"]["time_step_max"] < result.metrics["split"]["test"]["time_step_min"]
    assert result.metrics["validation"]["rows"] == result.validation_rows


def _balanced_temporal_feature_set():
    time_steps = np.repeat(np.arange(8, dtype=np.int32), 8)
    labels = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8), 8)
    matrix = np.column_stack(
        [
            time_steps,
            time_steps + 10.0,
            np.ones(len(time_steps)),
            np.zeros(len(time_steps)),
            np.arange(len(time_steps)),
        ]
    ).astype(float)
    matrix[0, 1] = np.nan
    names = list(SCHEMA_V3_FEATURE_NAMES)
    return FeatureSet(
        txids=[f"tx-{index}" for index in range(len(time_steps))],
        matrix=matrix,
        labels=labels,
        time_steps=time_steps,
        feature_names=names,
        groups={name: "degree" for name in names},
        feature_schema_metadata=build_feature_schema(
            "test", [], GRAPH_AVAILABILITY_POLICY
        ),
    )


def test_temporal_preprocessing_fits_training_period_only():
    feature_set = _balanced_temporal_feature_set()
    feature_set.matrix[feature_set.time_steps >= 5] = 1000.0
    result = T.train(
        feature_set,
        T.ALGORITHM_LOGISTIC,
        split_strategy="temporal",
        test_size=0.25,
    )

    scaler = result.pipeline.named_steps["scaler"]
    imputer = result.pipeline.named_steps["imputer"]
    assert result.metrics["split"]["train"]["time_step_max"] == 4
    np.testing.assert_allclose(scaler.mean_[:2], [2.0, 12.05])
    np.testing.assert_allclose(imputer.statistics_[:2], [2.0, 12.0])


def test_future_labels_do_not_change_fitted_temporal_model():
    first = _balanced_temporal_feature_set()
    changed = _balanced_temporal_feature_set()
    changed.labels[changed.time_steps >= 5] = 1 - changed.labels[changed.time_steps >= 5]

    first_result = T.train(
        first,
        T.ALGORITHM_LOGISTIC,
        split_strategy="temporal",
        test_size=0.25,
    )
    changed_result = T.train(
        changed,
        T.ALGORITHM_LOGISTIC,
        split_strategy="temporal",
        test_size=0.25,
    )

    np.testing.assert_allclose(
        first_result.pipeline.named_steps["classifier"].coef_,
        changed_result.pipeline.named_steps["classifier"].coef_,
    )
    assert first_result.split_metadata == changed_result.split_metadata


def test_temporal_supervised_split_excludes_unknown_time_rows():
    feature_set = _balanced_temporal_feature_set()
    feature_set.txids.extend(f"unknown-time-{i}" for i in range(8))
    feature_set.matrix = np.vstack([feature_set.matrix, np.full((8, 5), 99.0)])
    feature_set.labels = np.concatenate(
        [feature_set.labels, np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)]
    )
    feature_set.time_steps = np.concatenate(
        [feature_set.time_steps, np.full(8, -1, dtype=np.int32)]
    )
    feature_set.__post_init__()

    result = T.train(
        feature_set,
        T.ALGORITHM_LOGISTIC,
        split_strategy="temporal",
        test_size=0.25,
    )

    assert result.train_rows + result.validation_rows + result.test_rows == 64
    assert result.split_metadata["excluded_unknown_time_rows"] == 8
    assert result.pipeline.named_steps["scaler"].mean_[0] < 10


def test_isolation_forest_temporal_fit_uses_only_early_rows():
    result = T.train(
        _balanced_temporal_feature_set(),
        T.ALGORITHM_ISOLATION_FOREST,
        hyperparameters=FAST[T.ALGORITHM_ISOLATION_FOREST],
        split_strategy="temporal",
        test_size=0.25,
    )

    assert result.train_rows + result.validation_rows + result.test_rows == 64
    assert result.metrics["split"]["train"]["time_step_max"] < result.metrics["split"]["validation"]["time_step_min"]
    assert result.metrics["split"]["validation"]["time_step_max"] < result.metrics["split"]["test"]["time_step_min"]
    assert result.metrics["labelled_overlap"]["illicit_records"] > 0


def test_temporal_split_fails_when_classes_cannot_be_preserved():
    time_steps = np.repeat(np.arange(6, dtype=np.int32), 4)
    labels = np.repeat(np.array([0, 0, 1, 1, 0, 0], dtype=np.int8), 4)

    with pytest.raises(T.TrainingError, match="both classes"):
        T._temporal_split(
            np.ones((len(labels), 1)),
            labels,
            time_steps,
            test_size=0.25,
        )


def test_model_artifacts_require_matching_feature_schema():
    schema = build_feature_schema("test", [], GRAPH_AVAILABILITY_POLICY)
    bundle = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema": schema,
        "feature_schema_fingerprint": feature_schema_fingerprint(schema),
        "feature_names": list(SCHEMA_V3_FEATURE_NAMES),
    }
    _validate_feature_schema(bundle)

    with pytest.raises(FraudServiceError, match="incompatible feature schema"):
        _validate_feature_schema({**bundle, "feature_schema_version": FEATURE_SCHEMA_VERSION - 1})
    with pytest.raises(FraudServiceError, match="incompatible feature schema"):
        _validate_feature_schema({})
    with pytest.raises(FraudServiceError, match="incompatible feature schema"):
        _validate_feature_schema({**bundle, "feature_schema_fingerprint": "wrong"})
    incomplete_schema = dict(schema)
    incomplete_schema.pop("excluded_feature_reasons")
    with pytest.raises(FraudServiceError, match="incompatible feature schema"):
        _validate_feature_schema(
            {
                **bundle,
                "feature_schema": incomplete_schema,
                "feature_schema_fingerprint": feature_schema_fingerprint(incomplete_schema),
            }
        )


def test_single_class_is_rejected():
    rng = np.random.default_rng(0)
    feature_set = FeatureSet(
        txids=[f"t{i}" for i in range(30)],
        matrix=rng.normal(size=(30, 5)),
        labels=np.zeros(30, dtype=np.int8),
        time_steps=np.zeros(30, dtype=np.int32),
        feature_names=list(SCHEMA_V3_FEATURE_NAMES),
        groups={name: "degree" for name in SCHEMA_V3_FEATURE_NAMES},
        feature_schema_metadata=build_feature_schema(
            "test", [], GRAPH_AVAILABILITY_POLICY
        ),
    )
    with pytest.raises(T.TrainingError):
        T.train(feature_set, T.ALGORITHM_LOGISTIC)


def test_too_few_labelled_rows_is_rejected():
    rng = np.random.default_rng(0)
    feature_set = FeatureSet(
        txids=[f"t{i}" for i in range(6)],
        matrix=rng.normal(size=(6, 5)),
        labels=np.array([0, 1, 0, 1, 0, 1], dtype=np.int8),
        time_steps=np.zeros(6, dtype=np.int32),
        feature_names=list(SCHEMA_V3_FEATURE_NAMES),
        groups={name: "degree" for name in SCHEMA_V3_FEATURE_NAMES},
        feature_schema_metadata=build_feature_schema(
            "test", [], GRAPH_AVAILABILITY_POLICY
        ),
    )
    with pytest.raises(T.TrainingError):
        T.train(feature_set, T.ALGORITHM_RANDOM_FOREST)


def test_training_rejects_unknown_feature_names():
    feature_set = _balanced_temporal_feature_set()
    feature_set.feature_names[-1] = "uploaded_future_field"

    with pytest.raises(T.TrainingError, match="ordered schema v3 allowlist"):
        T.train(feature_set, T.ALGORITHM_LOGISTIC, split_strategy="temporal")


def test_training_rejects_schema_v2_without_fallback():
    feature_set = _balanced_temporal_feature_set()
    feature_set.feature_schema_version = 2

    with pytest.raises(T.TrainingError, match="requires feature schema v3"):
        T.train(feature_set, T.ALGORITHM_LOGISTIC, split_strategy="temporal")


def test_training_reports_schema_and_split_intent():
    result = T.train(
        _balanced_temporal_feature_set(),
        T.ALGORITHM_LOGISTIC,
        test_size=0.25,
    )

    assert result.feature_schema_version == 3
    assert result.metrics["feature_schema_version"] == 3
    assert result.metrics["feature_schema"]["ordered_feature_names"] == list(
        SCHEMA_V3_FEATURE_NAMES
    )
    assert result.metrics["feature_schema"]["approved_raw_feature_count"] == 0
    assert "Chronological evaluation" in result.metrics["evaluation_intent"]


def test_training_requires_varying_approved_features():
    feature_set = _balanced_temporal_feature_set()
    feature_set.matrix[:] = 0.0

    with pytest.raises(T.TrainingError, match="no varying approved features"):
        T.train(feature_set, T.ALGORITHM_LOGISTIC, split_strategy="stratified")


@pytest.mark.parametrize("algorithm", SUPERVISED)
def test_supported_algorithms_fit_temporal_schema_v3(algorithm):
    result = T.train(
        _balanced_temporal_feature_set(),
        algorithm,
        test_size=0.25,
        hyperparameters=FAST.get(algorithm, {}),
        split_strategy="temporal",
    )

    assert result.feature_names == list(SCHEMA_V3_FEATURE_NAMES)
    assert result.metrics["split"]["strategy"] == "temporal"
    assert result.train_rows > result.test_rows


def test_prediction_requires_exact_approved_feature_order():
    names = list(SCHEMA_V3_FEATURE_NAMES)
    assert _align_columns(names, names) == list(range(5))
    with pytest.raises(FraudServiceError, match="ordered schema v3 allowlist"):
        _align_columns(names, list(reversed(names)))


# ---------------------------------------------------------------------------
# Metric helper
# ---------------------------------------------------------------------------
def test_classification_metrics_exact_values():
    metrics = classification_metrics(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 0, 1, 1],
        y_score=[0.1, 0.2, 0.8, 0.9],
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["support"] == {"illicit": 2, "licit": 2}


def test_single_class_metrics_have_no_roc():
    metrics = classification_metrics(y_true=[0, 0, 0], y_pred=[0, 1, 0], y_score=[0.1, 0.6, 0.2])

    assert metrics["roc_auc"] is None
    assert metrics["roc_curve"] == {"x": [], "y": []}


def test_curve_points_downsample():
    x = list(range(200))
    y = list(range(200))
    points = curve_points(x, y, max_points=25)

    assert len(points["x"]) <= 25
    assert len(points["x"]) == len(points["y"])
