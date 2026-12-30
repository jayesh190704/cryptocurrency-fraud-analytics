"""Classifier training and benchmarking.

Supports the four algorithms named in the project brief:

* ``logistic_regression``   — linear, interpretable baseline
* ``random_forest``         — bagged trees
* ``gradient_boosting``     — boosted trees
* ``isolation_forest``      — unsupervised anomaly detection (no labels)

Supervised models are fitted on the *labelled* rows only; ``unknown`` rows are
held out of both training and evaluation so the reported metrics are honest.
Class imbalance is handled with balanced class / sample weights (training-only),
never by touching the test split.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from app.ml.evaluation import classification_metrics
from app.ml.features import (
    FEATURE_SCHEMA_VERSION,
    GRAPH_AVAILABILITY_POLICY,
    LABEL_ILLICIT_INT,
    LABEL_LICIT_INT,
    FeatureSet,
)
from app.ml.provenance import (
    SCHEMA_V3_FEATURE_NAMES,
    feature_schema_fingerprint,
    is_compatible_schema_v3,
)

ALGORITHM_LOGISTIC = "logistic_regression"
ALGORITHM_RANDOM_FOREST = "random_forest"
ALGORITHM_GRADIENT_BOOSTING = "gradient_boosting"
ALGORITHM_ISOLATION_FOREST = "isolation_forest"

ALGORITHMS: dict[str, str] = {
    ALGORITHM_LOGISTIC: "Logistic Regression",
    ALGORITHM_RANDOM_FOREST: "Random Forest",
    ALGORITHM_GRADIENT_BOOSTING: "Gradient Boosting",
    ALGORITHM_ISOLATION_FOREST: "Isolation Forest (unsupervised)",
}
SUPERVISED_ALGORITHMS = {
    ALGORITHM_LOGISTIC,
    ALGORITHM_RANDOM_FOREST,
    ALGORITHM_GRADIENT_BOOSTING,
}

DEFAULT_HYPERPARAMETERS: dict[str, dict] = {
    ALGORITHM_LOGISTIC: {"C": 1.0, "max_iter": 1000},
    ALGORITHM_RANDOM_FOREST: {"n_estimators": 300, "min_samples_leaf": 1},
    ALGORITHM_GRADIENT_BOOSTING: {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
    ALGORITHM_ISOLATION_FOREST: {"n_estimators": 200, "contamination": 0.1},
}

DEFAULT_TEST_SIZE = 0.3
DEFAULT_VALIDATION_SIZE = 0.15
DEFAULT_RANDOM_STATE = 42
MAX_IMPORTANCE_ROWS = 25


class TrainingError(Exception):
    """Raised when a model cannot be trained from the supplied data."""


@dataclass
class TrainedModel:
    """A fitted pipeline together with its measured performance."""

    algorithm: str
    display_name: str
    is_supervised: bool
    pipeline: Pipeline
    feature_names: list[str]
    groups: dict[str, str]
    metrics: dict
    train_seconds: float
    test_seconds: float
    predict_seconds: float
    train_rows: int
    test_rows: int
    class_distribution: dict
    feature_importance: list[dict] = field(default_factory=list)
    hyperparameters: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    score_mode: str = "proba"  # "proba" (supervised) | "anomaly" (isolation forest)
    score_range: tuple[float, float] | None = None
    validation_rows: int = 0
    validation_metrics: dict | None = None
    split_metadata: dict = field(default_factory=dict)
    feature_schema_version: int = FEATURE_SCHEMA_VERSION
    feature_schema_metadata: dict = field(default_factory=dict)
    feature_schema_fingerprint: str = ""


def train(
    feature_set: FeatureSet,
    algorithm: str,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    hyperparameters: dict | None = None,
    split_strategy: str = "temporal",
) -> TrainedModel:
    """Fit ``algorithm`` on ``feature_set`` and measure it on a held-out split."""
    if algorithm not in ALGORITHMS:
        raise TrainingError(
            f"Unknown algorithm '{algorithm}'. Choose one of: {', '.join(sorted(ALGORITHMS))}."
        )
    if not 0.05 <= test_size <= 0.6:
        raise TrainingError("test_size must be between 0.05 and 0.6.")

    if feature_set.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise TrainingError(
            "Training requires feature schema v3; legacy or unversioned feature sets "
            "must be explicitly rebuilt."
        )
    if tuple(feature_set.feature_names) != SCHEMA_V3_FEATURE_NAMES:
        raise TrainingError(
            "Training features do not match the ordered schema v3 allowlist."
        )
    schema = feature_set.feature_schema_metadata
    if not is_compatible_schema_v3(schema):
        raise TrainingError(
            "Schema v3 provenance metadata is missing or incompatible; training was rejected."
        )
    if feature_set.matrix.ndim != 2 or feature_set.matrix.shape[1] != len(SCHEMA_V3_FEATURE_NAMES):
        raise TrainingError("The schema v3 feature matrix has an incompatible shape.")

    params = {**DEFAULT_HYPERPARAMETERS[algorithm], **(hyperparameters or {})}
    if split_strategy not in {"stratified", "temporal"}:
        raise TrainingError("split_strategy must be 'stratified' or 'temporal'.")
    if algorithm in SUPERVISED_ALGORITHMS:
        trained = _train_supervised(
            feature_set,
            algorithm,
            params,
            test_size,
            random_state,
            split_strategy,
            feature_set.feature_schema_version,
        )
    else:
        trained = _train_isolation_forest(
            feature_set,
            algorithm,
            params,
            random_state,
            test_size,
            split_strategy,
        )
    trained.feature_schema_metadata = dict(schema)
    trained.feature_schema_fingerprint = feature_schema_fingerprint(schema)
    trained.metrics["feature_schema_version"] = FEATURE_SCHEMA_VERSION
    trained.metrics["feature_schema"] = dict(schema)
    trained.metrics["feature_schema_fingerprint"] = trained.feature_schema_fingerprint
    if algorithm == ALGORITHM_ISOLATION_FOREST:
        trained.metrics["evaluation_intent"] = (
            "Unsupervised anomaly scores; labels are informational only and do not "
            "produce supervised evaluation metrics."
        )
    else:
        trained.metrics["evaluation_intent"] = (
            "Chronological evaluation; later time steps are held out. Feature provenance "
            "still determines whether this represents a valid real-time deployment."
            if split_strategy == "temporal"
            else "Random stratified evaluation; this is not a temporal or real-time validity estimate."
        )
    trained.notes.append(schema["provenance_warning"])
    return trained


# ---------------------------------------------------------------------------
# Supervised path
# ---------------------------------------------------------------------------
def _train_supervised(
    feature_set: FeatureSet,
    algorithm: str,
    params: dict,
    test_size: float,
    random_state: int,
    split_strategy: str,
    feature_schema_version: int,
) -> TrainedModel:
    mask = feature_set.labelled_mask
    X = feature_set.matrix[mask]
    y = feature_set.labels[mask].astype(int)
    time_steps = feature_set.time_steps[mask]
    excluded_unknown_time = 0
    if split_strategy == "temporal":
        known_time = time_steps >= 0
        excluded_unknown_time = int(np.sum(~known_time))
        X, y, time_steps = X[known_time], y[known_time], time_steps[known_time]

    if X.shape[0] < 10:
        raise TrainingError(
            "Not enough labelled rows to train (need at least 10 illicit/licit records)."
        )
    if np.unique(y).size < 2:
        raise TrainingError(
            "The labelled data contains only one class; a supervised model cannot be trained."
        )

    validation_metrics = None
    validation_rows = 0
    if split_strategy == "temporal":
        (
            X_train,
            X_validation,
            X_test,
            y_train,
            y_validation,
            y_test,
            split_metadata,
        ) = _temporal_split(
            X,
            y,
            time_steps,
            test_size=test_size,
        )
        split_metadata["excluded_unknown_time_rows"] = excluded_unknown_time
        split_metadata["prediction_policy"] = GRAPH_AVAILABILITY_POLICY
        if X_train.shape[0] < 10:
            raise TrainingError(
                "The temporal training partition has fewer than 10 eligible labelled rows."
            )
        notes_split = (
            "Temporal split: training uses earlier time steps, validation uses later "
            "steps, and the final test uses the latest steps. Validation and test "
            "observations are not used to fit the pipeline."
        )
        if excluded_unknown_time:
            notes_split += (
                f" Excluded {excluded_unknown_time} labelled rows with unknown time "
                "from temporal evaluation."
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        notes_split = (
            "Random stratified held-out split; it does not measure temporal or "
            "real-time validity."
        )
        X_validation = np.empty((0, X.shape[1]), dtype=X.dtype)
        y_validation = np.empty(0, dtype=y.dtype)
        split_metadata = {
            "strategy": "stratified",
            "train": {"rows": int(X_train.shape[0])},
            "validation": {"rows": 0},
            "test": {"rows": int(X_test.shape[0])},
            "validation_policy": "No separate temporal validation partition was requested.",
        }

    _require_usable_training_features(X_train)
    estimator = _build_estimator(algorithm, params, random_state)
    pipeline = _wrap(estimator)

    notes: list[str] = [
        f"Trained on {X_train.shape[0]} labelled rows; evaluated on {X_test.shape[0]} "
        f"held-out rows ({notes_split}).",
        "Unlabelled 'unknown' records were excluded from training and evaluation.",
    ]

    started = time.perf_counter()
    if algorithm == ALGORITHM_GRADIENT_BOOSTING:
        sample_weight = compute_sample_weight("balanced", y_train)
        pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weight)
        notes.append("Class imbalance handled with balanced sample weights on the training split.")
    else:
        pipeline.fit(X_train, y_train)
        notes.append("Class imbalance handled with class_weight='balanced'.")
    train_seconds = time.perf_counter() - started

    if X_validation.shape[0]:
        validation_started = time.perf_counter()
        y_validation_pred = pipeline.predict(X_validation)
        y_validation_score = pipeline.predict_proba(X_validation)[:, 1]
        validation_seconds = time.perf_counter() - validation_started
        validation_metrics = classification_metrics(
            y_validation, y_validation_pred, y_validation_score
        )
        validation_rows = int(X_validation.shape[0])

    started = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    test_seconds = time.perf_counter() - started

    started = time.perf_counter()
    y_score = pipeline.predict_proba(X_test)[:, 1]
    predict_seconds = time.perf_counter() - started

    metrics = classification_metrics(y_test, y_pred, y_score)
    metrics["train_seconds"] = round(train_seconds, 4)
    metrics["test_seconds"] = round(test_seconds, 4)
    metrics["predict_seconds"] = round(predict_seconds, 4)
    metrics["split"] = split_metadata
    if validation_metrics is not None:
        metrics["validation"] = {
            "rows": validation_rows,
            "metrics": validation_metrics,
            "predict_seconds": round(validation_seconds, 4),
        }

    return TrainedModel(
        algorithm=algorithm,
        display_name=ALGORITHMS[algorithm],
        is_supervised=True,
        pipeline=pipeline,
        feature_names=list(feature_set.feature_names),
        groups=dict(feature_set.groups),
        metrics=metrics,
        train_seconds=round(train_seconds, 4),
        test_seconds=round(test_seconds, 4),
        predict_seconds=round(predict_seconds, 4),
        train_rows=int(X_train.shape[0]),
        test_rows=int(X_test.shape[0]),
        class_distribution={
            "train": _counts(y_train),
            **({"validation": _counts(y_validation)} if validation_rows else {}),
            "test": _counts(y_test),
        },
        feature_importance=_feature_importance(pipeline, feature_set.feature_names, feature_set.groups),
        hyperparameters=params,
        notes=notes,
        score_mode="proba",
        validation_rows=validation_rows,
        validation_metrics=validation_metrics,
        split_metadata=split_metadata,
        feature_schema_version=feature_schema_version,
    )


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------
def _temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    time_steps: np.ndarray,
    *,
    test_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Split labelled rows into ordered train, validation and final test periods."""
    time_steps = np.asarray(time_steps).reshape(-1)
    if not (len(X) == len(y) == len(time_steps)):
        raise TrainingError("Features, labels and time steps must have matching rows.")

    train_indices, validation_indices, test_indices, split_metadata = _temporal_partition(
        time_steps,
        test_size=test_size,
        validation_size=DEFAULT_VALIDATION_SIZE,
    )
    y_train = y[train_indices]
    y_validation = y[validation_indices]
    y_test = y[test_indices]
    if any(np.unique(part).size < 2 for part in (y_train, y_validation, y_test)):
        raise TrainingError(
            "The chronological train/validation/test partitions do not all contain "
            "both classes. Boundaries are selected by time-step row counts, not labels; "
            "temporal order was not changed. Use more eligible time steps or explicitly "
            "choose stratified evaluation."
        )

    return (
        X[train_indices],
        X[validation_indices],
        X[test_indices],
        y_train,
        y_validation,
        y_test,
        split_metadata,
    )


def _temporal_partition(
    time_steps: np.ndarray,
    *,
    test_size: float,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Allocate complete time steps to chronological train/validation/test sets."""
    time_steps = np.asarray(time_steps).reshape(-1)
    if time_steps.size == 0:
        raise TrainingError("Temporal splitting requires rows with known time steps.")
    if np.any(time_steps < 0):
        raise TrainingError(
            "Temporal splitting cannot order rows with unknown or negative time steps."
        )
    if not 0 < validation_size < 1 or test_size + validation_size >= 1:
        raise TrainingError(
            "The temporal validation and test fractions must leave rows for training."
        )

    order = np.argsort(time_steps, kind="stable")
    ordered_steps = time_steps[order]
    boundaries = np.flatnonzero(ordered_steps[:-1] != ordered_steps[1:]) + 1
    if boundaries.size < 2:
        raise TrainingError(
            "Temporal train/validation/test evaluation requires at least three "
            "distinct known time steps."
        )

    total = int(time_steps.size)
    target_sizes = (
        total * (1.0 - validation_size - test_size),
        total * validation_size,
        total * test_size,
    )
    candidates: list[tuple[float, int, int]] = []
    for train_end in boundaries[:-1]:
        for validation_end in boundaries[boundaries > train_end]:
            sizes = (
                int(train_end),
                int(validation_end - train_end),
                int(total - validation_end),
            )
            error = sum(abs(actual - target) for actual, target in zip(sizes, target_sizes))
            candidates.append((error, int(train_end), int(validation_end)))

    _, train_end, validation_end = min(candidates)
    train_indices = order[:train_end]
    validation_indices = order[train_end:validation_end]
    test_indices = order[validation_end:]

    def period(indices: np.ndarray) -> dict:
        selected = time_steps[indices]
        return {
            "rows": int(indices.size),
            "time_step_min": int(np.min(selected)),
            "time_step_max": int(np.max(selected)),
        }

    split_metadata = {
        "strategy": "temporal",
        "validation_fraction": float(validation_size),
        "test_fraction": float(test_size),
        "boundary_policy": (
            "Choose complete-time-step boundaries nearest the requested row fractions "
            "using time steps and row counts only; check class availability afterward."
        ),
        "train": period(train_indices),
        "validation": period(validation_indices),
        "test": period(test_indices),
        "validation_policy": (
            "Validation rows are reported but not used to fit or tune this model; "
            "final metrics are computed on the later test partition."
        ),
    }
    return train_indices, validation_indices, test_indices, split_metadata


# ---------------------------------------------------------------------------
# Unsupervised path
# ---------------------------------------------------------------------------
def _train_isolation_forest(
    feature_set: FeatureSet,
    algorithm: str,
    params: dict,
    random_state: int,
    test_size: float,
    split_strategy: str,
) -> TrainedModel:
    X = feature_set.matrix
    labels = feature_set.labels
    validation_metrics = None
    validation_rows = 0
    score_range: tuple[float, float] | None = None
    if split_strategy == "temporal":
        known_time = feature_set.time_steps >= 0
        excluded_unknown_time = int(np.sum(~known_time))
        X = X[known_time]
        labels = labels[known_time]
        time_steps = feature_set.time_steps[known_time]
        train_indices, validation_indices, test_indices, split_metadata = (
            _temporal_partition(time_steps, test_size=test_size)
        )
        X_train = X[train_indices]
        X_validation = X[validation_indices]
        X_test = X[test_indices]
        _require_usable_training_features(X_train)
        pipeline = _wrap(IsolationForest(random_state=random_state, **params))

        started = time.perf_counter()
        pipeline.fit(X_train)
        train_seconds = time.perf_counter() - started

        started = time.perf_counter()
        train_raw_scores = -pipeline.decision_function(X_train)
        train_score_seconds = time.perf_counter() - started
        started = time.perf_counter()
        raw_test_scores = -pipeline.decision_function(X_test)
        test_seconds = time.perf_counter() - started
        predict_seconds = test_seconds
        lo = float(np.min(train_raw_scores))
        hi = float(np.max(train_raw_scores))
        test_unit = _unit_scale(raw_test_scores, lo, hi)
        score_range = (lo, hi)
        test_rows = int(X_test.shape[0])

        validation_started = time.perf_counter()
        raw_validation_scores = -pipeline.decision_function(X_validation)
        validation_unit = _unit_scale(raw_validation_scores, lo, hi)
        validation_seconds = time.perf_counter() - validation_started
        validation_rows = int(X_validation.shape[0])
        validation_metrics = {
            "rows": validation_rows,
            "flagged": int(np.sum(validation_unit >= 0.5)),
            "flagged_ratio": round(
                float(np.mean(validation_unit >= 0.5)), 6
            ),
            "predict_seconds": round(validation_seconds, 4),
        }
        split_metadata["train_score_seconds"] = round(train_score_seconds, 4)
        split_metadata["excluded_unknown_time_rows"] = excluded_unknown_time
        split_metadata["prediction_policy"] = GRAPH_AVAILABILITY_POLICY
        class_distribution = {
            "illicit": int(np.sum(labels[train_indices] == LABEL_ILLICIT_INT)),
            "licit": int(np.sum(labels[train_indices] == LABEL_LICIT_INT)),
            "unknown": int(np.sum(labels[train_indices] < 0)),
        }
        notes = [
            "Unsupervised method: it is fitted only on the earliest temporal "
            "training partition and does not use labels.",
            "Validation and test scores are scaled using only the training-score range.",
            "A record is reported as an anomaly when its normalised score is >= 0.5.",
        ]
        if excluded_unknown_time:
            notes.append(
                f"Excluded {excluded_unknown_time:,} rows with unknown time from "
                "temporal training and evaluation."
            )
    else:
        X_train = X
        X_test = np.empty((0, X.shape[1]), dtype=X.dtype)
        test_indices = np.empty(0, dtype=int)
        _require_usable_training_features(X_train)
        pipeline = _wrap(IsolationForest(random_state=random_state, **params))

        started = time.perf_counter()
        pipeline.fit(X_train)
        train_seconds = time.perf_counter() - started

        started = time.perf_counter()
        raw_scores = -pipeline.decision_function(X)
        test_seconds = 0.0
        predict_seconds = time.perf_counter() - started
        lo, hi = float(np.min(raw_scores)), float(np.max(raw_scores))
        train_unit = _unit_scale(raw_scores, lo, hi)
        test_unit = train_unit
        test_rows = 0
        score_range = (lo, hi)
        split_metadata = {
            "strategy": "in_sample",
            "train": {"rows": int(X.shape[0])},
            "validation": {"rows": 0},
            "test": {"rows": 0},
            "validation_policy": (
                "All rows were fitted and scored in-sample; this is not a held-out "
                "evaluation."
            ),
        }
        class_distribution = feature_set.class_distribution
        notes = [
            "Unsupervised method: it is fitted on all records without using labels.",
            "A record is reported as an anomaly when its normalised score is >= 0.5.",
        ]

    flagged = int(np.sum(test_unit >= 0.5))
    metrics: dict = {
        "train_seconds": round(train_seconds, 4),
        "test_seconds": round(test_seconds, 4),
        "predict_seconds": round(predict_seconds, 4),
        "flagged": flagged,
        "flagged_ratio": round(flagged / max(1, test_rows or X.shape[0]), 6),
        "score_range": [round(lo, 6), round(hi, 6)],
        "contamination": float(params.get("contamination", 0.1)),
        "split": split_metadata,
    }
    if validation_metrics is not None:
        metrics["validation"] = validation_metrics

    # Informational only: how the flags line up with any stored labels.
    evaluation_labels = labels[test_indices] if split_strategy == "temporal" else labels
    evaluation_scores = test_unit
    labelled = (evaluation_labels == LABEL_ILLICIT_INT) | (
        evaluation_labels == LABEL_LICIT_INT
    )
    if labelled.any():
        illicit = evaluation_labels == LABEL_ILLICIT_INT
        metrics["labelled_overlap"] = {
            "illicit_records": int(np.sum(illicit & labelled)),
            "illicit_flagged": int(np.sum(illicit & labelled & (evaluation_scores >= 0.5))),
            "licit_records": int(np.sum(evaluation_labels == LABEL_LICIT_INT)),
            "licit_flagged": int(
                np.sum(
                    (evaluation_labels == LABEL_LICIT_INT)
                    & (evaluation_scores >= 0.5)
                )
            ),
        }
        notes.append(
            "Label overlap is reported for the scored records only; labels are never "
            "used to fit the model."
        )

    return TrainedModel(
        algorithm=algorithm,
        display_name=ALGORITHMS[algorithm],
        is_supervised=False,
        pipeline=pipeline,
        feature_names=list(feature_set.feature_names),
        groups=dict(feature_set.groups),
        metrics=metrics,
        train_seconds=round(train_seconds, 4),
        test_seconds=round(test_seconds, 4),
        predict_seconds=round(predict_seconds, 4),
        train_rows=int(X_train.shape[0]),
        test_rows=test_rows,
        class_distribution=class_distribution,
        feature_importance=[],
        hyperparameters=params,
        notes=notes,
        score_mode="anomaly",
        score_range=score_range,
        validation_rows=validation_rows,
        validation_metrics=validation_metrics,
        split_metadata=split_metadata,
        feature_schema_version=feature_set.feature_schema_version,
    )


# ---------------------------------------------------------------------------
# Scoring helpers (shared with the prediction service)
# ---------------------------------------------------------------------------
def score_records(
    pipeline: Pipeline,
    X: np.ndarray,
    *,
    score_mode: str = "proba",
    score_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return a [0, 1] "illicit-ness" score for every row of ``X``."""
    X = np.asarray(X, dtype=float)
    if score_mode == "proba":
        return pipeline.predict_proba(X)[:, 1]
    raw = -pipeline.decision_function(X)
    lo, hi = score_range or (float(np.min(raw)), float(np.max(raw)))
    return _unit_scale(raw, lo, hi)


def _unit_scale(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi - lo <= 0:
        return np.zeros_like(values, dtype=float)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _wrap(estimator) -> Pipeline:
    """Common preprocessing: median imputation then standardisation.

    Standardisation is applied for every algorithm: it is required by the linear
    model and *harmless* for the tree models (they are invariant to monotonic
    scaling), and it makes the per-feature attribution a genuine z-score.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def _require_usable_training_features(matrix: np.ndarray) -> None:
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise TrainingError("No approved feature columns are available for training.")
    if matrix.shape[0] == 0:
        raise TrainingError("No eligible rows are available for training.")
    finite_values = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(np.ptp(finite_values, axis=0) > 0):
        raise TrainingError(
            "The training partition has no varying approved features; "
            "schema v3 training requires usable as-of graph data."
        )


def _build_estimator(algorithm: str, params: dict, random_state: int):
    if algorithm == ALGORITHM_LOGISTIC:
        return LogisticRegression(
            class_weight="balanced", random_state=random_state, **params
        )
    if algorithm == ALGORITHM_RANDOM_FOREST:
        return RandomForestClassifier(
            class_weight="balanced_subsample", random_state=random_state, **params
        )
    if algorithm == ALGORITHM_GRADIENT_BOOSTING:
        return GradientBoostingClassifier(random_state=random_state, **params)
    raise TrainingError(f"No estimator builder for '{algorithm}'.")


def _counts(y: np.ndarray) -> dict:
    return {
        "illicit": int(np.sum(y == LABEL_ILLICIT_INT)),
        "licit": int(np.sum(y == LABEL_LICIT_INT)),
    }


def _feature_importance(
    pipeline: Pipeline, feature_names: list[str], groups: dict[str, str]
) -> list[dict]:
    estimator = pipeline.named_steps["classifier"]
    if hasattr(estimator, "coef_"):
        weights = np.abs(np.asarray(estimator.coef_).reshape(-1))
    elif hasattr(estimator, "feature_importances_"):
        weights = np.asarray(estimator.feature_importances_).reshape(-1)
    else:  # pragma: no cover - defensive
        return []

    if weights.size != len(feature_names):
        return []
    total = float(weights.sum()) or 1.0
    order = np.argsort(weights)[::-1][:MAX_IMPORTANCE_ROWS]
    return [
        {
            "feature": feature_names[position],
            "group": groups.get(feature_names[position], "dataset"),
            "importance": round(float(weights[position] / total), 6),
        }
        for position in order
    ]
