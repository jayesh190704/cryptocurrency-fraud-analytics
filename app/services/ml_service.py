"""Model training and registry service.

Business layer behind the *Model Evaluation* page and its JSON API.  It

1. resolves which dataset to train on,
2. builds the feature matrix via :mod:`app.ml.features`,
3. delegates fitting/measurement to :mod:`app.ml.training`,
4. persists the artefact (joblib) and a database ``MLModelVersion`` row, and
5. exposes the registry / comparison data the evaluation page renders.

Nothing here writes a metric by hand: every number comes from a real fit on a
real held-out split.
"""

from __future__ import annotations

import logging
from pathlib import Path

from flask import current_app
from sqlalchemy import select

from app.dataset.feature_store import FeatureStore
from app.extensions import db
from app.ml import features as ml_features
from app.ml import store as ml_store
from app.ml import training as ml_training
from app.ml.features import FeatureError
from app.ml.training import ALGORITHMS, TrainingError
from app.models.base import utcnow
from app.models.audit_log import ACTION_MODEL_ACTIVATE, ACTION_MODEL_TRAIN, STATUS_SUCCESS
from app.models.fraud_detection import MLModelVersion
from app.services import dataset_service

logger = logging.getLogger(__name__)

MODEL_NAME = "fraud-classifier"
DEFAULT_ALGORITHM = ml_training.ALGORITHM_RANDOM_FOREST

DISCLAIMER = (
    "Model metrics describe statistical performance on a held-out split of the "
    "chosen dataset. Stratified results are not temporal validity estimates. A high "
    "score does not establish that any particular record or address is fraudulent."
)


class MLServiceError(Exception):
    """Raised when a training request cannot be satisfied."""


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(payload: dict, *, user=None) -> dict:
    """Train one model, persist it and register it.  Returns the API payload."""
    if not isinstance(payload, dict):
        raise MLServiceError("A JSON object body is required.")

    algorithm = str(payload.get("algorithm") or DEFAULT_ALGORITHM).strip().lower()
    if algorithm not in ALGORITHMS:
        raise MLServiceError(
            f"Unknown algorithm '{algorithm}'. Choose one of: {', '.join(sorted(ALGORITHMS))}."
        )

    import_record = _resolve_dataset(payload)
    if import_record is None:
        raise MLServiceError(
            "No imported dataset is available to train on. Import a dataset first."
        )

    try:
        test_size = float(payload.get("test_size", ml_training.DEFAULT_TEST_SIZE))
    except (TypeError, ValueError) as exc:
        raise MLServiceError("test_size must be a number.") from exc

    split_strategy = str(payload.get("split_strategy") or "temporal").strip().lower()

    hyperparameters = payload.get("hyperparameters") or {}
    if not isinstance(hyperparameters, dict):
        raise MLServiceError("hyperparameters must be an object.")
    activate = payload.get("activate", False)
    if not isinstance(activate, bool):
        raise MLServiceError("activate must be a boolean.")

    try:
        feature_set = ml_features.build_feature_set(import_record)
    except FeatureError as exc:
        raise MLServiceError(str(exc)) from exc

    try:
        trained = ml_training.train(
            feature_set,
            algorithm,
            test_size=test_size,
            hyperparameters=hyperparameters,
            split_strategy=split_strategy,
        )
    except TrainingError as exc:
        raise MLServiceError(str(exc)) from exc

    trained.metrics["feature_schema_version"] = trained.feature_schema_version
    version = f"{algorithm}-v{_next_version_index(algorithm)}"
    directory = ml_store.model_dir(current_app.config["TRAINED_MODELS_DIR"], MODEL_NAME, version)
    bundle = {
        "algorithm": algorithm,
        "pipeline": trained.pipeline,
        "feature_names": trained.feature_names,
        "groups": trained.groups,
        "score_mode": trained.score_mode,
        "score_range": trained.score_range,
        "hyperparameters": trained.hyperparameters,
        "feature_schema_version": trained.feature_schema_version,
        "feature_schema": trained.feature_schema_metadata,
        "feature_schema_fingerprint": trained.feature_schema_fingerprint,
    }
    artifact_path = ml_store.save_bundle(directory, bundle)
    ml_store.write_metadata(
        directory,
        {
            "name": MODEL_NAME,
            "version": version,
            "algorithm": algorithm,
            "dataset": import_record.name,
            "dataset_id": import_record.id,
            "trained_at": utcnow().isoformat(),
            "feature_count": len(trained.feature_names),
            "feature_schema_version": trained.feature_schema_version,
            "feature_schema": trained.feature_schema_metadata,
            "feature_schema_fingerprint": trained.feature_schema_fingerprint,
            "approved_raw_feature_count": trained.feature_schema_metadata[
                "approved_raw_feature_count"
            ],
            "graph_derived_feature_count": trained.feature_schema_metadata[
                "graph_derived_feature_count"
            ],
            "excluded_feature_count": trained.feature_schema_metadata[
                "excluded_feature_count"
            ],
            "excluded_feature_reasons": trained.feature_schema_metadata[
                "excluded_feature_reasons"
            ],
            "feature_notes": feature_set.notes,
            "metrics": trained.metrics,
        },
    )

    if activate:
        _deactivate_all()

    record = MLModelVersion(
        name=MODEL_NAME,
        version=version,
        algorithm=algorithm,
        dataset_id=import_record.id,
        trained_at=utcnow(),
        training_rows=trained.train_rows,
        test_rows=trained.test_rows,
        feature_count=len(trained.feature_names),
        feature_names=trained.feature_names,
        hyperparameters=trained.hyperparameters,
        metrics=trained.metrics,
        artifact_path=str(artifact_path),
        is_active=activate,
        notes=" \n".join(trained.notes),
    )
    db.session.add(record)
    db.session.commit()

    _audit(
        ACTION_MODEL_TRAIN,
        user,
        target=version,
        details=(
            f"algorithm={algorithm} dataset={import_record.name} "
            f"rows={trained.train_rows} features={len(trained.feature_names)} "
            f"f1={trained.metrics.get('f1')}"
        ),
    )

    payload_out = model_payload(record)
    payload_out["training_notes"] = trained.notes
    payload_out["feature_set_notes"] = feature_set.notes
    payload_out["feature_groups"] = _group_summary(trained.feature_names, trained.groups)
    payload_out["feature_schema"] = trained.feature_schema_metadata
    payload_out["feature_schema_fingerprint"] = trained.feature_schema_fingerprint
    payload_out["split_strategy"] = trained.split_metadata.get("strategy")
    payload_out["disclaimer"] = DISCLAIMER
    return payload_out


def _resolve_dataset(payload: dict):
    dataset_id = payload.get("dataset_id")
    if dataset_id in (None, "", "latest"):
        return dataset_service.latest_usable_import()
    record = dataset_service.get_import(dataset_id)
    if record is None:
        raise MLServiceError(f"Dataset import #{dataset_id} was not found.")
    if not record.is_usable:
        raise MLServiceError(
            f"Dataset '{record.name}' is not in a usable state ({record.status})."
        )
    return record


def _next_version_index(algorithm: str) -> int:
    """Choose a version unused by both the database registry and artifact store."""
    root = Path(current_app.config["TRAINED_MODELS_DIR"])
    index = 1
    while True:
        version = f"{algorithm}-v{index}"
        registered = db.session.execute(
            select(MLModelVersion.id)
            .where(MLModelVersion.name == MODEL_NAME)
            .where(MLModelVersion.version == version)
            .limit(1)
        ).scalar_one_or_none()
        artifact_directory = ml_store.bundle_path(root, MODEL_NAME, version).parent
        if registered is None and not artifact_directory.exists():
            return index
        index += 1


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def list_models() -> list[MLModelVersion]:
    stmt = select(MLModelVersion).order_by(MLModelVersion.trained_at.desc(), MLModelVersion.id.desc())
    return list(db.session.execute(stmt).scalars().all())


def get_model(model_id) -> MLModelVersion | None:
    try:
        return db.session.get(MLModelVersion, int(model_id))
    except (TypeError, ValueError):
        return None


def active_model() -> MLModelVersion | None:
    stmt = (
        select(MLModelVersion)
        .where(MLModelVersion.is_active.is_(True))
        .order_by(MLModelVersion.trained_at.desc(), MLModelVersion.id.desc())
        .limit(1)
    )
    return db.session.execute(stmt).scalars().first()


def activate_model(model_id, *, user=None) -> MLModelVersion | None:
    record = get_model(model_id)
    if record is None:
        return None
    _deactivate_all()
    record.is_active = True
    db.session.commit()
    _audit(ACTION_MODEL_ACTIVATE, user, target=record.version, details="Model set as active.")
    return record


def _deactivate_all() -> None:
    for row in db.session.execute(select(MLModelVersion).where(MLModelVersion.is_active.is_(True))).scalars():
        row.is_active = False
    db.session.flush()


def load_bundle(record: MLModelVersion) -> dict | None:
    """Load the fitted pipeline bundle for a stored model, or ``None``."""
    if not record or not record.artifact_path:
        return None
    expected_path = ml_store.bundle_path(
        current_app.config["TRAINED_MODELS_DIR"],
        record.name,
        record.version,
    ).resolve()
    try:
        stored_path = Path(record.artifact_path).resolve()
        if stored_path != expected_path:
            logger.error("Rejected unexpected model artifact path for version %s", record.version)
            return None
        return ml_store.load_bundle(expected_path)
    except (OSError, ValueError, RuntimeError) as exc:  # pragma: no cover - defensive
        logger.warning("Could not load model artefact for %s: %s", record.version, exc)
        return None


# ---------------------------------------------------------------------------
# Evaluation / comparison
# ---------------------------------------------------------------------------
def evaluation_summary() -> dict:
    """Return everything the evaluation page needs to render."""
    models = list_models()
    comparison = [_comparison_row(model) for model in models]

    best_id = None
    supervised = [row for row in comparison if row.get("roc_auc") is not None]
    if supervised:
        best_id = max(supervised, key=lambda row: row["roc_auc"])["id"]
    elif comparison:
        best_id = comparison[0]["id"]

    return {
        "models": comparison,
        "best_model_id": best_id,
        "class_distribution": _class_distribution(models),
        "algorithms": [{"key": key, "label": label} for key, label in ALGORITHMS.items()],
        "active_model_id": next((m.id for m in models if m.is_active), None),
        "disclaimer": DISCLAIMER,
    }


def _comparison_row(model: MLModelVersion) -> dict:
    metrics = model.metrics or {}
    schema = metrics.get("feature_schema") or {}
    return {
        "id": model.id,
        "version": model.version,
        "algorithm": model.algorithm,
        "display_name": ALGORITHMS.get(model.algorithm, model.algorithm),
        "dataset_id": model.dataset_id,
        "trained_at": model.trained_at.isoformat() if model.trained_at else None,
        "training_rows": model.training_rows,
        "test_rows": model.test_rows,
        "feature_count": model.feature_count,
        "feature_schema_version": metrics.get("feature_schema_version"),
        "approved_raw_feature_count": schema.get("approved_raw_feature_count"),
        "graph_derived_feature_count": schema.get("graph_derived_feature_count"),
        "excluded_feature_count": schema.get("excluded_feature_count"),
        "split_strategy": (metrics.get("split") or {}).get("strategy"),
        "is_active": model.is_active,
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc"),
        "average_precision": metrics.get("average_precision"),
        "train_seconds": metrics.get("train_seconds"),
        "test_seconds": metrics.get("test_seconds"),
        "predict_seconds": metrics.get("predict_seconds"),
        "is_supervised": model.algorithm in ml_training.SUPERVISED_ALGORITHMS,
    }


def _class_distribution(models: list[MLModelVersion]) -> dict | None:
    """Read the label distribution from the most recent model's dataset."""
    dataset_id = next((model.dataset_id for model in models if model.dataset_id), None)
    if dataset_id is None:
        record = dataset_service.latest_usable_import()
    else:
        record = dataset_service.get_import(dataset_id)
    if record is None:
        return None
    try:
        manifest = FeatureStore(record.processed_dir).read_manifest()
    except OSError:  # pragma: no cover - defensive
        return None
    distribution = manifest.get("label_distribution")
    if not distribution:
        return None
    return {
        "dataset": record.name,
        "is_synthetic": bool(record.is_synthetic),
        **distribution,
    }


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------
def model_payload(model: MLModelVersion) -> dict:
    """API-safe model representation (no local filesystem paths)."""
    metrics = model.metrics or {}
    schema = metrics.get("feature_schema") or {}
    return {
        "id": model.id,
        "name": model.name,
        "version": model.version,
        "algorithm": model.algorithm,
        "display_name": ALGORITHMS.get(model.algorithm, model.algorithm),
        "dataset_id": model.dataset_id,
        "trained_at": model.trained_at.isoformat() if model.trained_at else None,
        "training_rows": model.training_rows,
        "test_rows": model.test_rows,
        "feature_count": model.feature_count,
        "feature_schema_version": metrics.get("feature_schema_version"),
        "feature_schema": schema,
        "approved_raw_feature_count": schema.get("approved_raw_feature_count"),
        "graph_derived_feature_count": schema.get("graph_derived_feature_count"),
        "excluded_feature_count": schema.get("excluded_feature_count"),
        "excluded_feature_reasons": schema.get("excluded_feature_reasons", []),
        "feature_names": list(model.feature_names or []),
        "hyperparameters": model.hyperparameters or {},
        "metrics": metrics,
        "is_active": model.is_active,
        "has_artifact": bool(model.artifact_path),
        "notes": model.notes or "",
    }


def registry_rows() -> list[dict]:
    return [_comparison_row(model) for model in list_models()]


def active_model_payload() -> dict | None:
    model = active_model()
    return model_payload(model) if model else None


def _group_summary(feature_names: list[str], groups: dict[str, str]) -> dict:
    summary: dict[str, int] = {}
    for name in feature_names:
        group = groups.get(name, "dataset")
        summary[group] = summary.get(group, 0) + 1
    return summary


def _audit(action: str, user, *, target: str, details: str) -> None:
    from app.services import auth_service

    auth_service.record_audit(action, STATUS_SUCCESS, user=user, target=target, details=details)
