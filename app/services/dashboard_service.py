"""Dashboard data service.

Phase 1 exposes only metrics that genuinely exist in the database (accounts and
audit activity).  Transaction / graph / ML metrics are added by their own
services in later phases and merged into :func:`get_dashboard_stats`, so the
dashboard never displays invented numbers.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import case, func, or_

from app.extensions import db
from app.models import (
    Address,
    AuditLog,
    DatasetImport,
    FraudPrediction,
    Investigation,
    MLModelVersion,
    Report,
    Transaction,
    User,
)
from app.models.audit_log import ACTION_LOGIN, STATUS_FAILURE
from app.models.dataset_import import STATUS_COMPLETED, STATUS_PARTIAL
from app.models.transaction import LABEL_ILLICIT, LABEL_LICIT
from app.services import graph_service


def _aggregate_counts(model, **conditions) -> dict[str, int]:
    """Count a table and its conditional buckets in one database scan."""
    expressions = [func.count(model.id).label("total")]
    expressions.extend(
        func.count(case((condition, model.id), else_=None)).label(name)
        for name, condition in conditions.items()
    )
    row = db.session.execute(db.select(*expressions)).one()
    return {
        name: int(value or 0)
        for name, value in zip(("total", *conditions), row)
    }


def get_system_stats() -> dict:
    """Real, currently-measurable platform statistics."""
    since_24h = datetime.now(timezone.utc) - timedelta(hours=24)

    users = _aggregate_counts(User, active=User.is_active.is_(True))
    audit = _aggregate_counts(
        AuditLog,
        successful_logins=(
            (AuditLog.action == ACTION_LOGIN) & (AuditLog.created_at >= since_24h)
        ),
        failed_logins=(
            (AuditLog.status == STATUS_FAILURE) & (AuditLog.created_at >= since_24h)
        ),
    )
    return {
        "registered_users": users["total"],
        "active_users": users["active"],
        "successful_logins_24h": audit["successful_logins"],
        "failed_logins_24h": audit["failed_logins"],
        "audit_events": audit["total"],
    }


def get_investigation_stats() -> dict:
    """Transaction / dataset metrics, taken from imported data only.

    When nothing has been imported yet the section reports ``available: False``
    rather than a set of zero placeholders that could be mistaken for real
    results.
    """
    transactions = _aggregate_counts(
        Transaction,
        labelled_illicit=Transaction.label == LABEL_ILLICIT,
        labelled_licit=Transaction.label == LABEL_LICIT,
    )
    n_transactions = transactions["total"]
    if n_transactions == 0:
        return {
            "available": False,
            "reason": "No dataset has been imported yet.",
        }

    imports = _aggregate_counts(
        DatasetImport,
        imported=DatasetImport.status.in_([STATUS_COMPLETED, STATUS_PARTIAL]),
    )
    return {
        "available": True,
        "imports": imports["total"],
        "transactions": n_transactions,
        "imported_datasets": imports["imported"],
        "labelled_illicit": transactions["labelled_illicit"],
        "labelled_licit": transactions["labelled_licit"],
    }


def get_transaction_classification_stats() -> dict:
    """Count stored transactions by known label, keeping every other label unknown."""
    counts = _aggregate_counts(
        Transaction,
        licit=Transaction.label == LABEL_LICIT,
        illicit=Transaction.label == LABEL_ILLICIT,
        unknown=or_(
            Transaction.label.is_(None),
            Transaction.label.notin_([LABEL_LICIT, LABEL_ILLICIT]),
        ),
    )
    return {
        "available": counts["total"] > 0,
        **counts,
    }


def get_transaction_time_step_stats() -> dict:
    """Aggregate transaction counts and known labels over stored time steps."""
    rows = db.session.execute(
        db.select(
            Transaction.time_step,
            Transaction.label,
            func.count(Transaction.id),
        )
        .where(Transaction.time_step.is_not(None))
        .group_by(Transaction.time_step, Transaction.label)
        .order_by(Transaction.time_step.asc())
    ).all()

    buckets: dict[int, dict[str, int]] = {}
    for time_step, label, count in rows:
        bucket = buckets.setdefault(
            int(time_step),
            {"transactions": 0, "licit": 0, "illicit": 0},
        )
        bucket["transactions"] += int(count or 0)
        if label == LABEL_LICIT:
            bucket["licit"] += int(count or 0)
        elif label == LABEL_ILLICIT:
            bucket["illicit"] += int(count or 0)

    labels = sorted(buckets)
    return {
        "available": bool(labels),
        "labels": labels,
        "transactions": [buckets[step]["transactions"] for step in labels],
        "licit": [buckets[step]["licit"] for step in labels],
        "illicit": [buckets[step]["illicit"] for step in labels],
    }


def get_fraud_stats() -> dict:
    """Real supervised/anomaly prediction and risk-band counts."""
    counts = _aggregate_counts(
        FraudPrediction,
        illicit=FraudPrediction.predicted_class == "illicit",
        licit=FraudPrediction.predicted_class == "licit",
        unknown=or_(
            FraudPrediction.predicted_class.is_(None),
            FraudPrediction.predicted_class == "unknown",
        ),
        high=FraudPrediction.risk_category == "high",
        medium=FraudPrediction.risk_category == "medium",
        low=FraudPrediction.risk_category == "low",
    )
    total = counts["total"]
    if total == 0:
        return {
            "available": False,
            "reason": "No fraud predictions have been generated yet.",
            "total": 0,
            "illicit": 0,
            "licit": 0,
            "unknown": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
        }

    return {
        "available": True,
        "total": total,
        "illicit": counts["illicit"],
        "licit": counts["licit"],
        "unknown": counts["unknown"],
        "high": counts["high"],
        "medium": counts["medium"],
        "low": counts["low"],
    }


def get_investigation_workspace_stats() -> dict:
    """Real saved-case and report counts."""
    investigations = _aggregate_counts(
        Investigation,
        open=Investigation.status.in_(["open", "in_progress"]),
        closed=Investigation.status.in_(["closed", "archived"]),
        high_risk=Investigation.risk_level == "high",
        with_trace=Investigation.trace_result.isnot(None),
    )
    reports = _aggregate_counts(Report)
    addresses = _aggregate_counts(Address)
    return {
        **investigations,
        "reports": reports["total"],
        "addresses": addresses["total"],
    }


def get_investigation_status_stats() -> dict:
    """Count cases by their stored status, including statuses added in future."""
    rows = db.session.execute(
        db.select(Investigation.status, func.count(Investigation.id))
        .group_by(Investigation.status)
        .order_by(Investigation.status.asc())
    ).all()
    if not rows:
        return {"available": False, "labels": [], "counts": []}

    counts_by_status: dict[str, int] = {}
    for status, count in rows:
        key = str(status or "unspecified").strip().lower() or "unspecified"
        counts_by_status[key] = counts_by_status.get(key, 0) + int(count or 0)

    known_statuses = {
        "open": "Open",
        "in_progress": "In Progress",
        "closed": "Closed",
        "archived": "Archived",
    }
    known_keys = set(known_statuses)
    ordered_keys = list(known_statuses) + sorted(
        (key for key in counts_by_status if key not in known_keys),
        key=str.casefold,
    )
    labels = []
    for status in ordered_keys:
        label = known_statuses.get(status)
        if label is None:
            label = " ".join(
                part.capitalize() for part in status.replace("-", "_").split("_")
            )
        labels.append(label)
    counts = [counts_by_status.get(status, 0) for status in ordered_keys]
    return {
        "available": any(counts),
        "labels": labels,
        "counts": counts,
    }


def get_recent_activity(limit: int = 10) -> list[dict]:
    """Most recent audit events for the activity feed."""
    rows = db.session.execute(
        db.select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)
    ).scalars().all()
    return [row.serialize() for row in rows]


def get_recent_investigations(user=None, limit: int = 5) -> list[dict]:
    """Return recent cases using the investigation service's access rules."""
    from app.services import investigation_service

    rows = investigation_service.list_investigations(
        user=user,
        limit=max(1, min(int(limit), 20)),
    )
    return [
        {
            "id": row.id,
            "title": row.title,
            "status": row.status,
            "risk_level": row.risk_level,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }
        for row in rows
    ]


def get_recent_transactions(limit: int = 5) -> list[dict]:
    """Return recent stored transactions without loading feature or graph data."""
    rows = db.session.execute(
        db.select(
            Transaction.id,
            Transaction.txid,
            Transaction.source,
            Transaction.label,
            Transaction.time_step,
            Transaction.created_at,
        )
        .order_by(Transaction.created_at.desc(), Transaction.id.desc())
        .limit(max(1, min(int(limit), 20)))
    ).all()
    return [
        {
            "id": row.id,
            "txid": row.txid,
            "source": row.source,
            "label": (
                row.label
                if row.label in {LABEL_LICIT, LABEL_ILLICIT}
                else "unknown"
            ),
            "time_step": row.time_step,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in rows
    ]


def _validated_confusion_matrix(value) -> list[list[int]] | None:
    """Accept only a non-empty 2x2 integer matrix from held-out evaluation."""
    if not isinstance(value, list) or len(value) != 2:
        return None
    if any(not isinstance(row, list) or len(row) != 2 for row in value):
        return None
    if any(
        type(count) is not int or count < 0
        for row in value
        for count in row
    ):
        return None
    if not any(count for row in value for count in row):
        return None
    return value


def get_active_model_stats() -> dict:
    """Measured performance of the currently active trained model."""
    row = db.session.execute(
        db.select(MLModelVersion).where(MLModelVersion.is_active.is_(True)).order_by(
            MLModelVersion.updated_at.desc(),
            MLModelVersion.id.desc(),
        )
    ).scalars().first()
    if row is None:
        return {
            "available": False,
            "name": None,
            "version": None,
            "algorithm": None,
            "metrics": {},
            "confusion_matrix": None,
            "split_strategy": None,
        }

    metrics = row.metrics or {}
    split_metadata = metrics.get("split")
    split_strategy = (
        split_metadata.get("strategy")
        if isinstance(split_metadata, dict)
        else None
    )
    return {
        "available": True,
        "name": row.name,
        "version": row.version,
        "algorithm": row.algorithm,
        "training_rows": row.training_rows,
        "test_rows": row.test_rows,
        "trained_at": row.trained_at.isoformat() if row.trained_at else None,
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
            "roc_auc": metrics.get("roc_auc"),
            "average_precision": metrics.get("average_precision"),
        },
        "confusion_matrix": _validated_confusion_matrix(
            metrics.get("confusion_matrix")
        ),
        "split_strategy": split_strategy,
    }


def _get_trend(model, period: str = "month") -> list[dict]:
    """Build a real date-bucketed count series."""
    now = datetime.now(timezone.utc)
    period = period if period in {"day", "month", "year"} else "month"

    if period == "day":
        since = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=29)
        bucket_count = 30
        bucket_key = lambda value: value.date().isoformat()
        buckets = [
            (since + timedelta(days=offset)).date().isoformat()
            for offset in range(bucket_count)
        ]
    elif period == "year":
        since = now.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0) - timedelta(
            days=365 * 4
        )
        bucket_count = 5
        bucket_key = lambda value: str(value.year)
        buckets = [str(now.year - offset) for offset in range(bucket_count - 1, -1, -1)]
    else:
        year = now.year
        month = now.month
        for _ in range(11):
            month -= 1
            if month == 0:
                month = 12
                year -= 1
        since = datetime(year, month, 1, tzinfo=timezone.utc)
        bucket_count = 12
        bucket_key = lambda value: f"{value.year:04d}-{value.month:02d}"
        buckets = []
        cursor = since
        for _ in range(bucket_count):
            buckets.append(cursor.strftime("%Y-%m"))
            if cursor.month == 12:
                cursor = cursor.replace(year=cursor.year + 1, month=1)
            else:
                cursor = cursor.replace(month=cursor.month + 1)

    rows = db.session.execute(
        db.select(model.created_at).where(model.created_at >= since)
    ).scalars().all()

    counts = {}
    for row in rows:
        if row is None:
            continue
        if row.tzinfo is None:
            row = row.replace(tzinfo=timezone.utc)
        value = row.astimezone(timezone.utc)
        key = bucket_key(value)
        counts[key] = counts.get(key, 0) + 1

    return [{"date": bucket, "count": counts.get(bucket, 0)} for bucket in buckets]


def get_prediction_trend(period: str = "month") -> list[dict]:
    """Stored fraud-prediction trend for the requested period."""
    return _get_trend(FraudPrediction, period)


def get_activity_trend(period: str = "month") -> list[dict]:
    """Audit-event trend for the requested period."""
    return _get_trend(AuditLog, period)


def get_fraud_risk_trend(period: str = "month") -> dict:
    """Fraud-detection trend grouped by low, medium and high risk."""
    now = datetime.now(timezone.utc)
    period = period if period in {"day", "month", "year"} else "month"

    if period == "day":
        since = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=29)
        buckets = [(since + timedelta(days=offset)).date().isoformat() for offset in range(30)]
        bucket_key = lambda value: value.date().isoformat()
    elif period == "year":
        since = now.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0) - timedelta(
            days=365 * 4
        )
        buckets = [str(now.year - offset) for offset in range(4, -1, -1)]
        bucket_key = lambda value: str(value.year)
    else:
        month = now.month
        year = now.year
        for _ in range(11):
            month -= 1
            if month == 0:
                month = 12
                year -= 1
        since = datetime(year, month, 1, tzinfo=timezone.utc)
        buckets = []
        cursor = since
        for _ in range(12):
            buckets.append(cursor.strftime("%Y-%m"))
            cursor = cursor.replace(
                year=cursor.year + 1,
                month=1,
            ) if cursor.month == 12 else cursor.replace(month=cursor.month + 1)
        bucket_key = lambda value: f"{value.year:04d}-{value.month:02d}"

    rows = db.session.execute(
        db.select(FraudPrediction.created_at, FraudPrediction.risk_category)
        .where(FraudPrediction.created_at >= since)
    ).all()

    series = {
        "low": {bucket: 0 for bucket in buckets},
        "medium": {bucket: 0 for bucket in buckets},
        "high": {bucket: 0 for bucket in buckets},
    }
    for created_at, category in rows:
        if created_at is None:
            continue
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        bucket = bucket_key(created_at.astimezone(timezone.utc))
        risk = (category or "").lower()
        if risk in series and bucket in series[risk]:
            series[risk][bucket] += 1

    return {
        "labels": buckets,
        "low": [series["low"][bucket] for bucket in buckets],
        "medium": [series["medium"][bucket] for bucket in buckets],
        "high": [series["high"][bucket] for bucket in buckets],
    }


def get_dashboard_stats(period: str = "month", user=None) -> dict:
    """Aggregate payload consumed by the dashboard page and API."""
    period = period if period in {"day", "month", "year"} else "month"
    return {
        "system": get_system_stats(),
        "investigations": get_investigation_stats(),
        "transaction_classification": get_transaction_classification_stats(),
        "transaction_time_steps": get_transaction_time_step_stats(),
        "fraud": get_fraud_stats(),
        "workspace": get_investigation_workspace_stats(),
        "investigation_statuses": get_investigation_status_stats(),
        "graph": graph_service.get_graph_stats(),
        "recent_activity": get_recent_activity(),
        "recent_investigations": get_recent_investigations(user=user),
        "recent_transactions": get_recent_transactions(),
        "trend_period": period,
        "prediction_trend": get_prediction_trend(period),
        "activity_trend": get_activity_trend(period),
        "fraud_risk_trend": get_fraud_risk_trend(period),
        "active_model": get_active_model_stats(),
    }
