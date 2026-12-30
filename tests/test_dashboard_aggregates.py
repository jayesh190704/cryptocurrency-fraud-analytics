from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import mysql

from app import create_app
from app.services import dashboard_service


@pytest.fixture()
def dashboard_app():
    return create_app("testing")


def _run_aggregates(dashboard_app, monkeypatch, service, rows):
    statements = []

    def execute(statement):
        statements.append(str(statement.compile(dialect=mysql.dialect())))
        return SimpleNamespace(one=lambda: rows[len(statements) - 1])

    monkeypatch.setattr(
        dashboard_service.db,
        "session",
        SimpleNamespace(execute=execute, remove=lambda: None),
    )
    with dashboard_app.app_context():
        result = service()
    return result, statements


def test_system_stats_use_two_aggregate_queries(dashboard_app, monkeypatch):
    stats, statements = _run_aggregates(
        dashboard_app,
        monkeypatch,
        dashboard_service.get_system_stats,
        [(4, 3), (25, 2, 5)],
    )

    assert stats == {
        "registered_users": 4,
        "active_users": 3,
        "successful_logins_24h": 2,
        "failed_logins_24h": 5,
        "audit_events": 25,
    }
    assert len(statements) == 2


def test_fraud_stats_count_null_labels_and_use_one_query(dashboard_app, monkeypatch):
    stats, statements = _run_aggregates(
        dashboard_app,
        monkeypatch,
        dashboard_service.get_fraud_stats,
        [(8, 2, 1, 3, 1, 2, 2)],
    )

    assert stats["unknown"] == 3
    assert stats["total"] == 8
    assert (stats["low"], stats["medium"], stats["high"]) == (2, 2, 1)
    assert len(statements) == 1
    assert "IS NULL" in statements[0]


def test_investigation_stats_keep_empty_dataset_response(dashboard_app, monkeypatch):
    stats, statements = _run_aggregates(
        dashboard_app,
        monkeypatch,
        dashboard_service.get_investigation_stats,
        [(0, 0, 0)],
    )

    assert stats == {
        "available": False,
        "reason": "No dataset has been imported yet.",
    }
    assert len(statements) == 1


def test_investigation_stats_count_dataset_buckets_in_two_queries(
    dashboard_app, monkeypatch
):
    stats, statements = _run_aggregates(
        dashboard_app,
        monkeypatch,
        dashboard_service.get_investigation_stats,
        [(10, 2, 4), (5, 3)],
    )

    assert stats == {
        "available": True,
        "imports": 5,
        "imported_datasets": 3,
        "transactions": 10,
        "labelled_illicit": 2,
        "labelled_licit": 4,
    }
    assert len(statements) == 2


def test_workspace_stats_keep_existing_response_shape(dashboard_app, monkeypatch):
    stats, statements = _run_aggregates(
        dashboard_app,
        monkeypatch,
        dashboard_service.get_investigation_workspace_stats,
        [(4, 2, 1, 1, 3), (2,), (6,)],
    )

    assert stats == {
        "total": 4,
        "open": 2,
        "closed": 1,
        "high_risk": 1,
        "with_trace": 3,
        "reports": 2,
        "addresses": 6,
    }
    assert len(statements) == 3


def test_transaction_classification_keeps_unknown_separate(
    dashboard_app, monkeypatch
):
    stats, statements = _run_aggregates(
        dashboard_app,
        monkeypatch,
        dashboard_service.get_transaction_classification_stats,
        [(12, 4, 3, 5)],
    )

    assert stats == {
        "available": True,
        "total": 12,
        "licit": 4,
        "illicit": 3,
        "unknown": 5,
    }
    assert "IS NULL" in statements[0]
    assert "NOT IN" in statements[0]


def test_time_step_stats_aggregate_all_rows_and_known_labels(
    dashboard_app, monkeypatch
):
    rows = [
        (1, "licit", 2),
        (1, "illicit", 1),
        (1, None, 2),
        (3, "unknown", 4),
    ]
    statements = []
    monkeypatch.setattr(
        dashboard_service.db,
        "session",
        SimpleNamespace(
            execute=lambda statement: (
                statements.append(str(statement.compile(dialect=mysql.dialect())))
                or SimpleNamespace(all=lambda: rows)
            ),
            remove=lambda: None,
        ),
    )

    with dashboard_app.app_context():
        stats = dashboard_service.get_transaction_time_step_stats()

    assert stats == {
        "available": True,
        "labels": [1, 3],
        "transactions": [5, 4],
        "licit": [2, 0],
        "illicit": [1, 0],
    }
    assert "transactions.time_step IS NOT NULL" in statements[0]


def test_investigation_statuses_include_other_stored_values(
    dashboard_app, monkeypatch
):
    rows = [
        ("archived", 1),
        ("in_progress", 2),
        ("open", 3),
        ("review_needed", 4),
    ]
    statements = []
    monkeypatch.setattr(
        dashboard_service.db,
        "session",
        SimpleNamespace(
            execute=lambda statement: (
                statements.append(str(statement.compile(dialect=mysql.dialect())))
                or SimpleNamespace(all=lambda: rows)
            ),
            remove=lambda: None,
        ),
    )

    with dashboard_app.app_context():
        stats = dashboard_service.get_investigation_status_stats()

    assert stats == {
        "available": True,
        "labels": ["Open", "In Progress", "Closed", "Archived", "Review Needed"],
        "counts": [3, 2, 0, 1, 4],
    }
    assert "GROUP BY investigations.status" in statements[0]


def test_recent_investigations_delegate_ownership_filtering(monkeypatch):
    from app.services import investigation_service

    user = SimpleNamespace(id=12, is_admin=False)
    updated_at = SimpleNamespace(isoformat=lambda: "2026-01-02T03:04:05+00:00")
    record = SimpleNamespace(
        id=7,
        title="Case",
        status="open",
        risk_level="unknown",
        updated_at=updated_at,
    )
    calls = {}

    def list_investigations(*, user, limit):
        calls.update(user=user, limit=limit)
        return [record]

    monkeypatch.setattr(investigation_service, "list_investigations", list_investigations)

    assert dashboard_service.get_recent_investigations(user=user) == [
        {
            "id": 7,
            "title": "Case",
            "status": "open",
            "risk_level": "unknown",
            "updated_at": "2026-01-02T03:04:05+00:00",
        }
    ]
    assert calls == {"user": user, "limit": 5}


def test_recent_transactions_return_stored_transaction_fields(
    dashboard_app, monkeypatch
):
    rows = [
        SimpleNamespace(
            id=31,
            txid="stored-tx",
            source="elliptic",
            label="unmapped",
            time_step=12,
            created_at=SimpleNamespace(
                isoformat=lambda: "2026-03-04T05:06:07+00:00"
            ),
        )
    ]
    statements = []

    def execute(statement):
        statements.append(statement.compile(dialect=mysql.dialect()))
        return SimpleNamespace(all=lambda: rows)

    monkeypatch.setattr(
        dashboard_service.db,
        "session",
        SimpleNamespace(execute=execute, remove=lambda: None),
    )

    with dashboard_app.app_context():
        result = dashboard_service.get_recent_transactions(limit=50)

    assert result == [
        {
            "id": 31,
            "txid": "stored-tx",
            "source": "elliptic",
            "label": "unknown",
            "time_step": 12,
            "created_at": "2026-03-04T05:06:07+00:00",
        }
    ]
    assert "ORDER BY transactions.created_at DESC, transactions.id DESC" in str(statements[0])
    assert 20 in statements[0].params.values()


def test_active_model_exposes_only_valid_evaluation_matrix(
    dashboard_app, monkeypatch
):
    model = SimpleNamespace(
        name="ChainTrace",
        version="rf-v1",
        algorithm="random_forest",
        training_rows=100,
        test_rows=20,
        trained_at=None,
        metrics={
            "confusion_matrix": [[14, 2], [1, 3]],
            "split": {"strategy": "temporal"},
        },
    )
    monkeypatch.setattr(
        dashboard_service.db,
        "session",
        SimpleNamespace(
            execute=lambda statement: (
                statement.compile(dialect=mysql.dialect())
                and SimpleNamespace(scalars=lambda: SimpleNamespace(first=lambda: model))
            ),
            remove=lambda: None,
        ),
    )

    with dashboard_app.app_context():
        stats = dashboard_service.get_active_model_stats()

    assert stats["confusion_matrix"] == [[14, 2], [1, 3]]
    assert stats["split_strategy"] == "temporal"
    assert dashboard_service._validated_confusion_matrix([[1, 0], [0, -1]]) is None
    assert dashboard_service._validated_confusion_matrix([[True, 0], [0, 1]]) is None
