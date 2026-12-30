"""Database-backed dashboard aggregation tests."""

from __future__ import annotations

from app.services.dashboard_service import get_dashboard_stats


def test_dashboard_empty_database_is_honest(auth_client, app):
    response = auth_client.get("/api/dashboard/stats")
    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["fraud"]["available"] is False
    assert data["fraud"]["total"] == 0
    assert data["workspace"]["addresses"] == 0
    assert data["workspace"]["reports"] == 0
    assert data["investigations"]["available"] is False


def test_dashboard_counts_imported_synthetic_data(admin_client, app):
    imported = admin_client.post(
        "/api/datasets/synthetic",
        json={"name": "dashboard-data", "n_transactions": 60, "seed": 7},
    )
    assert imported.status_code == 201

    with app.app_context():
        data = get_dashboard_stats()
        assert data["investigations"]["available"] is True
        assert data["investigations"]["transactions"] == 60
        assert data["workspace"]["total"] == 0
