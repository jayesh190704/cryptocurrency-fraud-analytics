"""Tests for the dataset management API (listing, synthetic, upload, import)."""

from __future__ import annotations

import io

from app.extensions import db
from app.models import Transaction


def _json(response):
    return response.get_json()


# ---------------------------------------------------------------------------
# Access control
# ---------------------------------------------------------------------------
def test_listing_requires_authentication(client):
    response = client.get("/api/datasets")
    assert response.status_code == 401
    assert _json(response)["error"]["code"] == "not_authenticated"


def test_investigator_can_list_but_not_create(auth_client):
    assert auth_client.get("/api/datasets").status_code == 200

    response = auth_client.post("/api/datasets/synthetic", json={"name": "nope"})
    assert response.status_code == 403
    assert _json(response)["error"]["code"] == "forbidden"


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------
def test_admin_can_generate_synthetic_dataset(admin_client):
    response = admin_client.post(
        "/api/datasets/synthetic", json={"name": "api-demo", "n_transactions": 60, "seed": 4}
    )
    assert response.status_code == 201
    payload = _json(response)
    assert payload["success"] is True
    assert payload["data"]["is_synthetic"] is True
    assert payload["data"]["counts"]["transactions"] == 60


def test_created_dataset_is_listed_and_retrievable(admin_client):
    created = _json(
        admin_client.post("/api/datasets/synthetic", json={"name": "list-me", "n_transactions": 30})
    )["data"]

    listing = _json(admin_client.get("/api/datasets"))
    assert listing["meta"]["count"] >= 1
    assert any(item["id"] == created["id"] for item in listing["data"])

    detail = admin_client.get(f"/api/datasets/{created['id']}")
    assert detail.status_code == 200
    assert _json(detail)["data"]["id"] == created["id"]

    assert admin_client.get("/api/datasets/999999").status_code == 404


def test_duplicate_synthetic_name_is_rejected(admin_client):
    first = admin_client.post(
        "/api/datasets/synthetic",
        json={"name": "duplicate-synthetic", "n_transactions": 20},
    )
    assert first.status_code == 201

    second = admin_client.post(
        "/api/datasets/synthetic",
        json={"name": "duplicate-synthetic", "n_transactions": 20},
    )
    assert second.status_code == 409
    assert _json(second)["error"]["code"] == "dataset_destination_exists"


# ---------------------------------------------------------------------------
# Upload workflow
# ---------------------------------------------------------------------------
def _upload_files():
    return [
        (io.BytesIO(b"txId,time_step,f1,f2\nT1,1,0.1,0.2\nT2,1,0.3,0.4\n"), "transactions.csv"),
        (io.BytesIO(b"txId,class\nT1,1\n"), "labels.csv"),
        (io.BytesIO(b"txId1,txId2\nT1,T2\n"), "edges.csv"),
    ]


def test_admin_upload_ingests_files(admin_client, app):
    response = admin_client.post(
        "/api/datasets/upload",
        data={"name": "uploaded", "source": "elliptic", "files": _upload_files()},
        content_type="multipart/form-data",
    )
    assert response.status_code == 201
    payload = _json(response)
    assert payload["data"]["counts"]["transactions"] == 2
    assert set(payload["data"]["saved_files"]) == {"transactions.csv", "labels.csv", "edges.csv"}
    assert len(payload["data"]["file_hash"]) == 64

    with app.app_context():
        assert db.session.query(Transaction).count() == 2


def test_duplicate_upload_destination_is_rejected(admin_client):
    first = admin_client.post(
        "/api/datasets/upload",
        data={"name": "duplicate-upload", "source": "elliptic", "files": _upload_files()},
        content_type="multipart/form-data",
    )
    assert first.status_code == 201

    second = admin_client.post(
        "/api/datasets/upload",
        data={"name": "duplicate-upload", "source": "elliptic", "files": _upload_files()},
        content_type="multipart/form-data",
    )
    assert second.status_code == 409
    assert _json(second)["error"]["code"] == "dataset_destination_exists"


def test_upload_rejects_unsupported_extension(admin_client):
    response = admin_client.post(
        "/api/datasets/upload",
        data={
            "name": "bad",
            "source": "elliptic",
            "files": [(io.BytesIO(b"PK\x03\x04"), "archive.zip")],
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert _json(response)["error"]["code"] == "unsupported_file_type"


def test_upload_rejects_duplicate_filenames(admin_client):
    response = admin_client.post(
        "/api/datasets/upload",
        data={
            "name": "duplicate-files",
            "source": "elliptic",
            "files": [
                (io.BytesIO(b"txId,time_step,f1\nT1,1,0.1\n"), "transactions.csv"),
                (io.BytesIO(b"txId,time_step,f1\nT2,1,0.2\n"), "transactions.csv"),
            ],
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert _json(response)["error"]["code"] == "duplicate_filename"


def test_upload_without_files_is_rejected(admin_client):
    response = admin_client.post(
        "/api/datasets/upload",
        data={"name": "empty", "source": "elliptic"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert _json(response)["error"]["code"] == "no_files"


def test_import_directory_validates_source(admin_client):
    response = admin_client.post(
        "/api/datasets/import",
        json={"source": "made-up", "name": "x", "raw_dir": "."},
    )
    assert response.status_code == 400
    assert _json(response)["error"]["code"] == "invalid_source"


def test_import_directory_missing_raises_400(admin_client):
    response = admin_client.post(
        "/api/datasets/import",
        json={"source": "elliptic", "name": "x", "raw_dir": "does/not/exist"},
    )
    assert response.status_code == 400
    assert _json(response)["error"]["code"] == "missing_directory"


def test_dashboard_reports_imported_dataset(admin_client):
    admin_client.post(
        "/api/datasets/synthetic", json={"name": "dash", "n_transactions": 25, "seed": 1}
    )
    response = admin_client.get("/dashboard")
    assert response.status_code == 200
    # The card switches from "Not imported" to a real count once data exists.
    assert b"labelled illicit" in response.data
    assert b"Not imported" not in response.data
