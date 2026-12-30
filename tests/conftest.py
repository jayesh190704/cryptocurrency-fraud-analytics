"""Shared pytest fixtures using a dedicated, disposable MySQL test schema."""

from __future__ import annotations

import sys
import secrets
from pathlib import Path

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import inspect

# Make the project root importable when pytest is invoked from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app  # noqa: E402
from app.extensions import db as _db  # noqa: E402
from app.models.user import ROLE_ADMIN  # noqa: E402
from app.services import auth_service  # noqa: E402

TEST_EMAIL = "investigator@example.org"
TEST_PASSWORD = "Investigate#2026"
TEST_NAME = "Test Investigator"

ADMIN_EMAIL = "admin@example.org"
ADMIN_PASSWORD = "Administer#2026"
ADMIN_NAME = "Test Administrator"


@pytest.fixture()
def app(tmp_path):
    """Application instance bound to a disposable database.

    ``DATASETS_DIR`` / ``TRAINED_MODELS_DIR`` are redirected into pytest's
    per-test temporary directory so ingestion tests never write into the real
    ``datasets/`` folder.
    """
    application = create_app("testing")
    application.config["DATASETS_DIR"] = str(tmp_path / "datasets")
    application.config["TRAINED_MODELS_DIR"] = str(tmp_path / "trained_models")
    application.config["REPORTS_DIR"] = str(tmp_path / "reports")

    with application.app_context():
        try:
            existing_tables = inspect(_db.engine).get_table_names()
        except SQLAlchemyError as exc:
            raise RuntimeError(
                "Cannot access the MySQL test schema. Create it and grant the "
                "application user privileges before running tests."
            ) from exc
        if existing_tables:
            raise RuntimeError(
                "Refusing to run tests: the dedicated MySQL test database is not empty. "
                "Review it and configure a fresh schema ending in '_test'."
            )
        _db.create_all()
        auth_service.clear_login_failures()
        yield application
        auth_service.clear_login_failures()
        _db.session.remove()
        _db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def runner(app):
    return app.test_cli_runner()


@pytest.fixture()
def user(app):
    """A persisted, active investigator account."""
    with app.app_context():
        account = auth_service.create_user(
            TEST_EMAIL, TEST_PASSWORD, TEST_NAME, audit=False
        )
        yield account


@pytest.fixture()
def admin_user(app):
    """A persisted, active administrator account."""
    with app.app_context():
        account = auth_service.create_user(
            ADMIN_EMAIL, ADMIN_PASSWORD, ADMIN_NAME, role=ROLE_ADMIN, audit=False
        )
        yield account


@pytest.fixture()
def auth_client(client, user):
    """A test client already signed in through the HTML login form."""
    response = client.post(
        "/login",
        data={"email": TEST_EMAIL, "password": TEST_PASSWORD},
        follow_redirects=False,
    )
    assert response.status_code == 302, "login fixture failed"
    return client


@pytest.fixture()
def admin_client(client, admin_user):
    """A test client signed in as an administrator."""
    response = client.post(
        "/login",
        data={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
        follow_redirects=False,
    )
    assert response.status_code == 302, "admin login fixture failed"
    return client


@pytest.fixture()
def second_auth_client(app):
    """A separately authenticated investigator for access-isolation tests."""
    email = f"second-{secrets.token_hex(8)}@example.org"
    password = secrets.token_urlsafe(24)
    with app.app_context():
        auth_service.create_user(email, password, "Second Investigator", audit=False)

    client = app.test_client()
    response = client.post(
        "/login", data={"email": email, "password": password}, follow_redirects=False
    )
    assert response.status_code == 302, "second-user login fixture failed"
    return client


@pytest.fixture()
def synthetic_import(app):
    """A completed synthetic dataset import (with a written feature artefact).

    Small on purpose (200 rows x 10 features) so training tests stay fast while
    still containing both classes and unlabelled records.
    """
    from app.services import dataset_service

    record = dataset_service.create_synthetic_import(
        name="synthetic-test",
        n_transactions=200,
        n_features=10,
        n_time_steps=8,
        chain_length=6,
    )
    return record.id
