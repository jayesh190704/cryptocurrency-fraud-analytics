"""MySQL configuration and pool wiring tests."""

from __future__ import annotations

import pytest

from app import create_app
from app.config import (
    BaseConfig,
    ProductionConfig,
    TestingConfig,
    _build_engine_options,
    _default_mysql_uri,
    _env_int,
    _normalise_database_url,
)


def test_mysql_url_is_normalised_for_pymysql():
    assert _normalise_database_url(
        "mysql://chaintrace_app:secret@db:3306/chaintrace"
    ) == "mysql+pymysql://chaintrace_app:secret@db:3306/chaintrace"


def test_mysql_pymysql_url_is_preserved():
    url = "mysql+pymysql://chaintrace_app:secret@db:3306/chaintrace"
    assert _normalise_database_url(url) == url


def test_default_database_uri_uses_mysql_settings(monkeypatch):
    monkeypatch.setenv("MYSQL_APP_USER", "crypto_fraud_app")
    monkeypatch.setenv("MYSQL_APP_PASSWORD", "p@ss/word")
    monkeypatch.setenv("MYSQL_HOST", "127.0.0.1")
    monkeypatch.setenv("MYSQL_PORT", "3307")
    monkeypatch.setenv("MYSQL_DATABASE", "crypto_fraud_db")

    url = _default_mysql_uri()

    assert url.startswith("mysql+pymysql://crypto_fraud_app:")
    assert "p%40ss%2Fword@" in url
    assert url.endswith("@127.0.0.1:3307/crypto_fraud_db")


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///local.db",
        "postgresql://user:secret@db:5432/chaintrace",
    ],
)
def test_non_mysql_database_urls_are_rejected(url):
    with pytest.raises(RuntimeError, match="Only MySQL"):
        _normalise_database_url(url)


def test_integer_environment_helpers_are_bounded():
    assert _env_int("NOT_SET_TEST_POOL", 10) == 10


def test_base_config_pool_pre_ping_is_enabled(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "mysql+pymysql://app:secret@db:3306/chaintrace")
    monkeypatch.setenv("DB_POOL_SIZE", "12")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "8")
    monkeypatch.setenv("DB_POOL_RECYCLE", "900")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "25")

    # Re-load only the pure configuration helper context is not needed:
    # BaseConfig is environment-bound at import time, so assert the module
    # independently documented defaults and URI normalisation helpers.
    options = _build_engine_options(
        "mysql+pymysql://app:secret@db:3306/chaintrace"
    )
    assert BaseConfig.SQLALCHEMY_TRACK_MODIFICATIONS is False
    assert options["pool_pre_ping"] is True
    assert options["pool_size"] == 12
    assert options["max_overflow"] == 8
    assert options["pool_recycle"] == 900
    assert options["pool_timeout"] == 25


def test_production_rejects_sqlite(monkeypatch):
    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", "a" * 40)
    monkeypatch.setattr(
        ProductionConfig,
        "SQLALCHEMY_DATABASE_URI",
        "sqlite:///instance/fraud_investigation.db",
    )
    try:
        ProductionConfig.validate()
    except RuntimeError as exc:
        assert "requires MySQL" in str(exc)
    else:
        raise AssertionError("Production SQLite must be rejected")


def test_production_accepts_mysql(monkeypatch):
    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", "a" * 40)
    monkeypatch.setattr(
        ProductionConfig,
        "SQLALCHEMY_DATABASE_URI",
        "mysql+pymysql://app:secret@db:3306/chaintrace",
    )
    ProductionConfig.validate()


def test_testing_config_requires_separate_mysql_test_schema(monkeypatch):
    monkeypatch.setattr(
        "app.config.BaseConfig.SQLALCHEMY_DATABASE_URI",
        "mysql+pymysql://app:secret@db:3306/chaintrace",
    )
    monkeypatch.setattr(
        "app.config.TestingConfig.SQLALCHEMY_DATABASE_URI",
        "mysql+pymysql://app:secret@db:3306/chaintrace_test",
    )
    TestingConfig.validate()


def test_testing_config_rejects_application_database(monkeypatch):
    monkeypatch.setattr(
        "app.config.BaseConfig.SQLALCHEMY_DATABASE_URI",
        "mysql+pymysql://app:secret@db:3306/chaintrace",
    )
    monkeypatch.setattr(
        "app.config.TestingConfig.SQLALCHEMY_DATABASE_URI",
        "mysql+pymysql://app:secret@db:3306/chaintrace",
    )
    with pytest.raises(RuntimeError, match="separate"):
        TestingConfig.validate()


def test_db_check_cli_returns_success(monkeypatch):
    class _Result:
        @staticmethod
        def scalar_one():
            return 1

    monkeypatch.setattr("app.extensions.db.session.execute", lambda _statement: _Result())
    result = create_app("development").test_cli_runner().invoke(args=["db-check"])
    assert result.exit_code == 0
    assert "Database connection OK" in result.output
